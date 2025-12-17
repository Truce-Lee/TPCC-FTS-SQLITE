#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TPC-C(+FTS) A/B 干扰实验（Windows 友好）

A (baseline): 仅运行 tpcc+fts
B (interference): tpcc+fts + 离线分析工具并行（循环执行），观察对前台事务的影响

输出目录：
  results/<timestamp>/
    A_tpcc.log
    B_tpcc.log
    B_tool.log
    mem_A.csv
    mem_B.csv
    summary.csv
    plot_throughput.png
    plot_latency_p50.png
    plot_latency_p95.png
    plot_latency_p99.png
    plot_memory_A.png
    plot_memory_B.png

依赖：
  conda install -n tpccfts -c conda-forge psutil pandas matplotlib
"""

from __future__ import annotations

import ast
import csv
import os
import sys
import time
import runpy
import sqlite3
import subprocess
from dataclasses import dataclass
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

# ==========================
# 你需要修改的配置（重要）
# ==========================

# 1) repo 的 pytpcc 目录（tpcc.py 所在目录）
PYTPCC_DIR = Path(r"E:\gitclone\py-tpcc-ml\pytpcc")

# 2) sqlite.config 路径（必须存在）
SQLITE_CONFIG = PYTPCC_DIR / "sqlite.config"

# 3) 离线分析工具脚本路径（你的 fts5_df_tool.py）
OFFLINE_TOOL = Path(r"E:\gitclone\py-tpcc-ml\pytpcc\fts5_df_tool.py")

# 4) 实验时长（秒）
DURATION_SEC = 600
SEED = 12345
TXN_COUNT = 2000   # 先用 5000 跑通，之后可以 20000/50000

# 5) tpcc 参数
WAREHOUSES = 1
CLIENTS = 1

# 6) 采样间隔（秒）
SAMPLE_INTERVAL_SEC = 0.5

# 7) B 组：离线工具循环执行间隔（秒），0 表示尽可能重
TOOL_LOOP_SLEEP_SEC = 0.0

# 8) 是否在实验前设置 WAL + busy_timeout（推荐 True）
ENABLE_WAL_AND_BUSY_TIMEOUT = True
BUSY_TIMEOUT_MS = 5000

# ==========================
# 以下一般不用改
# ==========================

TPCC_PY = PYTPCC_DIR / "tpcc.py"

# ---------- 依赖 ----------
def _require(pkg: str):
    try:
        __import__(pkg)
    except Exception as e:
        raise RuntimeError(
            f"缺少依赖 {pkg}。\n"
            f"建议：conda install -n tpccfts -c conda-forge {pkg}\n"
            f"或：pip install {pkg}\n"
        ) from e

_require("psutil")
_require("pandas")
_require("matplotlib")

import psutil  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class TxnStats:
    complete: int
    time_us: float
    percentage: float
    retries: str
    min_ms: float
    p50_ms: float
    p75_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    aborts: int


@dataclass
class RunResult:
    label: str
    duration_sec: int
    raw_log_path: Path
    counts: Dict[str, int]
    txn_stats: Dict[str, TxnStats]
    total_complete: int
    total_time_sec: float   # ✅ 从 log 解析来的总时间（秒）


TXN_NAMES = ["DELIVERY", "NEW_ORDER", "ORDER_STATUS", "PAYMENT", "STOCK_LEVEL"]


def ensure_dirs(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


# ---------- config -> db path ----------
def get_db_path_from_config(config_path: Path) -> Optional[Path]:
    import configparser
    cp = configparser.ConfigParser()
    cp.read(str(config_path))
    if not cp.has_section("sqlite"):
        return None
    db = cp.get("sqlite", "database", fallback=None)
    if not db:
        return None
    return Path(db)


def set_wal_and_busy_timeout(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(f"PRAGMA busy_timeout={int(BUSY_TIMEOUT_MS)};")
        conn.commit()
    finally:
        conn.close()


# ---------- 解析 tpcc 输出 ----------
import re
import ast

def parse_tpcc_output(text: str):
    counts = {}
    stats = {}
    total_complete = 0
    total_time_sec = 0.0

    # 1) counts dict：{'NEW_ORDER': 123, ...}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = ast.literal_eval(s)
                if isinstance(obj, dict):
                    counts = {k: int(v) for k, v in obj.items()}
            except Exception:
                pass

    # 2) 解析 “Execution Results after X seconds”
    m = re.search(r"Execution Results after\s+([0-9.]+)\s+seconds", text)
    if m:
        try:
            total_time_sec = float(m.group(1))
        except Exception:
            pass

    # 3) 解析表格行 + TOTAL 行
    TXN_NAMES = ["DELIVERY", "NEW_ORDER", "ORDER_STATUS", "PAYMENT", "STOCK_LEVEL"]

    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        head = parts[0]

        # 事务行
        if head in TXN_NAMES and len(parts) >= 13:
            try:
                stats[head] = TxnStats(
                    complete=int(parts[1]),
                    time_us=float(parts[2]),
                    percentage=float(parts[3]),
                    retries=parts[4],
                    min_ms=float(parts[5]),
                    p50_ms=float(parts[6]),
                    p75_ms=float(parts[7]),
                    p90_ms=float(parts[8]),
                    p95_ms=float(parts[9]),
                    p99_ms=float(parts[10]),
                    max_ms=float(parts[11]),
                    aborts=int(parts[12]),
                )
            except Exception:
                pass

        # TOTAL 行：通常是 "TOTAL <complete> <time>"
        if head == "TOTAL":
            if len(parts) >= 2:
                try:
                    total_complete = int(float(parts[1]))
                except Exception:
                    pass
            if len(parts) >= 3:
                try:
                    total_time_sec = float(parts[2])  # ✅ 用表格里的总时间覆盖/补全
                except Exception:
                    pass

    if total_complete <= 0 and counts:
        total_complete = sum(counts.values())

    return counts, stats, total_complete, total_time_sec


# ---------- 采样内存 ----------
def sample_memory(
    out_csv: Path,
    tpcc_pid: int,
    tool_pid: Optional[int],
    duration_sec: int,
    interval_sec: float,
) -> None:
    tpcc_p = psutil.Process(tpcc_pid)
    tool_p = psutil.Process(tool_pid) if tool_pid else None

    start = time.time()
    fieldnames = [
        "t_sec",
        "tpcc_rss",
        "tpcc_uss",
        "tool_rss",
        "tool_uss",
        "sys_avail",
        "sys_used",
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        while True:
            t = time.time() - start
            if t > duration_sec + 5:
                break

            if not tpcc_p.is_running():
                break

            row: Dict[str, Any] = {"t_sec": round(t, 3)}

            # tpcc
            try:
                mi = tpcc_p.memory_info()
                row["tpcc_rss"] = int(mi.rss)
                try:
                    row["tpcc_uss"] = int(tpcc_p.memory_full_info().uss)
                except Exception:
                    row["tpcc_uss"] = ""
            except Exception:
                row["tpcc_rss"] = ""
                row["tpcc_uss"] = ""

            # tool
            if tool_p and tool_p.is_running():
                try:
                    mi2 = tool_p.memory_info()
                    row["tool_rss"] = int(mi2.rss)
                    try:
                        row["tool_uss"] = int(tool_p.memory_full_info().uss)
                    except Exception:
                        row["tool_uss"] = ""
                except Exception:
                    row["tool_rss"] = ""
                    row["tool_uss"] = ""
            else:
                row["tool_rss"] = ""
                row["tool_uss"] = ""

            vm = psutil.virtual_memory()
            row["sys_avail"] = int(vm.available)
            row["sys_used"] = int(vm.used)

            w.writerow(row)
            time.sleep(interval_sec)


# ---------- 离线工具循环进程 ----------
def start_tool_loop_process(tool_path: Path, cwd: Path, log_path: Path) -> Tuple[subprocess.Popen, Any]:
    """
    启动一个独立 python 进程，循环 runpy.run_path(tool.py)
    返回 (proc, log_file_handle)，外部负责关闭 log_file_handle
    """
    code = f"""
import runpy, time, sys
tool = r\"\"\"{str(tool_path)}\"\"\"
sleep_s = {float(TOOL_LOOP_SLEEP_SEC)}
while True:
    try:
        runpy.run_path(tool, run_name="__main__")
    except SystemExit:
        pass
    except Exception as e:
        print("[tool-loop] error:", e, file=sys.stderr)
    if sleep_s > 0:
        time.sleep(sleep_s)
"""
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", code],
        cwd=str(cwd),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    return proc, log_f


# ---------- 运行一次 tpcc（A 或 B） ----------
def run_tpcc(
    label: str,
    out_dir: Path,
    duration_sec: int,
    with_interference: bool,
) -> Tuple[RunResult, Optional[subprocess.Popen], Path]:
    ensure_dirs(out_dir)

    tpcc_log = out_dir / f"{label}_tpcc.log"
    mem_csv = out_dir / f"mem_{label}.csv"

    # ✅ 无条件构造命令，避免 cmd 未赋值
    tpcc_cmd = [
        sys.executable,
        str(TPCC_PY),
        "--no-load",
        "--warehouses", str(WAREHOUSES),
        "--clients", str(CLIENTS),
        "--seed", "12345",
        "--txn-count", str(TXN_COUNT),

        # "--duration", str(duration_sec),
        "--config", str(SQLITE_CONFIG),
        "sqlite",
        "--stop-on-error",
    ]

    # ✅ 合并 stderr 到 stdout（logging 通常在 stderr）
    log_f = tpcc_log.open("w", encoding="utf-8")
    tpcc_proc = subprocess.Popen(
        tpcc_cmd,
        cwd=str(PYTPCC_DIR),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )

    tool_proc = None
    tool_log_f = None
    tool_log_path = out_dir / f"{label}_tool.log"

    if with_interference:
        tool_proc, tool_log_f = start_tool_loop_process(OFFLINE_TOOL, OFFLINE_TOOL.parent, tool_log_path)

    # 采样内存
    sample_memory(
        out_csv=mem_csv,
        tpcc_pid=tpcc_proc.pid,
        tool_pid=tool_proc.pid if tool_proc else None,
        duration_sec=duration_sec,
        interval_sec=SAMPLE_INTERVAL_SEC,
    )

    tpcc_proc.wait(timeout=duration_sec + 120)

    # 停 tool
    if tool_proc:
        try:
            tool_proc.terminate()
            tool_proc.wait(timeout=10)
        except Exception:
            try:
                tool_proc.kill()
            except Exception:
                pass

    # 关闭日志句柄
    try:
        log_f.close()
    except Exception:
        pass
    if tool_log_f:
        try:
            tool_log_f.close()
        except Exception:
            pass

    # 解析
    text = read_text(tpcc_log)
    counts, txn_stats, total_complete, total_time_sec = parse_tpcc_output(text)

    result = RunResult(
        label=label,
        duration_sec=duration_sec,
        raw_log_path=tpcc_log,
        counts=counts,
        txn_stats=txn_stats,
        total_complete=total_complete,
        total_time_sec=total_time_sec,
    )
    return result, tool_proc, mem_csv


# ---------- 可视化 ----------
def plot_throughput(a: RunResult, b: RunResult, out_path: Path) -> None:
    a_tps = a.total_complete / max(1, a.duration_sec)
    b_tps = b.total_complete / max(1, b.duration_sec)

    plt.figure()
    plt.bar(["A_baseline", "B_interference"], [a_tps, b_tps])
    plt.ylabel("transactions/sec (TOTAL)")
    plt.title("Throughput comparison")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _lat_df(a: RunResult, b: RunResult, metric: str) -> pd.DataFrame:
    rows = []
    for txn in TXN_NAMES:
        a_s = a.txn_stats.get(txn)
        b_s = b.txn_stats.get(txn)
        a_v = getattr(a_s, metric) if a_s else 0.0
        b_v = getattr(b_s, metric) if b_s else 0.0
        rows.append({"txn": txn, "A_baseline": a_v, "B_interference": b_v})
    return pd.DataFrame(rows)


def plot_latency_metric(a, b, metric, out_path, title, scale=1.0, ylabel="Latency (ms)"):
    df = _lat_df(a, b, metric)
    df["A_baseline"] = df["A_baseline"] * scale
    df["B_interference"] = df["B_interference"] * scale

    x = list(range(len(df)))
    width = 0.38
    plt.figure()
    plt.bar([i - width / 2 for i in x], df["A_baseline"].values, width=width, label="A_baseline")
    plt.bar([i + width / 2 for i in x], df["B_interference"].values, width=width, label="B_interference")
    plt.xticks(x, df["txn"].values, rotation=20)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()



def plot_memory_process_only(mem_csv, out_path, title, has_tool: bool):
    df = pd.read_csv(mem_csv)

    def to_mb(s):
        return s / (1024**2)

    plt.figure()

    if "tpcc_rss" in df:
        plt.plot(df["t_sec"], to_mb(df["tpcc_rss"]), label="tpcc_rss_MB")
    if "tpcc_uss" in df:
        # 可能有空：pandas 会自动断线
        plt.plot(df["t_sec"], to_mb(df["tpcc_uss"]), label="tpcc_uss_MB")

    if has_tool:
        if "tool_rss" in df:
            plt.plot(df["t_sec"], to_mb(df["tool_rss"]), label="tool_rss_MB")
        if "tool_uss" in df:
            plt.plot(df["t_sec"], to_mb(df["tool_uss"]), label="tool_uss_MB")

    # ✅ 不画 sys_avail_MB / sys_used_MB
    plt.xlabel("t (sec)")
    plt.ylabel("Memory (MB)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def plot_total_time(a_total_time_sec: float, b_total_time_sec: float, out_path):
    # 差异百分比：正数表示 B 更慢
    delta_pct = ((b_total_time_sec - a_total_time_sec) / a_total_time_sec * 100.0) if a_total_time_sec > 0 else 0.0

    plt.figure()
    plt.bar(["A_baseline", "B_interference"], [a_total_time_sec, b_total_time_sec])
    plt.ylabel("Total time (sec)")
    plt.title("Total runtime comparison (from tpcc log)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

    return delta_pct
def compute_avg_process_overhead(mem_a_csv, mem_b_csv, warmup_sec=0.0):
    A = pd.read_csv(mem_a_csv)
    B = pd.read_csv(mem_b_csv)

    if warmup_sec > 0:
        A = A[A["t_sec"] >= warmup_sec]
        B = B[B["t_sec"] >= warmup_sec]

    # bytes -> MB
    A_tpcc_rss = A["tpcc_rss"].dropna().mean() / (1024**2)
    B_tpcc_rss = B["tpcc_rss"].dropna().mean() / (1024**2)
    B_tool_rss = B["tool_rss"].fillna(0).mean() / (1024**2)

    A_tpcc_uss = A["tpcc_uss"].dropna().mean() / (1024**2) if "tpcc_uss" in A else np.nan
    B_tpcc_uss = B["tpcc_uss"].dropna().mean() / (1024**2) if "tpcc_uss" in B else np.nan
    B_tool_uss = B["tool_uss"].dropna().mean() / (1024**2) if "tool_uss" in B else np.nan

    A_avg_rss = A_tpcc_rss
    B_avg_total_rss = B_tpcc_rss + B_tool_rss
    avg_rss_delta_pct = ((B_avg_total_rss - A_avg_rss) / A_avg_rss * 100.0) if A_avg_rss > 0 else 0.0

    # USS 可能缺失：任一缺失就返回 NaN
    if np.isnan(A_tpcc_uss) or np.isnan(B_tpcc_uss) or np.isnan(B_tool_uss) or A_tpcc_uss <= 0:
        A_avg_uss = np.nan
        B_avg_total_uss = np.nan
        avg_uss_delta_pct = np.nan
    else:
        A_avg_uss = A_tpcc_uss
        B_avg_total_uss = B_tpcc_uss + B_tool_uss
        avg_uss_delta_pct = (B_avg_total_uss - A_avg_uss) / A_avg_uss * 100.0

    return {
        "A_avg_rss_MB": A_avg_rss,
        "B_avg_total_rss_MB": B_avg_total_rss,
        "avg_rss_delta_pct": avg_rss_delta_pct,
        "A_avg_uss_MB": A_avg_uss,
        "B_avg_total_uss_MB": B_avg_total_uss,
        "avg_uss_delta_pct": avg_uss_delta_pct,
    }

def plot_total_process_overhead_avg(over, out_path):
    labels = ["RSS_avg", "USS_avg"]
    a_vals = [over["A_avg_rss_MB"], over["A_avg_uss_MB"]]
    b_vals = [over["B_avg_total_rss_MB"], over["B_avg_total_uss_MB"]]

    x = [0, 1]
    width = 0.38

    plt.figure()
    plt.bar([i - width/2 for i in x], a_vals, width=width, label="A: tpcc only")
    plt.bar([i + width/2 for i in x], b_vals, width=width, label="B: tpcc + tool")
    plt.xticks(x, labels)
    plt.ylabel("Average memory (MB)")
    plt.title("Total process overhead comparison (avg)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def write_summary_csv(a: RunResult, b: RunResult, mem_a: Path, mem_b: Path, out_csv: Path) -> None:
    df_a = pd.read_csv(mem_a)
    df_b = pd.read_csv(mem_b)

    a_peak_tpcc = float(df_a["tpcc_rss"].dropna().max()) if "tpcc_rss" in df_a else float("nan")
    b_peak_tpcc = float(df_b["tpcc_rss"].dropna().max()) if "tpcc_rss" in df_b else float("nan")
    b_peak_tool = float(df_b["tool_rss"].dropna().max()) if "tool_rss" in df_b else float("nan")

    rows: List[Dict[str, Any]] = []

    rows.append({
        "scope": "OVERALL",
        "txn": "TOTAL",
        "A_total_complete": a.total_complete,
        "B_total_complete": b.total_complete,
        "A_tps": a.total_complete / max(1, a.duration_sec),
        "B_tps": b.total_complete / max(1, b.duration_sec),
        "A_peak_tpcc_rss_MB": a_peak_tpcc / (1024 ** 2),
        "B_peak_tpcc_rss_MB": b_peak_tpcc / (1024 ** 2),
        "B_peak_tool_rss_MB": b_peak_tool / (1024 ** 2),
        "tpcc_rss_delta_MB": (b_peak_tpcc - a_peak_tpcc) / (1024 ** 2),
    })

    for txn in TXN_NAMES:
        a_s = a.txn_stats.get(txn)
        b_s = b.txn_stats.get(txn)
        rows.append({
            "scope": "TXN",
            "txn": txn,
            "A_complete": a_s.complete if a_s else 0,
            "B_complete": b_s.complete if b_s else 0,
            "A_p50_ms": a_s.p50_ms if a_s else 0,
            "B_p50_ms": b_s.p50_ms if b_s else 0,
            "A_p95_ms": a_s.p95_ms if a_s else 0,
            "B_p95_ms": b_s.p95_ms if b_s else 0,
            "A_p99_ms": a_s.p99_ms if a_s else 0,
            "B_p99_ms": b_s.p99_ms if b_s else 0,
            "A_max_ms": a_s.max_ms if a_s else 0,
            "B_max_ms": b_s.max_ms if b_s else 0,
            "A_aborts": a_s.aborts if a_s else 0,
            "B_aborts": b_s.aborts if b_s else 0,
        })

    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")


def main() -> None:
    if not PYTPCC_DIR.exists():
        raise FileNotFoundError(f"PYTPCC_DIR 不存在：{PYTPCC_DIR}")
    if not TPCC_PY.exists():
        raise FileNotFoundError(f"tpcc.py 不存在：{TPCC_PY}")
    if not SQLITE_CONFIG.exists():
        raise FileNotFoundError(f"sqlite.config 不存在：{SQLITE_CONFIG}")
    if not OFFLINE_TOOL.exists():
        raise FileNotFoundError(f"离线工具脚本不存在：{OFFLINE_TOOL}")

    db_path = get_db_path_from_config(SQLITE_CONFIG)
    if db_path is None:
        raise RuntimeError("sqlite.config 里找不到 [sqlite]/database")
    if ENABLE_WAL_AND_BUSY_TIMEOUT:
        print(f"[prep] Setting WAL+busy_timeout on DB: {db_path}")
        set_wal_and_busy_timeout(db_path)

    out_dir = PYTPCC_DIR / "results" / now_tag()
    ensure_dirs(out_dir)
    print(f"[run] Output dir: {out_dir}")

    print("[A] baseline: tpcc+fts only")
    res_a, _, mem_a = run_tpcc(label="A", out_dir=out_dir, duration_sec=DURATION_SEC, with_interference=False)

    print("[B] interference: tpcc+fts + offline tool loop")
    res_b, _, mem_b = run_tpcc(label="B", out_dir=out_dir, duration_sec=DURATION_SEC, with_interference=True)

    summary_csv = out_dir / "summary.csv"
    write_summary_csv(res_a, res_b, mem_a, mem_b, summary_csv)

    plot_throughput(res_a, res_b, out_dir / "plot_throughput.png")

    plot_latency_metric(
        res_a, res_b, "p50_ms",
        out_dir / "plot_latency_p50_us.png",
        "Latency p50 comparison (µs)",
        scale=1000.0,
        ylabel="Latency (µs)"
    )
    plot_latency_metric(res_a, res_b, "p95_ms", out_dir / "plot_latency_p95.png", "Latency p95 comparison")
    plot_latency_metric(res_a, res_b, "p99_ms", out_dir / "plot_latency_p99.png", "Latency p99 comparison")

    # ✅ 用你现有的 plot_memory_process_only（已去掉 sys_avail/sys_used）
    plot_memory_process_only(mem_a, out_dir / "plot_memory_A.png", "Memory timeseries (A baseline, process only)", has_tool=False)
    plot_memory_process_only(mem_b, out_dir / "plot_memory_B.png", "Memory timeseries (B interference, process only)", has_tool=True)

    # NEW 1) 总时间对比图 + 差异百分比（来自 log 解析的 total_time_sec）
    total_time_png = out_dir / "plot_total_time.png"
    time_delta_pct = plot_total_time(res_a.total_time_sec, res_b.total_time_sec, total_time_png)
    print(f"[metric] total_time: A={res_a.total_time_sec:.3f}s, B={res_b.total_time_sec:.3f}s, delta={time_delta_pct:.2f}% (B vs A)")

    # NEW 2) 实验总进程开销（avg RSS/USS）对比图 + 平均差异百分比
    total_overhead_png = out_dir / "plot_total_process_overhead_avg.png"
    warmup_sec = 5.0  # 你脚本里没定义 WARMUP_SEC，就先固定 5s；需要的话再做成配置项
    overhead = compute_avg_process_overhead(mem_a, mem_b, warmup_sec=warmup_sec)
    plot_total_process_overhead_avg(overhead, total_overhead_png)
    print(f"[metric] avg_total_rss delta = {overhead['avg_rss_delta_pct']:.2f}% (B vs A)")

    # 可选：写 overall_metrics.csv（独立于 summary.csv）
    overall_csv = out_dir / "overall_metrics.csv"
    with overall_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "A", "B", "delta_pct(B_vs_A)"])
        w.writerow(["total_time_sec", f"{res_a.total_time_sec:.6f}", f"{res_b.total_time_sec:.6f}", f"{time_delta_pct:.4f}"])
        w.writerow(["avg_total_rss_MB",
                    str(overhead.get("A_avg_rss_MB", "NA")),
                    str(overhead.get("B_avg_total_rss_MB", "NA")),
                    str(overhead.get("avg_rss_delta_pct", "NA"))])
        w.writerow(["avg_total_uss_MB",
                    str(overhead.get("A_avg_uss_MB", "NA")),
                    str(overhead.get("B_avg_total_uss_MB", "NA")),
                    str(overhead.get("avg_uss_delta_pct", "NA"))])

    print("\n[done] Files generated:")
    print(f"  - {summary_csv}")
    print(f"  - {overall_csv}")
    print(f"  - {out_dir / 'plot_throughput.png'}")
    print(f"  - {out_dir / 'plot_latency_p50_us.png'}")
    print(f"  - {out_dir / 'plot_latency_p95.png'}")
    print(f"  - {out_dir / 'plot_latency_p99.png'}")
    print(f"  - {out_dir / 'plot_memory_A.png'}")
    print(f"  - {out_dir / 'plot_memory_B.png'}")
    print(f"  - {out_dir / 'plot_total_time.png'}")
    print(f"  - {out_dir / 'plot_total_process_overhead_avg.png'}")
    print(f"  - logs: {out_dir / 'A_tpcc.log'} , {out_dir / 'B_tpcc.log'} , {out_dir / 'B_tool.log'}")




if __name__ == "__main__":
    main()
