#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
一个基于 SQLite + FTS5 + fts5vocab 的小工具（无命令行参数版）：
- 可选：检查当前 sqlite3 是否启用 FTS5
- 可选：查询单个 term 的 DF / TF / 单词选择率 sel = df / N
- 可选：导出所有 term 的 DF / TF / sel 到 CSV

直接运行：
    python fts5_df_tool.py

所有行为通过脚本顶部的配置常量控制。
"""

import sqlite3
import csv
from pathlib import Path
from typing import Optional, Dict, Any

# ============================================================
# 需要根据你自己的环境修改的配置
# ============================================================

# 1) SQLite 数据库文件路径
DB_PATH = Path(r"E:\gitclone\py-tpcc-ml\tpcc.db")

# 2) 你的 FTS5 表名
FTS5_TABLE = "item_fts"

# 3) fts5vocab 虚拟表的名字（你可以随便起，只要不和已有表重名）
VOCAB_TABLE = f"{FTS5_TABLE}_vocab"  # 例如 articles_kw_fts_vocab

# 4) 是否在启动时检查 sqlite3 是否启用 FTS5
RUN_CHECK_FTS5 = True  # True / False

# 5) 是否执行“单个 term 的 DF/TF 查询”
RUN_SINGLE_TERM_QUERY = True
SINGLE_TERM = "系统"    # 要查询的 term（token）

# 6) 是否导出所有 term 的 DF/TF/sel 到 CSV
RUN_EXPORT_CSV = True
OUTPUT_CSV = Path("term_stats.csv")
EXPORT_LIMIT: Optional[int] = None   # 只导出前 N 个（按 tf 降序），None 表示导出全部

# 7) 实战折中用的 α（多词 AND 估计时用：est_rows_and ≈ α * min(df_i)）
#    这里只存单词级 sel = df/N，α 在应用层用，不写进 CSV。
ALPHA_FOR_AND = 0.5

# ============================================================
# 以下部分一般不用改
# ============================================================


def get_connection(readonly: bool = False) -> sqlite3.Connection:
    """
    获取 SQLite 连接。

    readonly = False：可读写（可以创建 VOCAB_TABLE）
    readonly = True：只读（如果 VOCAB_TABLE 已经建好，可以用这个）
    """
    if readonly:
        # 使用 URI 模式以只读方式打开
        uri = f"file:{DB_PATH}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.execute("PRAGMA query_only = ON;")
    else:
        conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_vocab_table(conn: sqlite3.Connection) -> None:
    """
    确保 fts5vocab 虚拟表存在。
    如果不存在，则创建： CREATE VIRTUAL TABLE VOCAB_TABLE USING fts5vocab(FTS5_TABLE, 'row');
    """
    sql = f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS {VOCAB_TABLE}
        USING fts5vocab({FTS5_TABLE}, 'row');
    """
    conn.execute(sql)
    conn.commit()


def get_total_docs(conn: sqlite3.Connection) -> int:
    """
    获取总文档数 N。
    对 FTS5 表，直接 count(*) 即可视为文档数。
    """
    sql = f"SELECT COUNT(*) AS n FROM {FTS5_TABLE};"
    cur = conn.execute(sql)
    row = cur.fetchone()
    n = row["n"] if row is not None else 0
    return int(n)


def get_df_tf(term: str) -> Dict[str, Any]:
    """
    查询单个 term 的 DF / TF / 单词选择率 sel = df / N。
    返回 dict: {"term": ..., "df": int, "tf": int, "sel": float}
    """
    conn = get_connection(readonly=False)
    try:
        ensure_vocab_table(conn)
        # 总文档数 N
        total_docs = get_total_docs(conn)
        if total_docs <= 0:
            total_docs = 1  # 避免除零，空表时 sel 直接当 0

        sql = f"""
            SELECT term, doc AS df, cnt AS tf
            FROM {VOCAB_TABLE}
            WHERE term = ?;
        """
        cur = conn.execute(sql, (term,))
        row = cur.fetchone()
        if row is None:
            return {"term": term, "df": 0, "tf": 0, "sel": 0.0}

        df = int(row["df"])
        tf = int(row["tf"])
        sel = df / float(total_docs)

        return {"term": row["term"], "df": df, "tf": tf, "sel": sel}
    finally:
        conn.close()


def export_all_terms_to_csv(output_path: Path, limit: Optional[int] = None) -> int:
    """
    导出所有 term 的 DF/TF/sel 到 CSV。
    :param output_path: CSV 文件路径
    :param limit: 如果不为 None，只导出前 limit 个（按 TF 降序）
    :return: 导出的行数
    """
    conn = get_connection(readonly=False)
    try:
        ensure_vocab_table(conn)
        total_docs = get_total_docs(conn)
        if total_docs <= 0:
            total_docs = 1  # 避免除零，空表时 sel 当 0

        sql = f"""
            SELECT term, doc AS df, cnt AS tf
            FROM {VOCAB_TABLE}
            ORDER BY tf DESC
        """
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)
        else:
            params = ()

        cur = conn.execute(sql, params)

        # 确保目录存在
        if output_path.parent != Path("."):
            output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # 增加一列 sel：单词选择率 df / N
            writer.writerow(["term", "df", "tf", "sel"])
            row_count = 0
            for row in cur:
                df = int(row["df"])
                tf = int(row["tf"])
                sel = df / float(total_docs)
                writer.writerow([row["term"], df, tf, f"{sel:.8f}"])
                row_count += 1
        return row_count
    finally:
        conn.close()


def check_fts5_enabled() -> bool:
    """
    检查当前 sqlite3 是否启用了 FTS5。
    """
    conn = get_connection(readonly=False)
    try:
        cur = conn.execute("""
            SELECT * FROM pragma_compile_options
            WHERE compile_options LIKE 'ENABLE_FTS5%';
        """)
        row = cur.fetchone()
        return row is not None
    finally:
        conn.close()


def main():
    # 基础检查：数据库文件是否存在
    if not DB_PATH.exists():
        print(f"[错误] 数据库文件不存在：{DB_PATH}")
        return

    # 可选：检查 FTS5 是否启用
    if RUN_CHECK_FTS5:
        enabled = check_fts5_enabled()
        if enabled:
            print("当前 sqlite3 已启用 FTS5。")
        else:
            print("当前 sqlite3 未启用 FTS5，请确认编译/安装参数。")

    # 可选：查询单个 term 的 DF/TF/sel
    if RUN_SINGLE_TERM_QUERY:
        print(f"\n[单词 DF/TF/选择率 查询] term = {SINGLE_TERM!r}")
        result = get_df_tf(SINGLE_TERM)
        print(f"term = {result['term']}")
        print(f"df   = {result['df']}  (包含该词的文档数)")
        print(f"tf   = {result['tf']}  (该词在全库中的总出现次数)")
        print(f"sel  = {result['sel']:.8f}  (单词选择率 df / N)")

    # 可选：导出全表 DF/TF/sel 到 CSV
    if RUN_EXPORT_CSV:
        print(f"\n[导出 CSV] 输出文件: {OUTPUT_CSV}")
        count = export_all_terms_to_csv(OUTPUT_CSV, limit=EXPORT_LIMIT)
        print(f"已导出 {count} 行到 {OUTPUT_CSV}")

        print("\n提示：")
        print("  - CSV 里的 sel = df / N 是单词级选择率；")
        print("  - 多个词 AND 查询时，可以在应用层按实战折中估计：")
        print("      est_rows_and ≈ ALPHA_FOR_AND * min(df_i)")
        print("    然后除以 N 得到 AND 查询的大致选择率。")


if __name__ == "__main__":
    main()
