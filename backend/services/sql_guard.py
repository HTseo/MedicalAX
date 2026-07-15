import re
import sqlite3

import pandas as pd

import config

FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRIGGER)\b",
    re.IGNORECASE,
)
SELECT_PREFIX = re.compile(r"^\s*SELECT\b", re.IGNORECASE)
LIMIT_SUFFIX = re.compile(r"\bLIMIT\b", re.IGNORECASE)

MAX_ROWS = 500


class SqlGuardError(Exception):
    pass


def clean_sql(raw_sql: str) -> str:
    return raw_sql.strip().replace("```sql", "").replace("```", "").strip()


def validate_select_only(sql: str) -> str:
    """Validate that `sql` is a single, read-only SELECT statement. Returns the
    (possibly LIMIT-wrapped) statement to execute, or raises SqlGuardError."""
    statements = [s for s in sql.split(";") if s.strip()]
    if len(statements) > 1:
        raise SqlGuardError("다중 문장은 허용되지 않습니다.")

    single = statements[0] if statements else sql

    if not SELECT_PREFIX.match(single):
        raise SqlGuardError("SELECT 문만 허용됩니다.")

    if FORBIDDEN_KEYWORDS.search(single):
        raise SqlGuardError("허용되지 않는 SQL 키워드가 포함되어 있습니다.")

    if not LIMIT_SUFFIX.search(single):
        single = f"SELECT * FROM ({single}) LIMIT {MAX_ROWS}"

    return single


def execute_readonly(raw_sql: str) -> pd.DataFrame:
    """Clean + validate + execute `raw_sql` against the read-only DB connection."""
    sql = validate_select_only(clean_sql(raw_sql))

    conn = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
    try:
        return pd.read_sql(sql, conn)
    finally:
        conn.close()
