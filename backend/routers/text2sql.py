import os

import pandas as pd
from fastapi import APIRouter

import config
from schemas.models import Text2SqlConnectionRequest, Text2SqlQueryRequest
from services import llm_client, sql_guard

router = APIRouter(prefix="/api/text2sql", tags=["text2sql"])


def _df_to_rows(df: pd.DataFrame):
    return df.astype(object).where(pd.notnull(df), None).to_dict(orient="records")


def _decide_chart(df: pd.DataFrame):
    if len(df) < 2 or len(df.columns) < 2:
        return None
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    str_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if not num_cols or not str_cols:
        return None
    chart_type = "bar" if len(df) <= 8 else "barh"
    return {"type": chart_type, "label_col": str_cols[0], "value_col": num_cols[0]}


@router.get("/schema")
def schema():
    return {"schema": llm_client.DB_SCHEMA_TEXT, "examples": llm_client.EXAMPLE_QUESTIONS}


@router.post("/connection-test")
def connection_test(req: Text2SqlConnectionRequest):
    try:
        llm_client.test_connection(req.provider, req.api_key)
        return {"connected": True}
    except Exception as e:
        return {"connected": False, "error": str(e)}


@router.post("/query")
def query(req: Text2SqlQueryRequest):
    if not os.path.exists(config.DB_PATH):
        return {
            "sql": "", "columns": [], "rows": [], "row_count": 0,
            "chart": None, "summary": None, "error": "DB 없음. build_db.py를 먼저 실행하세요.",
        }

    api_key = req.api_key or config.GROQ_API_KEY_DEFAULT

    try:
        sql = llm_client.text_to_sql(req.question, req.provider, api_key)
    except Exception as e:
        return {
            "sql": "", "columns": [], "rows": [], "row_count": 0,
            "chart": None, "summary": None, "error": f"SQL 생성 실패: {e}",
        }

    try:
        result_df = sql_guard.execute_readonly(sql)
    except Exception as e:
        return {
            "sql": sql, "columns": [], "rows": [], "row_count": 0,
            "chart": None, "summary": None, "error": f"SQL 실행 오류: {e}",
        }

    chart = _decide_chart(result_df)

    try:
        result_text = result_df.to_string() if len(result_df) <= 50 else result_df.head(30).to_string() + "\n... (이하 생략)"
        summary = llm_client.summarize_result(req.question, sql, result_text, req.provider, api_key)
    except Exception:
        summary = None

    return {
        "sql": sql,
        "columns": result_df.columns.tolist(),
        "rows": _df_to_rows(result_df),
        "row_count": len(result_df),
        "chart": chart,
        "summary": summary,
        "error": None,
    }


@router.get("/explore")
def explore():
    # 인구통계 요약(클래스/나이/기저질환 분포)은 features.csv 기준으로 "2. 데이터 요약" 탭에서 이미 보여주므로
    # 여기서는 DB에서만 확인 가능한 정보(국가별 분포, 원본 테이블 미리보기)만 제공해 중복을 없앤다.
    if not os.path.exists(config.DB_PATH):
        return {"country_distribution": [], "preview": []}

    country_df = sql_guard.execute_readonly(
        "SELECT country, COUNT(*) as count FROM participants GROUP BY country ORDER BY count DESC"
    )
    preview_df = sql_guard.execute_readonly("SELECT * FROM participants LIMIT 20")

    return {
        "country_distribution": _df_to_rows(country_df),
        "preview": _df_to_rows(preview_df),
    }
