"""
COVID-19 음성 데이터 - Text-to-SQL 자연어 질의 (Groq LLM)
"""
import os
import sys
import sqlite3
import json
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "covid_audio.db")

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# ── LLM 프로바이더 설정 ──
LLM_PROVIDERS = {
    "Groq - Llama 3.3 70B": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "key_url": "https://console.groq.com/keys",
        "free": True,
    },
    "Groq - Llama 3.1 8B": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.1-8b-instant",
        "key_url": "https://console.groq.com/keys",
        "free": True,
    },
    "Groq - Gemma 2 9B": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "gemma2-9b-it",
        "key_url": "https://console.groq.com/keys",
        "free": True,
    },
    "Groq - Mixtral 8x7B": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "mixtral-8x7b-32768",
        "key_url": "https://console.groq.com/keys",
        "free": True,
    },
}

# ── DB 스키마 (LLM에 전달) ──
DB_SCHEMA = """
CREATE TABLE participants (
    participant_id TEXT PRIMARY KEY,  -- 참여자 고유 ID
    country TEXT,                     -- 국가 ('India','Canada','United States','Argentina')
    age INTEGER,                      -- 나이 (19~72)
    record_date TEXT,                 -- 기록일자 ('2020-04-13')
    covid_status TEXT,                -- COVID 상태 ('healthy','resp_illness_not_identified','no_resp_illness_exposed')
    informed_consent TEXT,            -- 동의 여부
    participation_consent TEXT,       -- 참여 동의
    gender TEXT,                      -- 성별 ('male','female')
    state_province TEXT,              -- 주/도 ('Karnataka','Maharashtra','Ontario' 등)
    data_type TEXT,                   -- 데이터 유형 ('web')
    city TEXT,                        -- 도시
    diabetes INTEGER,                 -- 당뇨 (0 or 1)
    asthma INTEGER,                   -- 천식 (0 or 1)
    smoker INTEGER,                   -- 흡연 (0 or 1)
    hypertension INTEGER,             -- 고혈압 (0 or 1)
    fever INTEGER,                    -- 발열 (0 or 1)
    audio_file_count INTEGER,         -- 음성 파일 수 (0~9)
    age_group TEXT,                   -- 나이대 ('25세이하','26-35세','36-45세','46-55세','56세이상')
    comorbidity_count INTEGER         -- 기저질환 수 (0~3)
);
-- Total: 76 rows, COVID-19 음성 수집 참여자 데이터
-- covid_status 분포: healthy(66명), resp_illness_not_identified(5명), no_resp_illness_exposed(5명)
"""

FEW_SHOT_EXAMPLES = """
Q: 전체 참여자 수는?
SQL: SELECT COUNT(*) as 참여자수 FROM participants;

Q: 국가별 참여자 수는?
SQL: SELECT country, COUNT(*) as 인원수 FROM participants GROUP BY country ORDER BY 인원수 DESC;

Q: 건강하지 않은 참여자의 기저질환 현황은?
SQL: SELECT participant_id, age, gender, covid_status, diabetes, asthma, smoker, hypertension, fever FROM participants WHERE covid_status != 'healthy';

Q: 나이대별 COVID 상태 분포는?
SQL: SELECT age_group, covid_status, COUNT(*) as 인원수 FROM participants GROUP BY age_group, covid_status ORDER BY age_group, covid_status;

Q: 기저질환이 있는 사람 중 호흡기 질환자는?
SQL: SELECT * FROM participants WHERE comorbidity_count > 0 AND covid_status != 'healthy';

Q: 카르나타카 주의 참여자 목록은?
SQL: SELECT participant_id, age, gender, city, covid_status FROM participants WHERE state_province = 'Karnataka';

Q: 30세 이상 남성의 COVID 상태 분포는?
SQL: SELECT covid_status, COUNT(*) as 인원수 FROM participants WHERE age >= 30 AND gender = 'male' GROUP BY covid_status;

Q: 평균 나이가 가장 높은 COVID 상태는?
SQL: SELECT covid_status, ROUND(AVG(age), 1) as 평균나이, COUNT(*) as 인원수 FROM participants GROUP BY covid_status ORDER BY 평균나이 DESC;
"""


def get_db():
    return sqlite3.connect(DB_PATH)


def text_to_sql(question: str, api_key: str, provider_cfg: dict) -> str:
    """자연어 → SQL 변환 (Groq LLM)"""
    client = OpenAI(api_key=api_key, base_url=provider_cfg["base_url"])
    prompt = f"""You are a SQL expert. Convert the user's Korean question into a SQLite query.
Use ONLY the schema below. Return ONLY the SQL query, nothing else.
Always use Korean aliases for column names in SELECT when appropriate.

{DB_SCHEMA}

Examples:
{FEW_SHOT_EXAMPLES}

Q: {question}
SQL:"""

    resp = client.chat.completions.create(
        model=provider_cfg["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=500,
    )
    sql = resp.choices[0].message.content.strip()
    sql = sql.replace("```sql", "").replace("```", "").strip()
    return sql


def summarize_result(question: str, sql: str, result_df: pd.DataFrame, api_key: str, provider_cfg: dict) -> str:
    """SQL 결과를 자연어로 요약"""
    client = OpenAI(api_key=api_key, base_url=provider_cfg["base_url"])
    result_text = result_df.to_string() if len(result_df) <= 50 else result_df.head(30).to_string() + "\n... (이하 생략)"

    prompt = f"""아래 SQL 쿼리 결과를 바탕으로 사용자 질문에 한국어로 간결하게 답변하세요.
데이터에 기반한 팩트 중심으로 답변하고, 주요 인사이트가 있으면 추가하세요.

질문: {question}
SQL: {sql}
결과:
{result_text}

답변:"""

    resp = client.chat.completions.create(
        model=provider_cfg["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=800,
    )
    return resp.choices[0].message.content.strip()


def auto_visualize(result_df: pd.DataFrame):
    """결과 데이터프레임을 자동으로 시각화"""
    if len(result_df) == 0 or len(result_df.columns) < 2:
        return None

    # 숫자형 컬럼과 문자형 컬럼 분리
    num_cols = result_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    str_cols = result_df.select_dtypes(include=["object"]).columns.tolist()

    if not num_cols or not str_cols:
        return None

    label_col = str_cols[0]
    value_col = num_cols[0]

    if len(result_df) > 20:
        plot_df = result_df.head(15)
    else:
        plot_df = result_df

    fig, ax = plt.subplots(figsize=(10, max(4, len(plot_df) * 0.4)))

    if len(plot_df) <= 8:
        ax.bar(plot_df[label_col].astype(str), plot_df[value_col], color="#3498db")
        plt.xticks(rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(value_col)
    else:
        ax.barh(plot_df[label_col].astype(str), plot_df[value_col], color="#2ecc71")
        ax.set_xlabel(value_col)

    ax.set_title(f"{label_col} vs {value_col}")
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════
# Streamlit UI
# ═══════════════════════════════════════════
def main():
    st.set_page_config(page_title="COVID-19 Audio - Text to SQL", layout="wide")
    st.title("COVID-19 음성 데이터 - Text-to-SQL 자연어 질의")
    st.caption("Groq LLM을 활용한 자연어 → SQL 변환 및 데이터 조회")

    # ── .env에서 API Key 로드 ──
    default_key = ""
    env_path = r"C:\Dev\trade-ax\trade-production\.env"
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            for line in f:
                if line.startswith("GROQ_API_KEY="):
                    default_key = line.split("=", 1)[1].strip()

    # ── 세션 초기화 ──
    if "llm_connected" not in st.session_state:
        st.session_state.llm_connected = False
    if "api_key" not in st.session_state:
        st.session_state.api_key = default_key
    if "query_history" not in st.session_state:
        st.session_state.query_history = []

    # ── 사이드바 ──
    with st.sidebar:
        st.header("LLM 설정")

        provider_names = list(LLM_PROVIDERS.keys())
        selected_provider = st.selectbox("LLM 선택", provider_names, key="llm_provider")
        cfg = LLM_PROVIDERS[selected_provider]

        badge = "무료" if cfg["free"] else "유료"
        st.caption(f"{badge} | 모델: `{cfg['model']}`")
        st.markdown(f"**API Key 발급:** {cfg['key_url']}")

        api_key_input = st.text_input(
            "API Key 입력", type="password", value=st.session_state.api_key
        )

        if st.button("연결 확인", type="primary", use_container_width=True):
            if not api_key_input:
                st.error("API Key를 입력해주세요")
            else:
                with st.spinner("연결 확인 중..."):
                    try:
                        client = OpenAI(api_key=api_key_input, base_url=cfg["base_url"])
                        client.chat.completions.create(
                            model=cfg["model"],
                            messages=[{"role": "user", "content": "Hi"}],
                            max_tokens=5,
                        )
                        st.session_state.llm_connected = True
                        st.session_state.api_key = api_key_input
                        st.success(f"연결 성공! {selected_provider}")
                    except Exception as e:
                        st.session_state.llm_connected = False
                        st.error(f"연결 실패: {e}")

        if st.session_state.llm_connected:
            st.info(f"연결됨: {selected_provider}")
        else:
            st.warning("LLM 미연결")

        st.divider()
        st.header("DB 현황")
        if os.path.exists(DB_PATH):
            conn = get_db()
            total = pd.read_sql("SELECT COUNT(*) as cnt FROM participants", conn).iloc[0, 0]
            healthy = pd.read_sql("SELECT COUNT(*) as cnt FROM participants WHERE covid_status='healthy'", conn).iloc[0, 0]
            ill = total - healthy
            conn.close()
            st.metric("총 참여자", f"{total}명")
            st.metric("건강", f"{healthy}명")
            st.metric("질환/노출", f"{ill}명")
        else:
            st.error("DB 없음. build_db.py를 실행하세요.")

        st.divider()
        st.header("테이블 스키마")
        st.code(DB_SCHEMA, language="sql")

    # ── 메인 영역: 탭 ──
    tab1, tab2, tab3 = st.tabs(["자연어 질의", "데이터 탐색", "질의 히스토리"])

    # === TAB 1: 자연어 질의 ===
    with tab1:
        st.subheader("자연어로 데이터 조회")

        example_questions = [
            "전체 참여자 수와 COVID 상태별 분포는?",
            "국가별 참여자 수는?",
            "30세 이상 남성의 COVID 상태 분포는?",
            "기저질환이 있는 참여자 중 호흡기 질환자는?",
            "나이대별 COVID 상태 분포는?",
            "카르나타카 주의 참여자 목록은?",
            "흡연자 중 COVID 상태가 healthy가 아닌 사람은?",
            "여성 참여자의 평균 나이와 COVID 상태 분포는?",
            "기저질환 수가 2개 이상인 참여자의 상세 정보는?",
            "인도의 주(state)별 참여자 수 Top 10은?",
        ]

        selected = st.selectbox("예시 질문 선택", ["직접 입력"] + example_questions)
        question = st.text_input(
            "질문을 입력하세요",
            value="" if selected == "직접 입력" else selected,
        )

        api_key = st.session_state.api_key

        if st.button("조회", type="primary", use_container_width=True) and question:
            if not st.session_state.llm_connected:
                st.error("먼저 사이드바에서 API Key를 입력하고 연결 확인을 해주세요.")
            else:
                provider_cfg = LLM_PROVIDERS[st.session_state.get("llm_provider", provider_names[0])]

                # Step 1: SQL 생성
                with st.spinner("SQL 생성 중..."):
                    sql = text_to_sql(question, api_key, provider_cfg)

                st.markdown("**생성된 SQL:**")
                st.code(sql, language="sql")

                # Step 2: SQL 실행
                with st.spinner("데이터 조회 중..."):
                    try:
                        conn = get_db()
                        result_df = pd.read_sql(sql, conn)
                        conn.close()

                        st.markdown(f"**조회 결과** ({len(result_df)}행)")
                        st.dataframe(result_df, use_container_width=True)

                        # Step 3: 자동 시각화
                        fig = auto_visualize(result_df)
                        if fig:
                            st.pyplot(fig)
                            plt.close(fig)

                        # Step 4: 자연어 요약
                        with st.spinner("결과 요약 중..."):
                            summary = summarize_result(question, sql, result_df, api_key, provider_cfg)
                        st.info(summary)

                        # 히스토리 저장
                        st.session_state.query_history.append({
                            "질문": question,
                            "SQL": sql,
                            "결과행수": len(result_df),
                            "요약": summary[:100] + "..." if len(summary) > 100 else summary,
                        })

                    except Exception as e:
                        st.error(f"SQL 실행 오류: {e}")
                        st.info("질문을 다시 수정하여 시도해보세요.")

    # === TAB 2: 데이터 탐색 ===
    with tab2:
        st.subheader("데이터 탐색")

        if os.path.exists(DB_PATH):
            conn = get_db()

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**COVID 상태별 분포**")
                df1 = pd.read_sql(
                    "SELECT covid_status, COUNT(*) as 인원수 FROM participants GROUP BY covid_status ORDER BY 인원수 DESC",
                    conn,
                )
                fig1, ax1 = plt.subplots(figsize=(8, 4))
                colors = ["#2ecc71", "#e74c3c", "#f39c12"]
                ax1.bar(df1["covid_status"], df1["인원수"], color=colors[: len(df1)])
                ax1.set_title("COVID 상태별 분포")
                ax1.set_ylabel("인원수")
                plt.xticks(rotation=20, ha="right", fontsize=9)
                plt.tight_layout()
                st.pyplot(fig1)

            with col2:
                st.markdown("**나이대별 분포**")
                df2 = pd.read_sql(
                    "SELECT age_group, COUNT(*) as 인원수 FROM participants GROUP BY age_group ORDER BY age_group",
                    conn,
                )
                fig2, ax2 = plt.subplots(figsize=(8, 4))
                ax2.bar(df2["age_group"], df2["인원수"], color="#3498db")
                ax2.set_title("나이대별 분포")
                ax2.set_ylabel("인원수")
                plt.tight_layout()
                st.pyplot(fig2)

            col3, col4 = st.columns(2)

            with col3:
                st.markdown("**국가별 분포**")
                df3 = pd.read_sql(
                    "SELECT country, COUNT(*) as 인원수 FROM participants GROUP BY country ORDER BY 인원수 DESC",
                    conn,
                )
                st.dataframe(df3, use_container_width=True)

            with col4:
                st.markdown("**기저질환 현황**")
                df4 = pd.read_sql(
                    """SELECT
                        SUM(diabetes) as 당뇨,
                        SUM(asthma) as 천식,
                        SUM(smoker) as 흡연,
                        SUM(hypertension) as 고혈압,
                        SUM(fever) as 발열
                    FROM participants""",
                    conn,
                )
                disease_df = df4.T.reset_index()
                disease_df.columns = ["기저질환", "인원수"]
                fig4, ax4 = plt.subplots(figsize=(8, 4))
                ax4.bar(disease_df["기저질환"], disease_df["인원수"], color="#9b59b6")
                ax4.set_title("기저질환 분포")
                ax4.set_ylabel("인원수")
                plt.tight_layout()
                st.pyplot(fig4)

            st.divider()
            st.markdown("**전체 데이터 미리보기**")
            df_all = pd.read_sql("SELECT * FROM participants LIMIT 20", conn)
            st.dataframe(df_all, use_container_width=True)

            conn.close()

    # === TAB 3: 질의 히스토리 ===
    with tab3:
        st.subheader("질의 히스토리")
        if st.session_state.query_history:
            hist_df = pd.DataFrame(st.session_state.query_history)
            st.dataframe(hist_df, use_container_width=True)

            if st.button("히스토리 초기화"):
                st.session_state.query_history = []
                st.rerun()
        else:
            st.info("아직 질의 기록이 없습니다. '자연어 질의' 탭에서 질문을 해보세요.")


if __name__ == "__main__":
    main()
