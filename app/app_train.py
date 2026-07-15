"""
COVID-19 음성 분류 - 모델 개발/평가 UI (Streamlit)
"""
import os
import sys
import json
import pickle
import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, roc_curve, auc,
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import StratifiedKFold, cross_val_score
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

FEATURES_PATH = os.path.join(BASE_DIR, "data", "features", "features.csv")
TRAIN_PATH = os.path.join(BASE_DIR, "data", "train", "train.csv")
TEST_PATH = os.path.join(BASE_DIR, "data", "test", "test.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DB_PATH = os.path.join(BASE_DIR, "covid_audio.db")

# ── Text-to-SQL 설정 ──
LLM_PROVIDERS = {
    "Groq - Llama 3.3 70B": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    "Groq - Llama 3.1 8B": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.1-8b-instant"},
    "Groq - Gemma 2 9B": {"base_url": "https://api.groq.com/openai/v1", "model": "gemma2-9b-it"},
    "Groq - Mixtral 8x7B": {"base_url": "https://api.groq.com/openai/v1", "model": "mixtral-8x7b-32768"},
}
DB_SCHEMA_TEXT = """
CREATE TABLE participants (
    participant_id TEXT, country TEXT, age INTEGER, record_date TEXT,
    covid_status TEXT, gender TEXT, state_province TEXT, city TEXT,
    diabetes INTEGER, asthma INTEGER, smoker INTEGER, hypertension INTEGER,
    fever INTEGER, audio_file_count INTEGER, age_group TEXT, comorbidity_count INTEGER
);
-- covid_status: 'healthy','resp_illness_not_identified','no_resp_illness_exposed'
"""
FEW_SHOT = """
Q: 국가별 참여자 수는?
SQL: SELECT country, COUNT(*) as cnt FROM participants GROUP BY country ORDER BY cnt DESC;
Q: 기저질환이 있는 참여자 중 호흡기 질환자는?
SQL: SELECT * FROM participants WHERE comorbidity_count > 0 AND covid_status != 'healthy';
Q: 나이대별 COVID 상태 분포는?
SQL: SELECT age_group, covid_status, COUNT(*) as cnt FROM participants GROUP BY age_group, covid_status ORDER BY age_group;
"""

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="COVID-19 Audio ML - Train", layout="wide")
st.title("COVID-19 음성 분류 - 모델 개발/평가 대시보드")


# --- 데이터 로드 ---
@st.cache_data
def load_data():
    features = pd.read_csv(FEATURES_PATH) if os.path.exists(FEATURES_PATH) else None
    train = pd.read_csv(TRAIN_PATH) if os.path.exists(TRAIN_PATH) else None
    test = pd.read_csv(TEST_PATH) if os.path.exists(TEST_PATH) else None
    return features, train, test


features_df, train_df, test_df = load_data()

# ============================================================
# 탭 구성
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. 데이터 요약", "2. 모델 성능 비교", "3. Confusion Matrix", "4. Feature Importance", "5. Text-to-SQL"
])

# --- TAB 1: 데이터 요약 ---
with tab1:
    st.header("데이터셋 요약")

    if features_df is not None:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("전체 참여자 수", len(features_df))
        with col2:
            st.metric("특징(Feature) 수", len(features_df.columns) - 2)
        with col3:
            st.metric("클래스 수", features_df["covid_status"].nunique())

        st.subheader("클래스 분포")
        col_a, col_b = st.columns(2)
        with col_a:
            class_counts = features_df["covid_status"].value_counts()
            st.dataframe(class_counts.reset_index().rename(
                columns={"index": "COVID 상태", "count": "인원수", "covid_status": "COVID 상태"}
            ))
        with col_b:
            fig, ax = plt.subplots(figsize=(6, 4))
            class_counts.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c", "#f39c12"])
            ax.set_title("클래스 분포")
            ax.set_ylabel("인원수")
            ax.set_xlabel("")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            st.pyplot(fig)

        st.subheader("학습/테스트 분할")
        if train_df is not None and test_df is not None:
            col_c, col_d = st.columns(2)
            with col_c:
                st.metric("학습 데이터", f"{len(train_df)}명")
                st.dataframe(train_df["covid_status"].value_counts().reset_index())
            with col_d:
                st.metric("테스트 데이터", f"{len(test_df)}명")
                st.dataframe(test_df["covid_status"].value_counts().reset_index())

        st.subheader("인구통계 분포")
        col_e, col_f = st.columns(2)
        with col_e:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            features_df["age"].hist(bins=15, ax=ax2, color="#3498db", edgecolor="white")
            ax2.set_title("나이 분포")
            ax2.set_xlabel("나이")
            ax2.set_ylabel("인원수")
            plt.tight_layout()
            st.pyplot(fig2)
        with col_f:
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            gender_map = {1: "남성", 0: "여성"}
            gender_counts = features_df["gender"].map(gender_map).value_counts()
            gender_counts.plot(kind="bar", ax=ax3, color=["#3498db", "#e91e63"])
            ax3.set_title("성별 분포")
            ax3.set_ylabel("인원수")
            plt.xticks(rotation=0)
            plt.tight_layout()
            st.pyplot(fig3)

        st.subheader("기저질환 분포")
        comorbidity_cols = ["diabetes", "asthma", "smoker", "ht", "fever"]
        existing_cols = [c for c in comorbidity_cols if c in features_df.columns]
        if existing_cols:
            comorbidity_counts = features_df[existing_cols].sum()
            fig4, ax4 = plt.subplots(figsize=(8, 4))
            comorbidity_counts.plot(kind="bar", ax=ax4, color="#9b59b6")
            ax4.set_title("기저질환 분포")
            ax4.set_ylabel("해당 인원수")
            plt.xticks(rotation=0)
            plt.tight_layout()
            st.pyplot(fig4)
    else:
        st.warning("특징 데이터가 없습니다. feature_extraction.py를 먼저 실행하세요.")

# --- TAB 2: 모델 성능 비교 ---
with tab2:
    st.header("모델 성능 비교")

    report_path = os.path.join(RESULTS_DIR, "classification_reports.json")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)

        # 성능 비교 테이블
        summary_rows = []
        for name, res in all_results.items():
            summary_rows.append({
                "모델": name,
                "Accuracy": res["accuracy"],
                "F1 (Weighted)": res["f1_weighted"],
                "F1 (Macro)": res["f1_macro"],
                "CV F1 Mean": res["cv_f1_mean"],
                "CV F1 Std": res["cv_f1_std"],
            })
        summary_df = pd.DataFrame(summary_rows)
        st.dataframe(summary_df.style.highlight_max(
            subset=["Accuracy", "F1 (Weighted)", "F1 (Macro)", "CV F1 Mean"],
            color="#2ecc71"
        ), use_container_width=True)

        # 모델별 성능 비교 차트
        comp_img = os.path.join(RESULTS_DIR, "model_comparison.png")
        if os.path.exists(comp_img):
            st.image(comp_img, caption="모델별 성능 비교 차트")

        # ROC Curve
        roc_img = os.path.join(RESULTS_DIR, "roc_curves.png")
        if os.path.exists(roc_img):
            st.subheader("ROC Curve 비교")
            st.image(roc_img, caption="ROC Curve - 모델별 비교")

        # 개별 모델 상세
        st.subheader("모델별 Classification Report")
        selected_model = st.selectbox("모델 선택", list(all_results.keys()))
        if selected_model:
            report = all_results[selected_model].get("classification_report", {})
            report_df = pd.DataFrame(report).T
            st.dataframe(report_df, use_container_width=True)
    else:
        st.warning("학습 결과가 없습니다. train.py를 먼저 실행하세요.")

# --- TAB 3: Confusion Matrix ---
with tab3:
    st.header("Confusion Matrix")
    cm_img = os.path.join(RESULTS_DIR, "confusion_matrices.png")
    if os.path.exists(cm_img):
        st.image(cm_img, caption="Confusion Matrix - 모델별 비교", use_column_width=True)
    else:
        st.warning("Confusion Matrix 이미지가 없습니다. train.py를 먼저 실행하세요.")

# --- TAB 4: Feature Importance ---
with tab4:
    st.header("Feature Importance (Random Forest)")
    fi_img = os.path.join(RESULTS_DIR, "feature_importance.png")
    if os.path.exists(fi_img):
        st.image(fi_img, caption="상위 20개 중요 특징", use_column_width=True)
    else:
        st.warning("Feature Importance 이미지가 없습니다.")

# --- TAB 5: Text-to-SQL ---
with tab5:
    st.header("Text-to-SQL 자연어 질의")

    if not os.path.exists(DB_PATH):
        st.error("DB 없음. build_db.py를 먼저 실행하세요.")
    else:
        # 세션 초기화
        if "t2s_connected" not in st.session_state:
            st.session_state.t2s_connected = False
        if "t2s_api_key" not in st.session_state:
            default_key = ""
            env_path = r"C:\Dev\trade-ax\trade-production\.env"
            if os.path.exists(env_path):
                with open(env_path, "r") as f:
                    for line in f:
                        if line.startswith("GROQ_API_KEY="):
                            default_key = line.split("=", 1)[1].strip()
            st.session_state.t2s_api_key = default_key

        col_llm1, col_llm2 = st.columns([1, 2])
        with col_llm1:
            t2s_provider = st.selectbox("LLM 선택", list(LLM_PROVIDERS.keys()), key="t2s_provider")
            t2s_key = st.text_input("Groq API Key", type="password", value=st.session_state.t2s_api_key, key="t2s_key_input")
            if st.button("LLM 연결 확인", key="t2s_connect"):
                try:
                    cfg = LLM_PROVIDERS[t2s_provider]
                    client = OpenAI(api_key=t2s_key, base_url=cfg["base_url"])
                    client.chat.completions.create(model=cfg["model"], messages=[{"role": "user", "content": "Hi"}], max_tokens=5)
                    st.session_state.t2s_connected = True
                    st.session_state.t2s_api_key = t2s_key
                    st.success(f"연결 성공: {t2s_provider}")
                except Exception as e:
                    st.session_state.t2s_connected = False
                    st.error(f"연결 실패: {e}")

        with col_llm2:
            examples = [
                "직접 입력",
                "전체 참여자 수와 COVID 상태별 분포는?",
                "국가별 참여자 수는?",
                "30세 이상 남성의 COVID 상태 분포는?",
                "기저질환이 있는 참여자 중 호흡기 질환자는?",
                "나이대별 COVID 상태 분포는?",
                "여성 참여자의 평균 나이와 COVID 상태 분포는?",
                "인도의 주(state)별 참여자 수 Top 10은?",
            ]
            selected_q = st.selectbox("예시 질문", examples, key="t2s_example")
            t2s_question = st.text_input("질문 입력", value="" if selected_q == "직접 입력" else selected_q, key="t2s_q")

            if st.button("조회", type="primary", key="t2s_run") and t2s_question:
                if not st.session_state.t2s_connected:
                    st.error("먼저 LLM 연결을 확인하세요.")
                else:
                    cfg = LLM_PROVIDERS[t2s_provider]
                    api_key = st.session_state.t2s_api_key
                    client = OpenAI(api_key=api_key, base_url=cfg["base_url"])

                    with st.spinner("SQL 생성 중..."):
                        prompt = f"You are a SQL expert. Convert the Korean question to SQLite. Return ONLY the SQL.\n{DB_SCHEMA_TEXT}\nExamples:\n{FEW_SHOT}\nQ: {t2s_question}\nSQL:"
                        resp = client.chat.completions.create(model=cfg["model"], messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=500)
                        sql = resp.choices[0].message.content.strip().replace("```sql", "").replace("```", "").strip()

                    st.code(sql, language="sql")

                    try:
                        conn = sqlite3.connect(DB_PATH)
                        result = pd.read_sql(sql, conn)
                        conn.close()
                        st.dataframe(result, use_container_width=True)

                        # 자동 시각화
                        num_cols = result.select_dtypes(include=["int64", "float64"]).columns.tolist()
                        str_cols = result.select_dtypes(include=["object"]).columns.tolist()
                        if num_cols and str_cols and len(result) >= 2:
                            fig_t2s, ax_t2s = plt.subplots(figsize=(10, 4))
                            ax_t2s.bar(result[str_cols[0]].astype(str), result[num_cols[0]], color="#3498db")
                            ax_t2s.set_title(f"{str_cols[0]} vs {num_cols[0]}")
                            plt.xticks(rotation=30, ha="right", fontsize=9)
                            plt.tight_layout()
                            st.pyplot(fig_t2s)

                        # LLM 요약
                        with st.spinner("결과 요약 중..."):
                            summary_prompt = f"질문: {t2s_question}\nSQL: {sql}\n결과:\n{result.to_string()}\n\n위 결과를 한국어로 간결하게 요약하세요."
                            resp2 = client.chat.completions.create(model=cfg["model"], messages=[{"role": "user", "content": summary_prompt}], temperature=0.3, max_tokens=500)
                            st.info(resp2.choices[0].message.content.strip())
                    except Exception as e:
                        st.error(f"SQL 실행 오류: {e}")

# --- 사이드바: 학습 실행 ---
with st.sidebar:
    st.header("모델 학습 실행")
    st.markdown("아래 버튼으로 전체 파이프라인을 실행할 수 있습니다.")

    if st.button("1. 특징 추출 실행", use_container_width=True):
        with st.spinner("음성 파일에서 특징 추출 중..."):
            os.system(f'python "{os.path.join(BASE_DIR, "feature_extraction.py")}"')
        st.success("특징 추출 완료!")
        st.rerun()

    if st.button("2. 모델 학습 실행", use_container_width=True):
        with st.spinner("5개 모델 학습 중..."):
            os.system(f'python "{os.path.join(BASE_DIR, "train.py")}"')
        st.success("모델 학습 완료!")
        st.rerun()

    st.divider()
    st.markdown("### 저장된 모델")
    if os.path.exists(MODELS_DIR):
        model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith(".pkl") and f not in ["scaler.pkl", "label_encoder.pkl", "feature_columns.pkl"]]
        for mf in sorted(model_files):
            size = os.path.getsize(os.path.join(MODELS_DIR, mf))
            st.text(f"  {mf} ({size/1024:.1f} KB)")
