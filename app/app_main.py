"""
COVID-19 음성 분류 통합 시스템
- 모델 개발/평가
- 모델 추론 (WAV 업로드)
- Text-to-SQL (Groq LLM)
"""
import os
import sys
import json
import pickle
import sqlite3
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display
from openai import OpenAI
from sklearn.preprocessing import label_binarize

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from feature_extraction import extract_features_from_audio, AUDIO_TYPES

FEATURES_PATH = os.path.join(BASE_DIR, "data", "features", "features.csv")
TRAIN_PATH = os.path.join(BASE_DIR, "data", "train", "train.csv")
TEST_PATH = os.path.join(BASE_DIR, "data", "test", "test.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DB_PATH = os.path.join(BASE_DIR, "covid_audio.db")

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# ── LLM 설정 ──
LLM_PROVIDERS = {
    "Groq - Llama 3.3 70B": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    "Groq - Llama 3.1 8B": {"base_url": "https://api.groq.com/openai/v1", "model": "llama-3.1-8b-instant"},
    "Groq - Gemma 2 9B": {"base_url": "https://api.groq.com/openai/v1", "model": "gemma2-9b-it"},
    "Groq - Mixtral 8x7B": {"base_url": "https://api.groq.com/openai/v1", "model": "mixtral-8x7b-32768"},
}

DB_SCHEMA_TEXT = """
CREATE TABLE participants (
    participant_id TEXT PRIMARY KEY,
    country TEXT,           -- 'India','Canada','United States','Argentina'
    age INTEGER,            -- 19~72
    record_date TEXT,
    covid_status TEXT,      -- 'healthy','resp_illness_not_identified','no_resp_illness_exposed'
    gender TEXT,            -- 'male','female'
    state_province TEXT,    -- 주/도
    city TEXT,
    diabetes INTEGER,       -- 0 or 1
    asthma INTEGER,
    smoker INTEGER,
    hypertension INTEGER,
    fever INTEGER,
    audio_file_count INTEGER,
    age_group TEXT,         -- '25세이하','26-35세','36-45세','46-55세','56세이상'
    comorbidity_count INTEGER
);
-- 76 rows, COVID-19 음성 수집 참여자
"""

FEW_SHOT = """
Q: 국가별 참여자 수는?
SQL: SELECT country, COUNT(*) as cnt FROM participants GROUP BY country ORDER BY cnt DESC;
Q: 기저질환이 있는 참여자 중 호흡기 질환자는?
SQL: SELECT * FROM participants WHERE comorbidity_count > 0 AND covid_status != 'healthy';
Q: 나이대별 COVID 상태 분포는?
SQL: SELECT age_group, covid_status, COUNT(*) as cnt FROM participants GROUP BY age_group, covid_status ORDER BY age_group;
Q: 30세 이상 남성의 COVID 상태 분포는?
SQL: SELECT covid_status, COUNT(*) as cnt FROM participants WHERE age >= 30 AND gender = 'male' GROUP BY covid_status;
Q: 평균 나이가 가장 높은 COVID 상태는?
SQL: SELECT covid_status, ROUND(AVG(age),1) as avg_age, COUNT(*) as cnt FROM participants GROUP BY covid_status ORDER BY avg_age DESC;
"""


# ── 캐시 함수 ──
@st.cache_data
def load_features():
    if os.path.exists(FEATURES_PATH):
        return pd.read_csv(FEATURES_PATH)
    return None


@st.cache_resource
def load_model_assets():
    assets = {}
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    le_path = os.path.join(MODELS_DIR, "label_encoder.pkl")
    fc_path = os.path.join(MODELS_DIR, "feature_columns.pkl")
    if not all(os.path.exists(p) for p in [scaler_path, le_path, fc_path]):
        return None
    with open(scaler_path, "rb") as f:
        assets["scaler"] = pickle.load(f)
    with open(le_path, "rb") as f:
        assets["label_encoder"] = pickle.load(f)
    with open(fc_path, "rb") as f:
        assets["feature_columns"] = pickle.load(f)
    assets["models"] = {}
    for fname in os.listdir(MODELS_DIR):
        if fname.endswith(".pkl") and fname not in ["scaler.pkl", "label_encoder.pkl", "feature_columns.pkl"]:
            model_name = fname.replace(".pkl", "").replace("_", " ").title()
            with open(os.path.join(MODELS_DIR, fname), "rb") as f:
                assets["models"][model_name] = pickle.load(f)
    return assets


def get_default_api_key():
    env_path = r"C:\Dev\trade-ax\trade-production\.env"
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            for line in f:
                if line.startswith("GROQ_API_KEY="):
                    return line.split("=", 1)[1].strip()
    return ""


# ═══════════════════════════════════════════
# 메인 앱
# ═══════════════════════════════════════════
def main():
    st.set_page_config(page_title="COVID-19 Audio ML System", layout="wide")
    st.title("COVID-19 음성 분류 통합 시스템")
    st.caption("ML 모델 개발 | 추론 | Text-to-SQL")

    # ── 세션 초기화 ──
    if "llm_connected" not in st.session_state:
        st.session_state.llm_connected = False
    if "api_key" not in st.session_state:
        st.session_state.api_key = get_default_api_key()

    features_df = load_features()
    assets = load_model_assets()

    # ── 사이드바 ──
    with st.sidebar:
        st.header("LLM 설정 (Text-to-SQL)")
        provider = st.selectbox("LLM 선택", list(LLM_PROVIDERS.keys()), key="llm_provider")
        cfg = LLM_PROVIDERS[provider]
        st.caption(f"모델: `{cfg['model']}`")
        api_key = st.text_input("Groq API Key", type="password", value=st.session_state.api_key)

        if st.button("연결 확인", type="primary", use_container_width=True):
            if not api_key:
                st.error("API Key를 입력하세요")
            else:
                try:
                    client = OpenAI(api_key=api_key, base_url=cfg["base_url"])
                    client.chat.completions.create(model=cfg["model"], messages=[{"role": "user", "content": "Hi"}], max_tokens=5)
                    st.session_state.llm_connected = True
                    st.session_state.api_key = api_key
                    st.success(f"연결 성공!")
                except Exception as e:
                    st.session_state.llm_connected = False
                    st.error(f"연결 실패: {e}")

        if st.session_state.llm_connected:
            st.info(f"연결됨: {provider}")
        else:
            st.warning("LLM 미연결")

        st.divider()
        st.header("파이프라인 실행")
        if st.button("특징 추출", use_container_width=True):
            with st.spinner("음성 특징 추출 중..."):
                os.system(f'python "{os.path.join(BASE_DIR, "feature_extraction.py")}"')
            st.success("완료!")
            st.rerun()
        if st.button("모델 학습", use_container_width=True):
            with st.spinner("5개 모델 학습 중..."):
                os.system(f'python "{os.path.join(BASE_DIR, "train.py")}"')
            st.success("완료!")
            st.rerun()

        st.divider()
        st.header("저장된 모델")
        if os.path.exists(MODELS_DIR):
            for mf in sorted(os.listdir(MODELS_DIR)):
                if mf.endswith(".pkl") and mf not in ["scaler.pkl", "label_encoder.pkl", "feature_columns.pkl"]:
                    size = os.path.getsize(os.path.join(MODELS_DIR, mf))
                    st.text(f"  {mf} ({size/1024:.1f}KB)")

    # ── 탭 구성 ──
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "1. 데이터 요약",
        "2. 모델 성능 비교",
        "3. Confusion Matrix",
        "4. Feature Importance",
        "5. 추론 (Inference)",
        "6. Text-to-SQL",
    ])

    # ════════════════════════════════════════
    # TAB 1: 데이터 요약
    # ════════════════════════════════════════
    with tab1:
        st.header("데이터셋 요약")
        if features_df is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("전체 참여자", len(features_df))
            c2.metric("특징 수", len(features_df.columns) - 2)
            c3.metric("클래스 수", features_df["covid_status"].nunique())

            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("클래스 분포")
                class_counts = features_df["covid_status"].value_counts()
                fig, ax = plt.subplots(figsize=(6, 4))
                class_counts.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c", "#f39c12"])
                ax.set_title("COVID 상태 분포")
                ax.set_ylabel("인원수")
                plt.xticks(rotation=30, ha="right")
                plt.tight_layout()
                st.pyplot(fig)

            with col_b:
                st.subheader("나이 분포")
                fig2, ax2 = plt.subplots(figsize=(6, 4))
                features_df["age"].hist(bins=15, ax=ax2, color="#3498db", edgecolor="white")
                ax2.set_title("나이 분포")
                ax2.set_xlabel("나이")
                plt.tight_layout()
                st.pyplot(fig2)

            col_e, col_f = st.columns(2)
            with col_e:
                st.subheader("성별 분포")
                fig3, ax3 = plt.subplots(figsize=(6, 4))
                gender_counts = features_df["gender"].map({1: "남성", 0: "여성"}).value_counts()
                gender_counts.plot(kind="bar", ax=ax3, color=["#3498db", "#e91e63"])
                ax3.set_ylabel("인원수")
                plt.xticks(rotation=0)
                plt.tight_layout()
                st.pyplot(fig3)

            with col_f:
                st.subheader("기저질환 분포")
                comorbidity_cols = [c for c in ["diabetes", "asthma", "smoker", "ht", "fever"] if c in features_df.columns]
                if comorbidity_cols:
                    fig4, ax4 = plt.subplots(figsize=(6, 4))
                    features_df[comorbidity_cols].sum().plot(kind="bar", ax=ax4, color="#9b59b6")
                    ax4.set_ylabel("인원수")
                    plt.xticks(rotation=0)
                    plt.tight_layout()
                    st.pyplot(fig4)

            # 학습/테스트 분할 정보
            train_path = os.path.join(BASE_DIR, "data", "train", "train.csv")
            test_path = os.path.join(BASE_DIR, "data", "test", "test.csv")
            if os.path.exists(train_path) and os.path.exists(test_path):
                train_df = pd.read_csv(train_path)
                test_df = pd.read_csv(test_path)
                st.subheader("학습/테스트 분할")
                ct1, ct2 = st.columns(2)
                ct1.metric("학습 데이터", f"{len(train_df)}명")
                ct2.metric("테스트 데이터", f"{len(test_df)}명")
        else:
            st.warning("특징 데이터 없음. 사이드바에서 '특징 추출'을 실행하세요.")

    # ════════════════════════════════════════
    # TAB 2: 모델 성능 비교
    # ════════════════════════════════════════
    with tab2:
        st.header("모델 성능 비교")
        report_path = os.path.join(RESULTS_DIR, "classification_reports.json")
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                all_results = json.load(f)

            rows = []
            for name, res in all_results.items():
                rows.append({
                    "모델": name, "Accuracy": res["accuracy"],
                    "F1 (Weighted)": res["f1_weighted"], "F1 (Macro)": res["f1_macro"],
                    "CV F1 Mean": res["cv_f1_mean"], "CV F1 Std": res["cv_f1_std"],
                })
            summary_df = pd.DataFrame(rows)
            st.dataframe(summary_df.style.highlight_max(
                subset=["Accuracy", "F1 (Weighted)", "F1 (Macro)", "CV F1 Mean"], color="#2ecc71"
            ), use_container_width=True)

            comp_img = os.path.join(RESULTS_DIR, "model_comparison.png")
            if os.path.exists(comp_img):
                st.image(comp_img, caption="모델별 성능 비교")

            roc_img = os.path.join(RESULTS_DIR, "roc_curves.png")
            if os.path.exists(roc_img):
                st.subheader("ROC Curve")
                st.image(roc_img)

            st.subheader("Classification Report")
            sel = st.selectbox("모델 선택", list(all_results.keys()), key="tab2_model")
            if sel:
                st.dataframe(pd.DataFrame(all_results[sel]["classification_report"]).T, use_container_width=True)
        else:
            st.warning("학습 결과 없음. 사이드바에서 '모델 학습'을 실행하세요.")

    # ════════════════════════════════════════
    # TAB 3: Confusion Matrix
    # ════════════════════════════════════════
    with tab3:
        st.header("Confusion Matrix")
        cm_img = os.path.join(RESULTS_DIR, "confusion_matrices.png")
        if os.path.exists(cm_img):
            st.image(cm_img, use_column_width=True)
        else:
            st.warning("이미지 없음.")

    # ════════════════════════════════════════
    # TAB 4: Feature Importance
    # ════════════════════════════════════════
    with tab4:
        st.header("Feature Importance (Random Forest)")
        fi_img = os.path.join(RESULTS_DIR, "feature_importance.png")
        if os.path.exists(fi_img):
            st.image(fi_img, use_column_width=True)
        else:
            st.warning("이미지 없음.")

    # ════════════════════════════════════════
    # TAB 5: 추론 (Inference)
    # ════════════════════════════════════════
    with tab5:
        st.header("모델 추론 (Inference)")

        if assets is None:
            st.error("모델이 로드되지 않았습니다. 사이드바에서 '모델 학습'을 실행하세요.")
        else:
            selected_model_name = st.selectbox("사용할 모델", list(assets["models"].keys()), key="inf_model")

            input_mode = st.radio(
                "입력 방식 선택",
                ["CSV/특징 데이터 업로드 (가공된 데이터)", "WAV 음성 파일 업로드 (원본 데이터)"],
                key="inf_mode",
                horizontal=True,
            )

            # ── 방식 A: CSV/특징 데이터 업로드 ──
            if input_mode == "CSV/특징 데이터 업로드 (가공된 데이터)":
                st.subheader("특징 데이터로 추론")

                sub_mode = st.radio(
                    "데이터 소스",
                    ["기존 테스트 데이터에서 선택", "CSV 파일 업로드"],
                    key="inf_sub_mode",
                    horizontal=True,
                )

                if sub_mode == "기존 테스트 데이터에서 선택":
                    st.info("학습에 사용된 features.csv에서 참여자를 선택하여 추론합니다.")
                    if os.path.exists(FEATURES_PATH):
                        feat_df = pd.read_csv(FEATURES_PATH).fillna(0)
                        participant_ids = feat_df["id"].tolist()
                        selected_pid = st.selectbox("참여자 선택", participant_ids, key="inf_pid")

                        if st.button("추론 실행", type="primary", use_container_width=True, key="inf_run_feat"):
                            row_data = feat_df[feat_df["id"] == selected_pid].iloc[0]
                            actual_label = row_data.get("covid_status", "unknown")
                            fc = assets["feature_columns"]
                            row_vals = [row_data.get(col, 0) for col in fc]
                            X_new = np.array(row_vals, dtype=float).reshape(1, -1)
                            X_new = assets["scaler"].transform(X_new)

                            model = assets["models"][selected_model_name]
                            le = assets["label_encoder"]
                            pred = model.predict(X_new)[0]
                            proba = model.predict_proba(X_new)[0]
                            pred_label = le.inverse_transform([pred])[0]

                            st.success("추론 완료!")
                            status_kr = {"healthy": "건강", "resp_illness_not_identified": "호흡기 질환 (미확인)", "no_resp_illness_exposed": "호흡기 질환 없음 (노출됨)"}
                            color_map = {"healthy": "🟢", "resp_illness_not_identified": "🔴", "no_resp_illness_exposed": "🟡"}

                            cr1, cr2 = st.columns([1, 2])
                            with cr1:
                                icon = color_map.get(pred_label, "⚪")
                                st.markdown(f"### {icon} 예측: {status_kr.get(pred_label, pred_label)}")
                                actual_icon = color_map.get(actual_label, "⚪")
                                st.markdown(f"### {actual_icon} 실제: {status_kr.get(actual_label, actual_label)}")
                                match = "✅ 정답" if pred_label == actual_label else "❌ 오답"
                                st.markdown(f"**결과: {match}**")

                            with cr2:
                                prob_df = pd.DataFrame({"클래스": le.classes_, "확률": proba}).sort_values("확률", ascending=False)
                                fig_p, ax_p = plt.subplots(figsize=(8, 3))
                                colors_bar = ["#2ecc71" if c == pred_label else "#bdc3c7" for c in prob_df["클래스"]]
                                ax_p.barh(prob_df["클래스"], prob_df["확률"], color=colors_bar)
                                ax_p.set_xlim(0, 1)
                                ax_p.set_title("예측 확률 분포")
                                for ib, (val, cls) in enumerate(zip(prob_df["확률"], prob_df["클래스"])):
                                    ax_p.text(val + 0.02, ib, f"{val:.3f}", va="center")
                                plt.tight_layout()
                                st.pyplot(fig_p)

                            with st.expander("참여자 상세 정보"):
                                info_cols = {"age": "나이", "gender": "성별(1=남,0=여)", "diabetes": "당뇨", "asthma": "천식", "smoker": "흡연", "ht": "고혈압", "fever": "발열"}
                                info_data = {v: row_data.get(k, 0) for k, v in info_cols.items()}
                                st.json(info_data)
                    else:
                        st.warning("features.csv가 없습니다. 사이드바에서 '특징 추출'을 실행하세요.")

                else:  # CSV 파일 업로드
                    st.info("features.csv와 동일한 형식의 CSV를 업로드하세요. 여러 행이면 일괄 추론합니다.")
                    uploaded_csv = st.file_uploader("CSV 파일 업로드", type=["csv"], key="inf_csv_upload")

                    if uploaded_csv and st.button("일괄 추론 실행", type="primary", use_container_width=True, key="inf_run_csv"):
                        input_df = pd.read_csv(uploaded_csv).fillna(0)
                        fc = assets["feature_columns"]
                        model = assets["models"][selected_model_name]
                        le = assets["label_encoder"]

                        # feature_columns에 맞게 정렬
                        X_all = np.array([[row.get(col, 0) for col in fc] for _, row in input_df.iterrows()], dtype=float)
                        X_all = assets["scaler"].transform(X_all)

                        preds = model.predict(X_all)
                        probas = model.predict_proba(X_all)
                        pred_labels = le.inverse_transform(preds)

                        result_df = pd.DataFrame({
                            "ID": input_df["id"] if "id" in input_df.columns else range(len(input_df)),
                            "예측 결과": pred_labels,
                        })
                        # 실제 라벨이 있으면 비교
                        if "covid_status" in input_df.columns:
                            result_df["실제 값"] = input_df["covid_status"].values
                            result_df["정답 여부"] = (result_df["예측 결과"] == result_df["실제 값"]).map({True: "✅", False: "❌"})
                            accuracy = (result_df["예측 결과"] == result_df["실제 값"]).mean()
                            st.metric("정확도", f"{accuracy:.1%}")

                        # 클래스별 확률 추가
                        for i, cls in enumerate(le.classes_):
                            result_df[f"P({cls})"] = [round(float(p[i]), 3) for p in probas]

                        st.success(f"{len(result_df)}건 추론 완료!")
                        st.dataframe(result_df, use_container_width=True)

                        # 예측 분포 시각화
                        fig_dist, ax_dist = plt.subplots(figsize=(8, 4))
                        pd.Series(pred_labels).value_counts().plot(kind="bar", ax=ax_dist, color=["#2ecc71", "#e74c3c", "#f39c12"])
                        ax_dist.set_title("예측 결과 분포")
                        ax_dist.set_ylabel("건수")
                        plt.xticks(rotation=30, ha="right")
                        plt.tight_layout()
                        st.pyplot(fig_dist)

            # ── 방식 B: WAV 음성 파일 업로드 ──
            else:
                st.subheader("WAV 음성 파일 업로드")
                st.info("각 유형별 WAV 파일을 업로드하세요. 일부만 업로드해도 추론 가능합니다.")

                uploaded_files = {}
                cols = st.columns(3)
                for i, audio_type in enumerate(AUDIO_TYPES):
                    with cols[i % 3]:
                        f = st.file_uploader(f"{audio_type}.wav", type=["wav"], key=f"inf_{audio_type}")
                        if f:
                            uploaded_files[audio_type] = f

                st.subheader("참여자 정보")
                cm1, cm2, cm3 = st.columns(3)
                with cm1:
                    age = st.number_input("나이", 1, 120, 30, key="inf_age")
                    gender = st.selectbox("성별", ["남성", "여성"], key="inf_gender")
                with cm2:
                    diabetes = st.checkbox("당뇨", key="inf_diabetes")
                    asthma = st.checkbox("천식", key="inf_asthma")
                    smoker = st.checkbox("흡연", key="inf_smoker")
                with cm3:
                    ht = st.checkbox("고혈압", key="inf_ht")
                    fever = st.checkbox("발열", key="inf_fever")

                if st.button("추론 실행", type="primary", use_container_width=True, key="inf_run_wav"):
                    if not uploaded_files:
                        st.error("최소 1개 이상의 음성 파일을 업로드하세요.")
                    else:
                        with st.spinner("특징 추출 및 예측 중..."):
                            combined = {}
                            waveform_data = {}

                            for audio_type, uploaded_file in uploaded_files.items():
                                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                                    tmp.write(uploaded_file.read())
                                    tmp_path = tmp.name
                                feats = extract_features_from_audio(tmp_path)
                                if feats:
                                    prefix = audio_type.replace("-", "_")
                                    for k, v in feats.items():
                                        combined[f"{prefix}__{k}"] = v
                                try:
                                    y_audio, sr_audio = librosa.load(tmp_path, sr=22050)
                                    waveform_data[audio_type] = (y_audio, sr_audio)
                                except Exception:
                                    pass
                                os.unlink(tmp_path)

                            combined["age"] = age
                            combined["gender"] = 1 if gender == "남성" else 0
                            combined["diabetes"] = int(diabetes)
                            combined["asthma"] = int(asthma)
                            combined["smoker"] = int(smoker)
                            combined["ht"] = int(ht)
                            combined["fever"] = int(fever)

                            fc = assets["feature_columns"]
                            row = [combined.get(col, 0) for col in fc]
                            X_new = np.array(row).reshape(1, -1)
                            X_new = assets["scaler"].transform(X_new)

                            model = assets["models"][selected_model_name]
                            le = assets["label_encoder"]
                            pred = model.predict(X_new)[0]
                            proba = model.predict_proba(X_new)[0]
                            pred_label = le.inverse_transform([pred])[0]

                        st.success("추론 완료!")
                        status_kr = {"healthy": "건강", "resp_illness_not_identified": "호흡기 질환 (미확인)", "no_resp_illness_exposed": "호흡기 질환 없음 (노출됨)"}
                        color_map = {"healthy": "🟢", "resp_illness_not_identified": "🔴", "no_resp_illness_exposed": "🟡"}

                        cr1, cr2 = st.columns([1, 2])
                        with cr1:
                            icon = color_map.get(pred_label, "⚪")
                            st.markdown(f"### {icon} {status_kr.get(pred_label, pred_label)}")
                            st.markdown(f"**모델:** {selected_model_name}")

                        with cr2:
                            prob_df = pd.DataFrame({"클래스": le.classes_, "확률": proba}).sort_values("확률", ascending=False)
                            fig_p, ax_p = plt.subplots(figsize=(8, 3))
                            colors_bar = ["#2ecc71" if c == pred_label else "#bdc3c7" for c in prob_df["클래스"]]
                            ax_p.barh(prob_df["클래스"], prob_df["확률"], color=colors_bar)
                            ax_p.set_xlim(0, 1)
                            ax_p.set_title("예측 확률 분포")
                            for ib, (val, cls) in enumerate(zip(prob_df["확률"], prob_df["클래스"])):
                                ax_p.text(val + 0.02, ib, f"{val:.3f}", va="center")
                            plt.tight_layout()
                            st.pyplot(fig_p)

                        if waveform_data:
                            st.subheader("업로드된 음성 파형")
                            n = len(waveform_data)
                            fig_w, axes_w = plt.subplots((n + 2) // 3, 3, figsize=(15, 3 * ((n + 2) // 3)))
                            axes_w = np.array(axes_w).flatten() if n > 1 else [axes_w]
                            for iw, (at, (yw, srw)) in enumerate(waveform_data.items()):
                                librosa.display.waveshow(yw, sr=srw, ax=axes_w[iw], alpha=0.7)
                                axes_w[iw].set_title(at, fontsize=10)
                            for iw in range(len(waveform_data), len(axes_w)):
                                fig_w.delaxes(axes_w[iw])
                            plt.tight_layout()
                            st.pyplot(fig_w)

                        with st.expander("추출된 특징 상세"):
                            st.json({k: v for k, v in combined.items() if v != 0})

    # ════════════════════════════════════════
    # TAB 6: Text-to-SQL
    # ════════════════════════════════════════
    with tab6:
        st.header("Text-to-SQL 자연어 질의")

        if not os.path.exists(DB_PATH):
            st.error("DB 없음. build_db.py를 실행하세요.")
        else:
            examples = [
                "직접 입력",
                "전체 참여자 수와 COVID 상태별 분포는?",
                "국가별 참여자 수는?",
                "30세 이상 남성의 COVID 상태 분포는?",
                "기저질환이 있는 참여자 중 호흡기 질환자는?",
                "나이대별 COVID 상태 분포는?",
                "여성 참여자의 평균 나이와 COVID 상태 분포는?",
                "인도의 주(state)별 참여자 수 Top 10은?",
                "흡연자 중 COVID 상태가 healthy가 아닌 사람은?",
                "기저질환 수가 2개 이상인 참여자의 상세 정보는?",
            ]
            selected_q = st.selectbox("예시 질문", examples, key="t2s_example")
            question = st.text_input("질문 입력", value="" if selected_q == "직접 입력" else selected_q, key="t2s_q")

            if st.button("조회", type="primary", use_container_width=True, key="t2s_run") and question:
                if not st.session_state.llm_connected:
                    st.error("먼저 사이드바에서 API Key를 입력하고 연결 확인을 해주세요.")
                else:
                    cfg = LLM_PROVIDERS[st.session_state.get("llm_provider", list(LLM_PROVIDERS.keys())[0])]
                    client = OpenAI(api_key=st.session_state.api_key, base_url=cfg["base_url"])

                    with st.spinner("SQL 생성 중..."):
                        prompt = f"You are a SQL expert. Convert the Korean question to SQLite. Return ONLY the SQL.\n{DB_SCHEMA_TEXT}\nExamples:\n{FEW_SHOT}\nQ: {question}\nSQL:"
                        resp = client.chat.completions.create(
                            model=cfg["model"],
                            messages=[{"role": "user", "content": prompt}],
                            temperature=0, max_tokens=500,
                        )
                        sql = resp.choices[0].message.content.strip().replace("```sql", "").replace("```", "").strip()

                    st.markdown("**생성된 SQL:**")
                    st.code(sql, language="sql")

                    try:
                        conn = sqlite3.connect(DB_PATH)
                        result = pd.read_sql(sql, conn)
                        conn.close()

                        st.markdown(f"**조회 결과** ({len(result)}행)")
                        st.dataframe(result, use_container_width=True)

                        # 자동 시각화
                        num_cols = result.select_dtypes(include=["int64", "float64"]).columns.tolist()
                        str_cols = result.select_dtypes(include=["object"]).columns.tolist()
                        if num_cols and str_cols and len(result) >= 2:
                            fig_t, ax_t = plt.subplots(figsize=(10, max(4, len(result) * 0.35)))
                            if len(result) <= 8:
                                ax_t.bar(result[str_cols[0]].astype(str), result[num_cols[0]], color="#3498db")
                                plt.xticks(rotation=30, ha="right", fontsize=9)
                            else:
                                ax_t.barh(result[str_cols[0]].astype(str), result[num_cols[0]], color="#2ecc71")
                            ax_t.set_title(f"{str_cols[0]} vs {num_cols[0]}")
                            plt.tight_layout()
                            st.pyplot(fig_t)

                        # LLM 요약
                        with st.spinner("결과 요약 중..."):
                            sum_prompt = f"질문: {question}\nSQL: {sql}\n결과:\n{result.to_string()}\n\n위 결과를 한국어로 간결하게 요약하세요."
                            resp2 = client.chat.completions.create(
                                model=cfg["model"],
                                messages=[{"role": "user", "content": sum_prompt}],
                                temperature=0.3, max_tokens=500,
                            )
                            st.info(resp2.choices[0].message.content.strip())

                    except Exception as e:
                        st.error(f"SQL 실행 오류: {e}")

            # DB 현황
            with st.expander("DB 스키마 및 현황 보기"):
                st.code(DB_SCHEMA_TEXT, language="sql")
                conn = sqlite3.connect(DB_PATH)
                total = pd.read_sql("SELECT COUNT(*) as cnt FROM participants", conn).iloc[0, 0]
                st.metric("총 참여자", f"{total}명")
                st.dataframe(pd.read_sql("SELECT * FROM participants LIMIT 10", conn), use_container_width=True)
                conn.close()


if __name__ == "__main__":
    main()
