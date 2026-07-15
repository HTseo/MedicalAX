"""
COVID-19 음성 분류 - 모델 추론 UI (Streamlit)
새로운 WAV 파일을 업로드하여 COVID 상태를 예측
"""
import os
import sys
import tempfile
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import librosa.display

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from feature_extraction import extract_features_from_audio, AUDIO_TYPES

MODELS_DIR = os.path.join(BASE_DIR, "models")

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="COVID-19 Audio ML - Predict", layout="wide")
st.title("COVID-19 음성 분류 - 추론 (Inference)")


@st.cache_resource
def load_model_assets():
    """저장된 모델, 스케일러, 인코더 로드"""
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

    # 사용 가능한 모델 목록
    assets["models"] = {}
    for fname in os.listdir(MODELS_DIR):
        if fname.endswith(".pkl") and fname not in ["scaler.pkl", "label_encoder.pkl", "feature_columns.pkl"]:
            model_name = fname.replace(".pkl", "").replace("_", " ").title()
            with open(os.path.join(MODELS_DIR, fname), "rb") as f:
                assets["models"][model_name] = pickle.load(f)

    return assets


assets = load_model_assets()

if assets is None:
    st.error("모델이 로드되지 않았습니다. train.py를 먼저 실행하세요.")
    st.stop()

# --- 사이드바 ---
with st.sidebar:
    st.header("설정")
    selected_model_name = st.selectbox(
        "사용할 모델 선택",
        list(assets["models"].keys()),
        index=0,
    )
    st.divider()
    st.markdown("### 음성 파일 유형 (9종)")
    for at in AUDIO_TYPES:
        st.text(f"  - {at}.wav")

    st.divider()
    st.markdown("### 사용 방법")
    st.markdown("""
    1. 왼쪽에서 모델을 선택합니다
    2. 음성 파일을 업로드합니다
    3. '추론 실행' 버튼을 클릭합니다
    4. 결과를 확인합니다
    """)

# --- 메인 영역 ---
st.subheader("음성 파일 업로드")
st.info("각 음성 유형별로 WAV 파일을 업로드하세요. 일부만 업로드해도 추론 가능합니다.")

uploaded_files = {}
cols = st.columns(3)
for i, audio_type in enumerate(AUDIO_TYPES):
    with cols[i % 3]:
        f = st.file_uploader(
            f"{audio_type}.wav",
            type=["wav"],
            key=f"upload_{audio_type}",
        )
        if f is not None:
            uploaded_files[audio_type] = f

# 추가 메타데이터 입력
st.subheader("참여자 정보 (선택사항)")
col_m1, col_m2, col_m3 = st.columns(3)
with col_m1:
    age = st.number_input("나이", min_value=1, max_value=120, value=30)
    gender = st.selectbox("성별", ["남성", "여성"])
with col_m2:
    diabetes = st.checkbox("당뇨")
    asthma = st.checkbox("천식")
    smoker = st.checkbox("흡연")
with col_m3:
    ht = st.checkbox("고혈압")
    fever = st.checkbox("발열")

st.divider()

# --- 추론 실행 ---
if st.button("추론 실행", type="primary", use_container_width=True):
    if not uploaded_files:
        st.error("최소 1개 이상의 음성 파일을 업로드하세요.")
    else:
        with st.spinner("음성 특징 추출 및 예측 중..."):
            combined_features = {}

            # 각 음성 파일에서 특징 추출
            waveform_data = {}
            for audio_type, uploaded_file in uploaded_files.items():
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                feats = extract_features_from_audio(tmp_path)
                if feats:
                    prefix = audio_type.replace("-", "_")
                    for k, v in feats.items():
                        combined_features[f"{prefix}__{k}"] = v

                # 파형 데이터 저장
                try:
                    y, sr = librosa.load(tmp_path, sr=22050)
                    waveform_data[audio_type] = (y, sr)
                except Exception:
                    pass

                os.unlink(tmp_path)

            # 메타데이터 추가
            combined_features["age"] = age
            combined_features["gender"] = 1 if gender == "남성" else 0
            combined_features["diabetes"] = 1 if diabetes else 0
            combined_features["asthma"] = 1 if asthma else 0
            combined_features["smoker"] = 1 if smoker else 0
            combined_features["ht"] = 1 if ht else 0
            combined_features["fever"] = 1 if fever else 0

            # feature_columns 기준으로 정렬 (없는 특징은 0으로)
            feature_cols = assets["feature_columns"]
            row = [combined_features.get(col, 0) for col in feature_cols]
            X_new = np.array(row).reshape(1, -1)
            X_new = assets["scaler"].transform(X_new)

            # 예측
            model = assets["models"][selected_model_name]
            le = assets["label_encoder"]
            pred = model.predict(X_new)[0]
            proba = model.predict_proba(X_new)[0]
            pred_label = le.inverse_transform([pred])[0]

        # --- 결과 표시 ---
        st.success("추론 완료!")

        st.subheader("예측 결과")
        col_r1, col_r2 = st.columns([1, 2])

        with col_r1:
            # 상태별 색상
            color_map = {
                "healthy": "🟢",
                "resp_illness_not_identified": "🔴",
                "no_resp_illness_exposed": "🟡",
            }
            status_kr = {
                "healthy": "건강",
                "resp_illness_not_identified": "호흡기 질환 (미확인)",
                "no_resp_illness_exposed": "호흡기 질환 없음 (노출됨)",
            }
            icon = color_map.get(pred_label, "⚪")
            st.markdown(f"### {icon} {status_kr.get(pred_label, pred_label)}")
            st.markdown(f"**모델:** {selected_model_name}")

        with col_r2:
            st.markdown("#### 클래스별 확률")
            prob_df = pd.DataFrame({
                "클래스": le.classes_,
                "확률": proba,
            }).sort_values("확률", ascending=False)

            fig_prob, ax_prob = plt.subplots(figsize=(8, 3))
            colors = ["#2ecc71" if c == pred_label else "#bdc3c7" for c in prob_df["클래스"]]
            ax_prob.barh(prob_df["클래스"], prob_df["확률"], color=colors)
            ax_prob.set_xlim(0, 1)
            ax_prob.set_xlabel("확률")
            ax_prob.set_title("예측 확률 분포")
            for idx_bar, (val, cls) in enumerate(zip(prob_df["확률"], prob_df["클래스"])):
                ax_prob.text(val + 0.02, idx_bar, f"{val:.3f}", va="center")
            plt.tight_layout()
            st.pyplot(fig_prob)

        # 음성 파형 시각화
        if waveform_data:
            st.subheader("업로드된 음성 파형")
            n_files = len(waveform_data)
            fig_wave, axes_wave = plt.subplots(
                (n_files + 2) // 3, 3, figsize=(15, 3 * ((n_files + 2) // 3))
            )
            if n_files == 1:
                axes_wave = np.array([axes_wave]).flatten()
            else:
                axes_wave = axes_wave.flatten()

            for idx_w, (atype, (y_w, sr_w)) in enumerate(waveform_data.items()):
                ax_w = axes_wave[idx_w]
                librosa.display.waveshow(y_w, sr=sr_w, ax=ax_w, alpha=0.7)
                ax_w.set_title(atype, fontsize=10)
                ax_w.set_xlabel("")

            for idx_w in range(len(waveform_data), len(axes_wave)):
                fig_wave.delaxes(axes_wave[idx_w])

            plt.tight_layout()
            st.pyplot(fig_wave)

        # 추출된 특징 요약
        with st.expander("추출된 특징 상세 보기"):
            feat_summary = {k: v for k, v in combined_features.items() if v != 0}
            st.json(feat_summary)
