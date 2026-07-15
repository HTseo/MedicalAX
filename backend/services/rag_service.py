import json
import os
import sqlite3

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from services import ml_assets

AUDIO_TYPE_DESCRIPTIONS = {
    "breathing-deep": "깊게 들이쉬고 내쉬는 심호흡 소리. 폐활량과 호흡 패턴의 이상을 포착하기 위한 녹음.",
    "breathing-shallow": "얕고 빠른 호흡 소리. 짧은 호흡 주기에서의 이상 징후를 포착.",
    "cough-heavy": "세게 내는 기침 소리. 강한 기침에서 나타나는 잡음/진동 특성을 분석.",
    "cough-shallow": "약하게 내는 기침 소리. 약한 기침에서의 음향 특성을 분석.",
    "counting-fast": "숫자를 빠르게 세는 발화. 빠른 발화 시 호흡 조절 능력을 반영.",
    "counting-normal": "숫자를 보통 속도로 세는 발화. 평상시 발화 패턴의 기준선 역할.",
    "vowel-a": "'아' 모음을 길게 발성. 성대 진동과 공명 특성을 분석.",
    "vowel-e": "'에' 모음을 길게 발성. 다른 모음 대비 공명 주파수 비교에 사용.",
    "vowel-o": "'오' 모음을 길게 발성. 저주파 공명 특성을 분석.",
}


def _static_documents():
    return [
        {
            "id": "project:overview",
            "category": "프로젝트 개요",
            "text": (
                "이 프로젝트는 Coswara 스타일의 COVID-19 호흡기 음성 데이터셋을 이용해 참여자의 COVID 상태를 "
                "분류하는 머신러닝 데모다. 참여자 1명당 breathing-deep, breathing-shallow, cough-heavy, "
                "cough-shallow, counting-fast, counting-normal, vowel-a, vowel-e, vowel-o 총 9종의 wav 음성 파일과 "
                "나이/성별/기저질환/COVID 상태 등의 메타데이터를 수집한다. 클래스는 healthy(건강), "
                "resp_illness_not_identified(호흡기 질환 미확인), no_resp_illness_exposed(호흡기 질환 없음, 노출됨) "
                "3종이며 건강군이 대다수를 차지하는 불균형 데이터셋이다."
            ),
        },
        {
            "id": "project:features",
            "category": "특징 추출 방법론",
            "text": (
                "각 wav 파일에서 librosa로 22050Hz 샘플링레이트 기준 음향 특징을 추출한다. MFCC 13차 계수와 그 "
                "delta(1차 미분), delta-delta(2차 미분)를 각각 평균/표준편차로 요약해 78개 특징을 만들고, "
                "여기에 Spectral Centroid(음색 밝기), Spectral Bandwidth(주파수 확산), Spectral Rolloff, "
                "Zero Crossing Rate(파형이 0을 지나는 빈도, 잡음/마찰음 특성), RMS Energy(음량), "
                "Chroma(음높이 특성)의 평균/표준편차를 추가한다. 9종의 음성 유형마다 이 특징들을 따로 추출해 "
                "접두어를 붙여 하나의 행(참여자)으로 합친다."
            ),
        },
        {
            "id": "project:audio-types",
            "category": "음성 유형",
            "text": "수집하는 9종 음성 유형과 각각의 의미: "
            + " ".join(f"{k}: {v}" for k, v in AUDIO_TYPE_DESCRIPTIONS.items()),
        },
        {
            "id": "project:training",
            "category": "모델 학습 방법론",
            "text": (
                "특징 데이터를 StandardScaler로 정규화하고 LabelEncoder로 라벨을 정수화한 뒤, 80/20 비율로 "
                "stratified split을 수행한다. Random Forest, XGBoost, LightGBM, SVM, Logistic Regression 5개 "
                "모델을 동일한 데이터로 학습하고 class_weight='balanced' 옵션으로 클래스 불균형을 보정한다. "
                "5-fold StratifiedKFold 교차검증으로 F1(weighted) 점수를 비교하며, weighted F1이 가장 높은 "
                "모델을 best_model로 저장한다."
            ),
        },
    ]


def _participant_documents():
    if os.path.exists(config.DB_PATH):
        try:
            conn = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
            df = pd.read_sql("SELECT * FROM participants", conn)
            conn.close()
            docs = []
            for _, row in df.iterrows():
                text = (
                    f"참여자 ID {row['participant_id']}. 나이 {row['age']}세 ({row.get('age_group', '')}). "
                    f"성별 {row['gender']}. 국가 {row.get('country', '')}, 주/도 {row.get('state_province', '')}, "
                    f"도시 {row.get('city', '')}. COVID 상태: {row['covid_status']}. "
                    f"당뇨 {'있음' if row['diabetes'] else '없음'}, 천식 {'있음' if row['asthma'] else '없음'}, "
                    f"흡연 {'함' if row['smoker'] else '안함'}, 고혈압 {'있음' if row['hypertension'] else '없음'}, "
                    f"발열 {'있음' if row['fever'] else '없음'}. 기저질환 수 {row.get('comorbidity_count', 0)}개."
                )
                docs.append({"id": f"participant:{row['participant_id']}", "category": "참여자", "text": text})
            return docs
        except Exception:
            pass  # DB exists but query failed (e.g. stale schema) -> fall back to features.csv

    df = ml_assets.load_features()
    if df is None:
        return []

    docs = []
    for _, row in df.fillna(0).iterrows():
        gender = "남성" if row.get("gender") == 1 else "여성"
        text = (
            f"참여자 ID {row['id']}. 나이 {row.get('age')}세. 성별 {gender}. "
            f"COVID 상태: {row.get('covid_status')}. "
            f"당뇨 {'있음' if row.get('diabetes') else '없음'}, 천식 {'있음' if row.get('asthma') else '없음'}, "
            f"흡연 {'함' if row.get('smoker') else '안함'}, 고혈압 {'있음' if row.get('ht') else '없음'}, "
            f"발열 {'있음' if row.get('fever') else '없음'}."
        )
        docs.append({"id": f"participant:{row['id']}", "category": "참여자", "text": text})
    return docs


def _model_documents():
    report_path = os.path.join(config.RESULTS_DIR, "classification_reports.json")
    if not os.path.exists(report_path):
        return []

    with open(report_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    docs = []
    for name, res in results.items():
        text = (
            f"{name} 모델 성능. Accuracy {res['accuracy']}, F1(weighted) {res['f1_weighted']}, "
            f"F1(macro) {res['f1_macro']}, 5-fold 교차검증 F1 평균 {res['cv_f1_mean']} "
            f"(표준편차 {res['cv_f1_std']})."
        )
        docs.append({"id": f"model:{name}", "category": "모델 성능", "text": text})
    return docs


def build_corpus() -> list:
    docs = []
    docs.extend(_participant_documents())
    docs.extend(_model_documents())
    docs.extend(_static_documents())
    return docs


def retrieve(question: str, top_k: int = 5) -> list:
    docs = build_corpus()
    if not docs:
        return []

    texts = [d["text"] for d in docs]
    # 한국어는 조사/어미가 붙어 단어 단위 토큰이 잘 안 맞는다(예: "추출한다" vs "추출").
    # 문자 n-gram 기반으로 바꾸면 형태소 분석기 없이도 부분 문자열 매칭으로 훨씬 잘 검색된다.
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform(texts)
    query_vec = vectorizer.transform([question])
    scores = cosine_similarity(query_vec, matrix)[0]

    ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)
    return [
        {"id": d["id"], "category": d["category"], "text": d["text"], "score": round(float(s), 4)}
        for d, s in ranked[:top_k]
        if s > 0
    ]


def corpus_stats() -> dict:
    docs = build_corpus()
    by_category: dict = {}
    for d in docs:
        by_category[d["category"]] = by_category.get(d["category"], 0) + 1
    return {"total_documents": len(docs), "by_category": by_category}
