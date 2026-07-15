import json
import os
import pickle
import uuid
from datetime import datetime

import config
from algorithm_registry import ALGORITHMS
from services import feature_groups, ml_assets, pipeline_runner


def wipe_models_dir():
    """모든 .pkl(스케일러/라벨인코더/특징목록 포함)을 지운다. 커스텀 학습이 만든
    모델(예: PyTorch MLP)이 남아있으면 레거시 train.py가 새로 쓰는 scaler.pkl/
    feature_columns.pkl과 차원이 안 맞아 추론 시 깨질 수 있으므로, 레거시 경로
    실행 전에도 동일하게 초기화해 "현재 활성 모델 세트"의 일관성을 보장한다."""
    if not os.path.exists(config.MODELS_DIR):
        return
    for fname in os.listdir(config.MODELS_DIR):
        if fname.endswith(".pkl") or fname == "model_metadata.json":
            os.remove(os.path.join(config.MODELS_DIR, fname))


def get_training_options() -> dict:
    df = ml_assets.load_features()
    audio_groups = []
    for key in feature_groups.AUDIO_TYPE_GROUPS:
        count = 0
        if df is not None:
            prefix = f"{key}__"
            count = sum(1 for c in df.columns if c.startswith(prefix))
        audio_groups.append({"key": key, "label": key.replace("_", " ").title(), "column_count": count})

    return {
        "target_columns": feature_groups.TARGET_CANDIDATES,
        "feature_groups": {
            "audio": audio_groups,
            "demographic": feature_groups.DEMOGRAPHIC_COLS,
        },
        "scalers": ["standard", "minmax", "robust", "none"],
        "algorithms": ALGORITHMS,
    }


def build_and_start_job(req) -> str:
    df = ml_assets.load_features()
    if df is None:
        raise ValueError("특징 데이터(features.csv)가 없습니다. 먼저 특징 추출을 실행하세요.")

    resolved_columns = feature_groups.resolve_feature_columns(df.columns, req.target_column, req.feature_groups)
    if not resolved_columns:
        raise ValueError("선택된 특징 그룹에서 사용 가능한 컬럼이 없습니다.")

    job_id = str(uuid.uuid4())
    train_config = {
        "target_column": req.target_column,
        "feature_columns": resolved_columns,
        "feature_groups_selected": req.feature_groups,
        "scaler": req.scaler,
        "test_size": req.test_size,
        "algorithms": req.algorithms,
        "mlp_hidden_sizes": req.mlp_hidden_sizes,
        "mlp_epochs": req.mlp_epochs,
    }
    config_path = os.path.join(config.TRAIN_CONFIGS_DIR, f"{job_id}.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(train_config, f, ensure_ascii=False)

    return pipeline_runner.start_job(config.TRAIN_CUSTOM_SCRIPT, [config_path], job_id=job_id)


def ensure_default_metadata():
    """레거시 train.py(고정 파이프라인) 실행 후 model_metadata.json이 없으면
    label_encoder.pkl로부터 최소한의 메타데이터를 역산해 생성한다."""
    if os.path.exists(config.MODEL_METADATA_PATH):
        return

    le_path = os.path.join(config.MODELS_DIR, "label_encoder.pkl")
    if not os.path.exists(le_path):
        return

    with open(le_path, "rb") as f:
        le = pickle.load(f)

    metadata = {
        "target_column": "covid_status",
        "class_labels": [str(c) for c in le.classes_],
        "feature_groups_selected": feature_groups.ALL_FEATURE_GROUP_KEYS,
        "scaler_type": "standard",
        "test_size": 0.2,
        "algorithms_trained": ["random_forest", "xgboost", "lightgbm", "svm", "logistic_regression"],
        "trained_at": datetime.now().isoformat(),
        "row_counts": {},
        "stratified_split": True,
        "final_model": None,
        "ensembles": [],
    }
    with open(config.MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    ml_assets.clear_cache()
