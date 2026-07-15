import json
import os
import pickle
import re

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

import config
from algorithm_registry import ALGORITHMS
from ml_wrappers import ManualStackingEnsemble, ManualVotingEnsemble
from services import ml_assets

RESERVED_SLUGS = set(ALGORITHMS) | {"scaler", "label_encoder", "feature_columns", "best_model", "model_metadata"}


class EnsembleError(Exception):
    pass


def _slugify(name: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z가-힣]+", "_", name.strip().lower()).strip("_")
    return slug or "ensemble"


def build_ensemble(base_model_names: list, method: str, output_name: str, weights: list | None = None) -> dict:
    assets = ml_assets.load_model_assets()
    if assets is None:
        raise EnsembleError("모델이 로드되지 않았습니다. 먼저 모델 학습을 실행하세요.")

    missing = [n for n in base_model_names if n not in assets["models"]]
    if missing:
        raise EnsembleError(f"찾을 수 없는 모델: {', '.join(missing)}")
    if len(base_model_names) < 2:
        raise EnsembleError("앙상블에는 최소 2개 이상의 모델이 필요합니다.")

    slug = _slugify(output_name)
    if slug in RESERVED_SLUGS:
        raise EnsembleError(f"'{output_name}'은(는) 기본 알고리즘과 이름이 충돌합니다. 다른 이름을 사용하세요.")

    base_models = {name: assets["models"][name] for name in base_model_names}

    metadata = ml_assets.load_model_metadata() or {}
    target_column = metadata.get("target_column", "covid_status")
    feature_cols = assets["feature_columns"]
    le = assets["label_encoder"]

    if method == "voting":
        ensemble = ManualVotingEnsemble(base_models, weights=weights)
    elif method == "stacking":
        train_df = pd.read_csv(config.TRAIN_PATH).fillna(0)
        X_train = train_df[feature_cols].values
        X_train_scaled = assets["scaler"].transform(X_train)
        y_train_encoded = le.transform(train_df[target_column])
        ensemble = ManualStackingEnsemble(base_models)
        ensemble.fit_meta(X_train_scaled, y_train_encoded)
    else:
        raise EnsembleError(f"알 수 없는 앙상블 방식: {method}")

    # 테스트셋으로 평가
    test_df = pd.read_csv(config.TEST_PATH).fillna(0)
    X_test = test_df[feature_cols].values
    X_test_scaled = assets["scaler"].transform(X_test)
    y_test_encoded = le.transform(test_df[target_column])

    y_pred = ensemble.predict(X_test_scaled)
    class_names = [str(c) for c in le.classes_]

    acc = accuracy_score(y_test_encoded, y_pred)
    f1_w = f1_score(y_test_encoded, y_pred, average="weighted")
    f1_macro = f1_score(y_test_encoded, y_pred, average="macro")
    report = classification_report(
        y_test_encoded, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    metrics = {
        "accuracy": round(float(acc), 4),
        "f1_weighted": round(float(f1_w), 4),
        "f1_macro": round(float(f1_macro), 4),
        "cv_f1_mean": None,
        "cv_f1_std": None,
        "classification_report": report,
    }

    model_path = os.path.join(config.MODELS_DIR, f"{slug}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(ensemble, f)

    reports_path = os.path.join(config.RESULTS_DIR, "classification_reports.json")
    all_reports = {}
    if os.path.exists(reports_path):
        with open(reports_path, "r", encoding="utf-8") as f:
            all_reports = json.load(f)
    all_reports[output_name] = metrics
    with open(reports_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2, ensure_ascii=False, default=str)

    metadata.setdefault("ensembles", [])
    metadata["ensembles"] = [e for e in metadata["ensembles"] if e.get("name") != output_name]
    metadata["ensembles"].append({
        "name": output_name,
        "file": f"{slug}.pkl",
        "method": method,
        "base_models": base_model_names,
    })
    with open(config.MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    ml_assets.clear_cache()

    return {"file": f"{slug}.pkl", "display_name": output_name, "metrics": metrics}


def list_ensemble_candidates() -> list:
    metadata = ml_assets.load_model_metadata() or {}
    ensemble_names = {e["name"] for e in metadata.get("ensembles", [])}
    return [m for m in ml_assets.list_model_files() if m["name"] not in ensemble_names and m["name"] != "Best Model"]
