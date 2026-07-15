import json
import os
import pickle
from functools import lru_cache

import pandas as pd

import config
from algorithm_registry import display_name_for_file


@lru_cache(maxsize=1)
def load_features() -> pd.DataFrame | None:
    if os.path.exists(config.FEATURES_PATH):
        return pd.read_csv(config.FEATURES_PATH)
    return None


def load_train_test_counts():
    train_count = None
    test_count = None
    if os.path.exists(config.TRAIN_PATH):
        train_count = len(pd.read_csv(config.TRAIN_PATH))
    if os.path.exists(config.TEST_PATH):
        test_count = len(pd.read_csv(config.TEST_PATH))
    return train_count, test_count


@lru_cache(maxsize=1)
def load_model_assets():
    scaler_path = os.path.join(config.MODELS_DIR, "scaler.pkl")
    le_path = os.path.join(config.MODELS_DIR, "label_encoder.pkl")
    fc_path = os.path.join(config.MODELS_DIR, "feature_columns.pkl")

    if not all(os.path.exists(p) for p in [scaler_path, le_path, fc_path]):
        return None

    assets = {}
    with open(scaler_path, "rb") as f:
        assets["scaler"] = pickle.load(f)
    with open(le_path, "rb") as f:
        assets["label_encoder"] = pickle.load(f)
    with open(fc_path, "rb") as f:
        assets["feature_columns"] = pickle.load(f)

    assets["models"] = {}
    for fname in sorted(os.listdir(config.MODELS_DIR)):
        if fname.endswith(".pkl") and fname not in [
            "scaler.pkl", "label_encoder.pkl", "feature_columns.pkl",
        ]:
            model_name = display_name_for_file(fname)
            with open(os.path.join(config.MODELS_DIR, fname), "rb") as f:
                assets["models"][model_name] = pickle.load(f)

    return assets


def list_model_files():
    if not os.path.exists(config.MODELS_DIR):
        return []
    metadata = load_model_metadata()
    final_model = metadata.get("final_model") if metadata else None
    out = []
    for fname in sorted(os.listdir(config.MODELS_DIR)):
        if fname.endswith(".pkl") and fname not in [
            "scaler.pkl", "label_encoder.pkl", "feature_columns.pkl",
        ]:
            model_name = display_name_for_file(fname)
            size_kb = os.path.getsize(os.path.join(config.MODELS_DIR, fname)) / 1024
            out.append({
                "name": model_name,
                "file": fname,
                "size_kb": round(size_kb, 1),
                "is_final": model_name == final_model,
            })
    return out


@lru_cache(maxsize=1)
def load_model_metadata() -> dict | None:
    if not os.path.exists(config.MODEL_METADATA_PATH):
        return None
    with open(config.MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def clear_cache():
    load_features.cache_clear()
    load_model_assets.cache_clear()
    load_model_metadata.cache_clear()
