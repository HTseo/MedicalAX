import json
import os

from fastapi import APIRouter, HTTPException

import config
from schemas.models import SetFinalModelRequest
from services import ml_assets

router = APIRouter(prefix="/api/models", tags=["models"])


def _load_reports():
    if not os.path.exists(os.path.join(config.RESULTS_DIR, "classification_reports.json")):
        return None
    with open(os.path.join(config.RESULTS_DIR, "classification_reports.json"), "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/comparison")
def models_comparison():
    all_results = _load_reports()
    if all_results is None:
        return {"available": False}

    summary = {
        name: {
            "accuracy": res["accuracy"],
            "f1_weighted": res["f1_weighted"],
            "f1_macro": res["f1_macro"],
            "cv_f1_mean": res["cv_f1_mean"],
            "cv_f1_std": res["cv_f1_std"],
        }
        for name, res in all_results.items()
    }
    best_model = max(summary, key=lambda m: summary[m]["f1_weighted"])
    metadata = ml_assets.load_model_metadata() or {}

    return {
        "available": True,
        "models": summary,
        "best_model": best_model,
        "final_model": metadata.get("final_model"),
    }


@router.get("/{model_name}/report")
def model_report(model_name: str):
    all_results = _load_reports()
    if all_results is None:
        raise HTTPException(status_code=404, detail="학습 결과가 없습니다.")
    if model_name not in all_results:
        raise HTTPException(status_code=404, detail=f"모델 '{model_name}'을(를) 찾을 수 없습니다.")
    return all_results[model_name].get("classification_report", {})


@router.get("/list")
def models_list():
    return ml_assets.list_model_files()


@router.get("/metadata")
def models_metadata():
    metadata = ml_assets.load_model_metadata()
    if metadata is None:
        return {"available": False}
    return {"available": True, **metadata}


@router.patch("/final")
def set_final_model(req: SetFinalModelRequest):
    assets = ml_assets.load_model_assets()
    if assets is None or req.model_name not in assets["models"]:
        raise HTTPException(status_code=404, detail=f"모델 '{req.model_name}'을(를) 찾을 수 없습니다.")

    metadata = ml_assets.load_model_metadata()
    if metadata is None:
        raise HTTPException(status_code=409, detail="모델 메타데이터가 없습니다. 먼저 학습을 실행하세요.")

    metadata["final_model"] = req.model_name
    with open(config.MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    ml_assets.clear_cache()

    return {"available": True, **metadata}
