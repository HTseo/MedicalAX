from fastapi import APIRouter, HTTPException

import config
from services import pipeline_runner, training_service

router = APIRouter(prefix="/api/pipeline", tags=["pipeline"])


@router.post("/extract-features")
def extract_features():
    job_id = pipeline_runner.start_job(config.FEATURE_EXTRACTION_SCRIPT)
    return {"job_id": job_id}


@router.post("/train")
def train():
    training_service.wipe_models_dir()
    job_id = pipeline_runner.start_job(config.TRAIN_SCRIPT)
    return {"job_id": job_id}


@router.post("/build-db")
def build_db():
    job_id = pipeline_runner.start_job(config.BUILD_DB_SCRIPT)
    return {"job_id": job_id}


@router.get("/status/{job_id}")
def status(job_id: str):
    job = pipeline_runner.get_status(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")

    if job["status"] == "done" and pipeline_runner.get_script_path(job_id) == config.TRAIN_SCRIPT:
        training_service.ensure_default_metadata()

    return job
