from fastapi import APIRouter, HTTPException

from schemas.models import TrainConfigRequest
from services import training_service

router = APIRouter(prefix="/api/training", tags=["training"])


@router.get("/options")
def options():
    return training_service.get_training_options()


@router.post("/run")
def run(req: TrainConfigRequest):
    try:
        job_id = training_service.build_and_start_job(req)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"job_id": job_id}
