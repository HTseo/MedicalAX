from fastapi import APIRouter, HTTPException

from schemas.models import EnsembleBuildRequest
from services import ensemble_service
from services.ensemble_service import EnsembleError

router = APIRouter(prefix="/api/ensemble", tags=["ensemble"])


@router.get("/candidates")
def candidates():
    return ensemble_service.list_ensemble_candidates()


@router.post("/build")
def build(req: EnsembleBuildRequest):
    try:
        return ensemble_service.build_ensemble(req.base_model_names, req.method, req.output_name, req.weights)
    except EnsembleError as e:
        raise HTTPException(status_code=400, detail=str(e))
