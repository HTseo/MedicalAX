import io

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from schemas.models import ParticipantInferenceRequest
from services import inference_service
from services.inference_service import AssetsUnavailableError

router = APIRouter(prefix="/api/inference", tags=["inference"])


@router.get("/participant-ids")
def participant_ids():
    return inference_service.participant_ids()


@router.post("/participant")
def infer_participant(req: ParticipantInferenceRequest):
    try:
        return inference_service.predict_participant(req.model_name, req.participant_id)
    except AssetsUnavailableError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/csv")
async def infer_csv(model_name: str = Form(...), file: UploadFile = File(...)):
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        return inference_service.predict_csv(model_name, df)
    except AssetsUnavailableError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/wav")
async def infer_wav(
    model_name: str = Form(...),
    age: int = Form(30),
    gender: str = Form("male"),
    diabetes: bool = Form(False),
    asthma: bool = Form(False),
    smoker: bool = Form(False),
    ht: bool = Form(False),
    fever: bool = Form(False),
    breathing_deep: UploadFile | None = File(None, alias="breathing-deep"),
    breathing_shallow: UploadFile | None = File(None, alias="breathing-shallow"),
    cough_heavy: UploadFile | None = File(None, alias="cough-heavy"),
    cough_shallow: UploadFile | None = File(None, alias="cough-shallow"),
    counting_fast: UploadFile | None = File(None, alias="counting-fast"),
    counting_normal: UploadFile | None = File(None, alias="counting-normal"),
    vowel_a: UploadFile | None = File(None, alias="vowel-a"),
    vowel_e: UploadFile | None = File(None, alias="vowel-e"),
    vowel_o: UploadFile | None = File(None, alias="vowel-o"),
):
    uploaded = {
        "breathing-deep": breathing_deep,
        "breathing-shallow": breathing_shallow,
        "cough-heavy": cough_heavy,
        "cough-shallow": cough_shallow,
        "counting-fast": counting_fast,
        "counting-normal": counting_normal,
        "vowel-a": vowel_a,
        "vowel-e": vowel_e,
        "vowel-o": vowel_o,
    }
    files = {}
    for audio_type, upload in uploaded.items():
        if upload is not None:
            files[audio_type] = await upload.read()

    if not files:
        raise HTTPException(status_code=400, detail="최소 1개 이상의 음성 파일을 업로드하세요.")

    demographics = {
        "age": age,
        "gender": gender,
        "diabetes": diabetes,
        "asthma": asthma,
        "smoker": smoker,
        "ht": ht,
        "fever": fever,
    }

    try:
        return inference_service.predict_wav(model_name, files, demographics)
    except AssetsUnavailableError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
