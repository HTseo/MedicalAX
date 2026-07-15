from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from services import data_upload_service
from services.data_upload_service import DataUploadError

router = APIRouter(prefix="/api/data", tags=["data"])


@router.get("/status")
def status():
    return data_upload_service.get_status()


@router.post("/metadata")
async def upload_metadata(file: UploadFile = File(...)):
    content = await file.read()
    try:
        df = data_upload_service.parse_metadata_file(content, file.filename or "")
        return data_upload_service.append_metadata_rows(df)
    except DataUploadError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/participant")
async def add_participant(
    participant_id: str = Form(""),
    age: int = Form(...),
    gender: str = Form(...),
    covid_status: str = Form(...),
    diabetes: bool = Form(False),
    asthma: bool = Form(False),
    smoker: bool = Form(False),
    hypertension: bool = Form(False),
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

    fields = {
        "id": participant_id,
        "age": age,
        "gender": gender,
        "covid_status": covid_status,
        "diabetes": diabetes,
        "asthma": asthma,
        "smoker": smoker,
        "hypertension": hypertension,
        "fever": fever,
    }

    try:
        return data_upload_service.add_single_participant(fields, files)
    except DataUploadError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/audio-folder")
async def upload_audio_folder(files: list[UploadFile] = File(...)):
    items = []
    for f in files:
        content = await f.read()
        items.append((f.filename or "", content))
    return data_upload_service.save_audio_folder_files(items)
