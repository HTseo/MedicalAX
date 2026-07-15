from fastapi import APIRouter, Response

from schemas.models import InferenceReportRequest
from services import report_service

router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.post("/inference")
def inference_report(req: InferenceReportRequest):
    pdf_bytes = report_service.build_pdf(req.model_dump())
    filename = f"inference_report_{req.mode}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
