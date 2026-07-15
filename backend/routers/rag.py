from fastapi import APIRouter

import config
from schemas.models import RagQueryRequest
from services import llm_client, rag_service

router = APIRouter(prefix="/api/rag", tags=["rag"])


@router.get("/corpus-stats")
def corpus_stats():
    return rag_service.corpus_stats()


@router.post("/query")
def query(req: RagQueryRequest):
    retrieved = rag_service.retrieve(req.question, top_k=req.top_k)
    if not retrieved:
        return {
            "retrieved": [],
            "answer": None,
            "error": "검색 가능한 문서가 없습니다. 먼저 '데이터 추가' 후 특징 추출을 실행하세요.",
        }

    api_key = req.api_key or config.GROQ_API_KEY_DEFAULT
    try:
        answer = llm_client.answer_with_rag(req.question, retrieved, req.provider, api_key)
    except Exception as e:
        return {"retrieved": retrieved, "answer": None, "error": f"답변 생성 실패: {e}"}

    return {"retrieved": retrieved, "answer": answer, "error": None}
