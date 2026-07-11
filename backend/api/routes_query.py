"""
Query route.

Handles free-form question answering over uploaded papers, delegating
retrieval and LLM logic entirely to core/rag_chain.py.
"""

from fastapi import APIRouter, HTTPException

from core.rag_chain import answer_question
from models.schemas import AskRequest, AskResponse

router = APIRouter()


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty")

    answer = answer_question(request.question, paper_ids=request.paper_ids)
    return AskResponse(answer=answer)