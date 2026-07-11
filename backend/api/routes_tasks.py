"""
Task routes.

Each endpoint here maps directly to one task function in core/rag_chain.py,
which handles retrieval, prompt selection, and the Groq LLM call.
"""

from fastapi import APIRouter, HTTPException

from core.rag_chain import (
    compare,
    future_work,
    limitations,
    literature_review,
    methodology,
    research_gaps,
    summarize,
)
from models.schemas import (
    CompareRequest,
    PaperIdsRequest,
    SummarizeRequest,
    TaskResponse,
)

router = APIRouter()


@router.post("/summarize", response_model=TaskResponse)
async def summarize_paper(request: SummarizeRequest):
    result = summarize(request.paper_id)
    return TaskResponse(result=result)


@router.post("/compare", response_model=TaskResponse)
async def compare_papers(request: CompareRequest):
    if request.paper_a == request.paper_b:
        raise HTTPException(
            status_code=400, detail="paper_a and paper_b must be different papers"
        )
    result = compare(request.paper_a, request.paper_b)
    return TaskResponse(result=result)


@router.post("/gaps", response_model=TaskResponse)
async def get_research_gaps(request: PaperIdsRequest):
    result = research_gaps(request.paper_ids)
    return TaskResponse(result=result)


@router.post("/methodology", response_model=TaskResponse)
async def get_methodology(request: PaperIdsRequest):
    result = methodology(request.paper_ids)
    return TaskResponse(result=result)


@router.post("/limitations", response_model=TaskResponse)
async def get_limitations(request: PaperIdsRequest):
    result = limitations(request.paper_ids)
    return TaskResponse(result=result)


@router.post("/future-work", response_model=TaskResponse)
async def get_future_work(request: PaperIdsRequest):
    result = future_work(request.paper_ids)
    return TaskResponse(result=result)


@router.post("/literature-review", response_model=TaskResponse)
async def get_literature_review(request: PaperIdsRequest):
    result = literature_review(request.paper_ids)
    return TaskResponse(result=result)