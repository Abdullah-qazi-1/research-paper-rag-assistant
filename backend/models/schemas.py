"""
Pydantic request/response models for the FastAPI routes.

Keeping all schemas in one place makes it easy to see the full API
contract at a glance and avoids circular imports between route files.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class UploadedPaperInfo(BaseModel):
    paper_id: str
    filename: str
    total_pages: int
    sections_detected: List[str]
    chunks_created: int


class UploadResponse(BaseModel):
    papers: List[UploadedPaperInfo]
    errors: List[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    question: str
    paper_ids: Optional[List[str]] = None


class AskResponse(BaseModel):
    answer: str


class PaperIdsRequest(BaseModel):
    paper_ids: Optional[List[str]] = None


class SummarizeRequest(BaseModel):
    paper_id: str


class CompareRequest(BaseModel):
    paper_a: str
    paper_b: str


class TaskResponse(BaseModel):
    result: str


class ExportRequest(BaseModel):
    text: str
    title: str = "Research Assistant Export"


class PaperSummary(BaseModel):
    paper_id: str
    filename: str


class PaperListResponse(BaseModel):
    papers: List[PaperSummary]


class DeletePaperResponse(BaseModel):
    paper_id: str
    deleted: bool