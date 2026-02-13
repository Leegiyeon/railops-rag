from typing import List
from pydantic import BaseModel


class AskRequest(BaseModel):
    ask: str


class AskData(BaseModel):
    answer: str
    keyword: List[str]
    page: int
    similarity: float


class AskResponse(BaseModel):
    status: str
    data: AskData


class IngestRequest(BaseModel):
    pdf_path: str
    doc_id: str


class IngestResponse(BaseModel):
    status: str
    inserted_chunks: int
