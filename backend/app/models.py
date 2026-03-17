from pydantic import BaseModel
from typing import Any, Dict, List, Optional


class IngestResponse(BaseModel):
    indexed_docs: int
    indexed_chunks: int


class AskRequest(BaseModel):
    query: str
    k: Optional[int] = 4
    filter_titles: Optional[List[str]] = None  # scope retrieval to specific doc titles


class Citation(BaseModel):
    title: str
    section: Optional[str] = None


class Chunk(BaseModel):
    title: str
    section: Optional[str] = None
    text: str
    score: float = 0.0


class AskResponse(BaseModel):
    query: str
    answer: str
    citations: List[Citation]
    chunks: List[Chunk]
    metrics: Dict[str, Any]


class MetricsResponse(BaseModel):
    total_docs: int
    total_chunks: int
    avg_retrieval_latency_ms: float
    avg_generation_latency_ms: float
    embedding_model: str
    llm_model: str
