from pydantic import BaseModel, Field


class SearchDocument(BaseModel):
    record_id: str

    product_id: str | None = None

    title: str

    text: str

    content_sha256: str


class SearchFilters(BaseModel):
    product_id: str | None = None

    site: str | None = None

    variable: str | None = None

    units: str | None = None

    require_verified_file: bool = False


class SearchRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
    )

    filters: SearchFilters = Field(
        default_factory=SearchFilters,
    )

    rerank: bool = True


class RankedCandidate(BaseModel):
    record_id: str

    score: float


class SearchResult(BaseModel):
    record_id: str

    product_id: str | None = None

    title: str

    description: str = ""

    source_url: str

    document_text: str

    bm25_score: float | None = None

    dense_score: float | None = None

    rrf_score: float

    reranker_score: float | None = None


class SearchResponse(BaseModel):
    query: str

    total_eligible_documents: int

    latency_ms: float

    results: list[SearchResult]
