from pydantic import BaseModel, Field, model_validator


class IngestRequest(BaseModel):
    source_url: str | None = None
    text: str | None = None

    @model_validator(mode="after")
    def _one_source_required(self):
        if not self.source_url and not self.text:
            raise ValueError("Provide either 'source_url' or 'text'")
        return self


class IngestResponse(BaseModel):
    document_id: str
    num_chunks: int
    status: str


class QueryRequest(BaseModel):
    document_id: str
    question: str
    top_k: int | None = None


class QueryResponse(BaseModel):
    query_id: int
    answer: str
    retrieval_attempts: int
    query_rewritten: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    groundedness_score: float
    unsupported_claims: list[str] = Field(default_factory=list)


class UserCreateRequest(BaseModel):
    username: str
    role: str = "viewer"

    @model_validator(mode="after")
    def _valid_role(self):
        if self.role not in ("admin", "editor", "viewer"):
            raise ValueError("role must be one of: admin, editor, viewer")
        return self


class UserResponse(BaseModel):
    id: str
    username: str
    role: str
    api_key: str | None = None


class AclGrantRequest(BaseModel):
    user_id: str
    permission: str = "read"

    @model_validator(mode="after")
    def _valid_permission(self):
        if self.permission not in ("read", "write"):
            raise ValueError("permission must be 'read' or 'write'")
        return self


class FeedbackRequest(BaseModel):
    query_id: int
    thumbs_up: bool | None = None
    rating: int | None = None
    comment: str | None = None

    @model_validator(mode="after")
    def _one_signal_required(self):
        if self.thumbs_up is None and self.rating is None:
            raise ValueError("Provide at least one of 'thumbs_up' or 'rating'")
        if self.rating is not None and not (1 <= self.rating <= 5):
            raise ValueError("rating must be between 1 and 5")
        return self


class FeedbackResponse(BaseModel):
    id: int
    query_id: int
    thumbs_up: bool | None
    rating: int | None
    comment: str | None
