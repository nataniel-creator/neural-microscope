from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter

MAX_PROMPT_CHARS = 8000
MAX_NEW_TOKENS = 512


class Generate(BaseModel):
    type: Literal["generate"]
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    max_new_tokens: int | None = Field(None, ge=1, le=MAX_NEW_TOKENS)
    temperature: float | None = Field(None, ge=0, le=5)
    seed: int | None = Field(None, ge=0, lt=2**63)


class Cancel(BaseModel):
    type: Literal["cancel"]


class Select(BaseModel):
    """Chooses the layer and head streamed with every following token."""

    type: Literal["select"]
    layer: int = Field(ge=0)
    head: int = Field(ge=0)


class AttentionRequest(BaseModel):
    type: Literal["attention"]
    step: int = Field(ge=0)
    layer: int = Field(ge=0)
    head: int = Field(ge=0)


client_message = TypeAdapter(
    Annotated[Generate | Cancel | Select | AttentionRequest, Field(discriminator="type")]
)


class TokenRef(BaseModel):
    id: int
    text: str


class CandidateToken(TokenRef):
    probability: float


class Ready(BaseModel):
    type: Literal["ready"] = "ready"
    model: str
    layers: int
    heads: int
    device: str
    max_new_tokens: int
    temperature: float


class Started(BaseModel):
    type: Literal["started"] = "started"
    prompt_tokens: list[TokenRef]


class AttentionRow(BaseModel):
    """Weights over the prompt and all tokens generated before the given step."""

    type: Literal["attention"] = "attention"
    step: int
    layer: int
    head: int
    weights: list[float]


class Token(BaseModel):
    type: Literal["token"] = "token"
    step: int
    id: int
    text: str
    entropy: float
    candidates: list[CandidateToken]
    norms: list[float]
    attention: AttentionRow


class Done(BaseModel):
    type: Literal["done"] = "done"
    reason: Literal["eos", "length", "cancelled", "error"]


class Error(BaseModel):
    type: Literal["error"] = "error"
    message: str
