"""The shapes of what the API accepts and returns (Pydantic). FastAPI validates every request body against
them and answers 422 with the reason when it does not fit, before any code of ours runs; the same models
describe the API on /docs.

Who uses it: api/app.py (request bodies and response models), api/agent_service.py (to_answer()).
"""

from pydantic import BaseModel, ConfigDict, Field


class AgentIn(BaseModel):
    """One question to the agent. Unknown fields are refused, so a typo in a field name is a 422, not a
    silently ignored option."""

    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=2, max_length=2000, description="The buyer's question, in any language.")


class ToolCallOut(BaseModel):
    """One tool call of the agent, without its arguments and result (those stay in the trace)."""

    name: str
    status: str = Field(description="ok, error, blocked, denied, unavailable, schema_error or skipped")
    ms: int


class AgentOut(BaseModel):
    """The agent's answer and what it took to get it."""

    answer: str | None = Field(description="The answer with citations [D007#12], or None if there is none.")
    sources: list[str] = Field(description="The refs cited in the answer, in order of first use.")
    stop: str = Field(description='"answer", or the limit that stopped the agent, e.g. "max_usd: ..."')
    partial: bool = Field(description="True when a limit stopped the agent and the answer may be incomplete.")
    tools: list[ToolCallOut]
    model: str
    usd: float = Field(description="What this request cost: 0 when the answer came from the cache.")
    seconds: float
    cached: bool = Field(description="True when the answer was served from the cache, without the model.")
    trace_id: str


class ErrorOut(BaseModel):
    """The body of every error answer of ours (401, 429, 502, 503); FastAPI's own 422 has its own shape."""

    detail: str
