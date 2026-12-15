"""The shapes of what the API accepts and returns (Pydantic). FastAPI validates every request body against
them and answers 422 with the reason when it does not fit, before any code of ours runs; the same models
describe the API on /docs.

Who uses it: api/app.py (request bodies and response models), api/agent_service.py (to_answer()),
api/jobs.py (the state of a background job).
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..widgets.spec import Widget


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


class PendingActionOut(BaseModel):
    """A side effect the agent proposed; it runs only after POST /actions/{id}/approve with the same key."""

    id: str
    tool: str = Field(description="What would run, e.g. save_report.")
    title: str = Field(description="The title the user gave (for save_report).")
    expires_in: int = Field(description="Seconds the action waits for approval.")


class ActionOut(BaseModel):
    """The state of a proposed action after approve or reject."""

    id: str
    tool: str
    state: str = Field(description="done (it ran) or rejected")
    result: dict | None = Field(default=None, description="What the tool returned, e.g. {status, file}.")


class AgentOut(BaseModel):
    """The agent's answer and what it took to get it."""

    answer: str | None = Field(description="The answer with citations [D007#12], or None if there is none.")
    sources: list[str] = Field(description="The refs cited in the answer, in order of first use.")
    stop: str = Field(description='"answer", or the limit that stopped the agent, e.g. "max_usd: ..."')
    partial: bool = Field(description="True when a limit stopped the agent and the answer may be incomplete.")
    tools: list[ToolCallOut]
    widget: Widget | None = Field(default=None, description="A chart or table of price table rows that goes with "
                                  "the answer; every value carries the ref of its row.")
    pending_action: PendingActionOut | None = Field(default=None, description="A side effect waiting for "
                                                    "the client's approval (POST /actions/{id}/approve).")
    model: str = Field(description="The model that wrote the answer.")
    degraded: list[str] = Field(default_factory=list, description="What was replaced by something weaker for this "
                                "answer: backup_model (the main model did not answer), search_without_vectors "
                                "(the search used words only and may have missed a source). Usually empty.")
    usd: float = Field(description="What this request cost: 0 when the answer came from the cache.")
    seconds: float
    cached: bool = Field(description="True when the answer was served from the cache, without the model.")
    trace_id: str


class ErrorOut(BaseModel):
    """The body of every error answer of ours (401, 429, 502, 503); FastAPI's own 422 has its own shape."""

    detail: str


class ChecklistIn(BaseModel):
    """A buyer's checklist: several questions answered in the background (POST /jobs/checklist)."""

    model_config = ConfigDict(extra="forbid")
    questions: list[str] = Field(min_length=1, max_length=10,
                                 description="1 to 10 questions; each is answered as POST /agent would answer it.")

    @field_validator("questions")
    @classmethod
    def each_question_fits(cls, questions):
        """Every question has the same length limits as AgentIn.question."""
        for q in questions:
            if not 2 <= len(q.strip()) <= 2000:
                raise ValueError("every question must have 2 to 2000 characters")
        return questions


class JobAccepted(BaseModel):
    """The answer to POST /jobs/checklist (202): where to ask for the result."""

    job_id: str
    status_url: str


class JobItem(BaseModel):
    """One question of a job and what happened to it."""

    question: str
    status: str = Field(description="done, budget (today's budget ran out) or error")
    answer: AgentOut | None = None
    detail: str | None = None


class JobOut(BaseModel):
    """The state of a background job (GET /jobs/{id})."""

    job_id: str
    status: str = Field(description="queued, running, done or failed")
    total: int
    processed: int
    usd: float = Field(description="What the answered questions cost together.")
    items: list[JobItem] = Field(description="The questions answered so far, in the order they were asked.")
    created_at: str
    finished_at: str | None = None
