"""FastAPI dependencies: what an endpoint gets from outside through Depends(...).

    require_key   the client name of a valid X-API-Key, or 401
    admit         count the request and reserve its budget: 429 over a limit, 503 without Redis
    require_admin the same, if the client is in PROPDOC_ADMINS, or 403 (GET /metrics)
    get_service   the AgentService built in the lifespan
    get_cache     the AnswerCache over the Redis of the lifespan
    get_queue     the arq queue that background jobs go to

Everything that talks to the outside world (the model, the MCP server, Redis) reaches the endpoints
only through these functions, so a test replaces it with one line and never touches the network:
    app.dependency_overrides[get_service] = lambda: FakeService()

Who uses it: api/app.py (the endpoints); tests/test_api.py (the overrides).
"""

import os
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader

from .keys import client_for
from .limits import LimitExceeded, LimitsUnavailable

# auto_error=False: a missing header reaches require_key, which answers with our 401 message
key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="The client's API key")


def require_key(request: Request, key: Annotated[str | None, Depends(key_header)]) -> str:
    """The name of the calling client. 401 if the key is missing or unknown; the keys were loaded once at
    start-up into app.state.keys."""
    keys = request.app.state.keys
    if not keys:
        raise HTTPException(401, "no API keys are configured on the server (PROPDOC_API_KEYS)")
    name = client_for(key, keys)
    if name is None:
        raise HTTPException(401, "missing or unknown API key (header X-API-Key)",
                            headers={"WWW-Authenticate": "APIKey"})
    return name


def get_service(request: Request):
    """The AgentService of this process (api/agent_service.py), created in the lifespan."""
    return request.app.state.service


async def admit(request: Request, client: Annotated[str, Depends(require_key)]):
    """Let one request of `client` in: count it against the per-minute limit and reserve the most it may cost
    from today's budget (api/limits.py). Returns (client, Reservation); the endpoint settles the reservation
    with the real cost, or app.bad_body() gives it back. Runs before a stream starts, so a refused stream is a plain 429, not an event."""
    limits = request.app.state.limits
    try:
        await limits.count_request(client)
        reservation = await limits.reserve(client, request.app.state.max_usd)
    except LimitExceeded as e:
        await request.app.state.observer.refused(client)  # for GET /metrics
        raise HTTPException(429, str(e), headers={"Retry-After": str(e.retry_after)}) from None
    except LimitsUnavailable:
        raise HTTPException(503, "the rate limiter is unavailable, try again later",
                            headers={"Retry-After": "30"}) from None
    request.state.reservation = reservation  # for app.bad_body(): a refused body never reaches the endpoint
    return client, reservation


def require_admin(client: Annotated[str, Depends(require_key)]) -> str:
    """The client name if it is listed in PROPDOC_ADMINS (comma separated), else 403: /metrics shows what every
    client spends, which is nobody else's business."""
    if client not in {name.strip() for name in os.getenv("PROPDOC_ADMINS", "").split(",")}:
        raise HTTPException(403, "this key may not read the metrics (PROPDOC_ADMINS)")
    return client


def get_cache(request: Request):
    """The answer cache (api/cache.py) of this process."""
    return request.app.state.cache


def get_queue(request: Request):
    """The arq queue (api/worker.py takes the jobs from it); tests replace it with a fake."""
    return request.app.state.queue
