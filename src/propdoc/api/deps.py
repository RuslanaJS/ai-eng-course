"""FastAPI dependencies: what an endpoint gets from outside through Depends(...).

    require_key   the client name of a valid X-API-Key, or 401
    get_service   the AgentService built in the lifespan

Everything that talks to the outside world (the model, the MCP server, later Redis) reaches the endpoints
only through these functions, so a test replaces it with one line and never touches the network:
    app.dependency_overrides[get_service] = lambda: FakeService()

Who uses it: api/app.py (the endpoints); tests/test_api.py (the overrides).
"""

from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader

from .keys import client_for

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
