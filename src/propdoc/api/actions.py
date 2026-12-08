"""Actions that wait for a person's approval: the API's way to let the agent save a report.

    agent wants save_report  -> the guard (autonomy "propose") calls propose(): the action is written to Redis,
                                the model reads "PENDING APPROVAL ... action <id>", nothing runs
    the answer               -> AgentOut.pending_action {id, tool, title, expires_in}
    POST /actions/{id}/approve  (the same API key) -> run_action(): the tool runs once, with the stored arguments
    POST /actions/{id}/reject   -> the action is dropped

Only the approve request runs the tool. Text in the question or in a document cannot approve anything: the
model never sees an approve function, and the arguments it proposed cannot change after the proposal (they are
stored, and approve takes no body). Only the client that made the request can see, approve or reject its action;
another key gets 404, as if it did not exist. An action expires after ACTION_TTL seconds.

Approving twice runs the tool once: the first approve claims the action with SET NX (one atomic Redis command),
a second one gets the stored result, or 409 while the first is still running. save_report itself is idempotent
by the action id and the title (tools.Reports), so even a retry after a crash writes no second file.

The action is one Redis string action:<id> (JSON: client, tool, args, state, result) with a TTL, and the claim
action:<id>:claim.

Who uses it: api/app.py (propose_for() for every agent request, the approve and reject endpoints),
api/agent_service.py (passes propose to the guard).
"""

import json
import uuid

from ..agent.tools import REPORTS, ReportArgs, Reports

ACTION_TTL = 3600  # seconds an action waits for approval
PREFIX = "action:"
RUNNERS = {"save_report": ReportArgs}  # the side effects the API can propose, and their argument models
PENDING = ("PENDING APPROVAL: {name} was not run. The application shows the user a button to approve it "
           "(action {id}); it runs only if the user approves it there, within an hour. Do not call it again; "
           "tell the user that it waits for their approval in the application.")


class ActionError(Exception):
    """An approve or reject that cannot be done: status is the HTTP status for the client (404 or 409)."""

    def __init__(self, status, detail):
        super().__init__(detail)
        self.status, self.detail = status, detail


class Actions:
    """Pending actions of all clients in Redis."""

    def __init__(self, redis, reports=REPORTS, ttl=ACTION_TTL):
        """redis: a redis.asyncio client (fakeredis in tests); reports: the folder the reports go to, one
        subfolder per client; ttl: seconds an action waits."""
        self.redis, self.reports, self.ttl = redis, reports, ttl

    async def propose(self, client, name, args):
        """Store an action the agent asked for; returns its public description for the answer."""
        action_id = uuid.uuid4().hex
        stored = {"client": client, "tool": name, "args": args, "state": "pending", "result": None}
        await self.redis.set(PREFIX + action_id, json.dumps(stored, ensure_ascii=False), ex=self.ttl)
        return {"id": action_id, "tool": name, "title": args.get("title", ""), "expires_in": self.ttl}

    async def load(self, action_id, client):
        """The stored action of this client, or ActionError 404 (missing, expired, or another client's)."""
        raw = await self.redis.get(PREFIX + action_id)
        stored = json.loads(raw) if raw else None
        if stored is None or stored["client"] != client:
            raise ActionError(404, "no such action for this key (it may have expired)")
        return stored

    async def save(self, action_id, stored):
        """Write the action back, keeping its remaining time to live."""
        await self.redis.set(PREFIX + action_id, json.dumps(stored, ensure_ascii=False), keepttl=True)

    async def approve(self, action_id, client):
        """Run the action once and return {id, tool, state, result}. A second approve returns the same result."""
        stored = await self.load(action_id, client)
        if stored["state"] == "rejected":
            raise ActionError(409, "this action was rejected")
        if not await self.redis.set(PREFIX + action_id + ":claim", "1", nx=True, ex=self.ttl):
            if stored["state"] == "done":
                return self.public(action_id, stored)
            raise ActionError(409, "this action is being run; ask again in a moment")
        args = RUNNERS[stored["tool"]].model_validate(stored["args"])
        result = Reports(self.reports / client, conversation=action_id).save_report(args)
        stored.update(state="done", result=result)
        await self.save(action_id, stored)
        return self.public(action_id, stored)

    async def reject(self, action_id, client):
        """Drop a pending action; an action already run cannot be undone (409)."""
        stored = await self.load(action_id, client)
        if stored["state"] == "done" or not await self.redis.set(PREFIX + action_id + ":claim", "1", nx=True,
                                                                 ex=self.ttl):
            raise ActionError(409, "this action has already been approved")
        stored["state"] = "rejected"
        await self.save(action_id, stored)
        return self.public(action_id, stored)

    @staticmethod
    def public(action_id, stored):
        """What the client sees of an action: no client name, no arguments beyond the tool's result."""
        return {"id": action_id, "tool": stored["tool"], "state": stored["state"], "result": stored["result"]}


def propose_for(actions, client, pending):
    """The propose(name, args) function the guard calls for one request: stores the action and remembers it in
    `pending` (a list the endpoint reads after the agent), and returns the text the model reads."""

    async def propose(name, args):
        """Store one proposed side effect; the model is told that it waits for approval."""
        if name not in RUNNERS:
            return f"NOT DONE: {name} cannot be approved through this application. Do not call it again."
        action = await actions.propose(client, name, args)
        pending.append(action)
        return PENDING.format(name=name, id=action["id"])

    return propose
