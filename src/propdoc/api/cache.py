"""The answer cache in Redis: the same question to the same agent is answered once, then served from Redis
without calling the model, until the entry expires.

The key holds everything the answer depends on, hashed together (AgentService.fingerprint() gives the rest):
    the question, normalised    Unicode NFC, lower case, whitespace collapsed: "Czy  mogę?" = "czy mogę?"
    the model                   claude-sonnet-4-6
    the prompt versions         agent_system_v8, agent_tools_v5
    the corpus version          a hash of the chunk files the search reads
    the access groups           what the MCP server lets this deployment read
Change any of them (a new prompt version, a re-built corpus) and the old entries simply stop matching.

What is never cached (should_cache()): an error, an answer cut by a limit (partial), an answer after any
tool call that did not succeed (a search that was down must not be repeated for a day), an answer of the backup
model (the key names the main one) or after a search without vectors (agent/fallback.py, retrieval/search.py), a
run with FAULTS switched on. Personal data never gets here: the question and the answer hold placeholders (agent/guards.py).

A cache that does not work must not break the API: every Redis error here is logged and the request goes on
to the model as if the cache were empty.

Who uses it: api/app.py (lookup before the agent, store after it); the key parts come from
api/agent_service.py.
"""

import hashlib
import json
import logging
import os
import unicodedata

from redis.exceptions import RedisError

log = logging.getLogger("propdoc.api.cache")
TTL = 24 * 3600  # seconds (PROPDOC_CACHE_TTL overrides it); the key changes with the corpus, so a day is safe
PREFIX = "cache:agent:"


def normalise(question):
    """The question as the cache compares it: NFC, lower case, single spaces, no spaces at the ends."""
    return " ".join(unicodedata.normalize("NFC", question).casefold().split())


def cache_key(question, fingerprint):
    """The Redis key of a question for an agent with this fingerprint (a dict of what the answer depends on)."""
    parts = json.dumps({"q": normalise(question), **fingerprint}, sort_keys=True, ensure_ascii=False)
    return PREFIX + hashlib.sha256(parts.encode()).hexdigest()


def should_cache(trace):
    """True if this agent run may be served again to anyone who asks the same question."""
    if os.getenv("FAULTS"):
        return False
    return (trace["stop"] == "answer" and not trace["partial"] and bool(trace["answer"])
            and not trace["fallback"] and all(c["status"] == "ok" and not c.get("degraded") for c in trace["tool_calls"]))


class AnswerCache:
    """get() and put() of API answers (schemas.AgentOut as a dict) in Redis, with a TTL."""

    def __init__(self, redis, ttl=TTL):
        """redis: a redis.asyncio client (fakeredis in tests); ttl: seconds an answer lives."""
        self.redis, self.ttl = redis, ttl

    async def get(self, key):
        """The stored answer, or None when there is none or Redis fails."""
        try:
            raw = await self.redis.get(key)
        except RedisError as e:
            log.warning("cache read failed, going to the model: %s", e)
            return None
        return json.loads(raw) if raw else None

    async def put(self, key, answer):
        """Store an answer (a dict) for TTL seconds; a failure is only logged."""
        try:
            await self.redis.set(key, json.dumps(answer, ensure_ascii=False), ex=self.ttl)
        except RedisError as e:
            log.warning("cache write failed: %s", e)
