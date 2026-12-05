"""HW4: the Redis parts against a real Redis, because fakeredis may not behave exactly like it. Runs only when
REDIS_URL is set (CI starts Redis as a service container; locally: docker run -p 6379:6379 redis:8.12.1 and
REDIS_URL=redis://localhost:6379/15 uv run pytest tests/test_redis_live.py). Uses its own keys and deletes them."""

import asyncio
import os
import uuid

import pytest
import redis.asyncio as aioredis

from propdoc.api.cache import AnswerCache
from propdoc.api.jobs import create_job, read_job
from propdoc.api.limits import LimitExceeded, Limits

URL = os.getenv("REDIS_URL")
pytestmark = pytest.mark.skipif(not URL, reason="REDIS_URL is not set: no real Redis to test against")


def with_redis(check):
    """Run check(redis, client name) against the real Redis, then delete every key the check made."""
    async def scenario():
        redis = aioredis.from_url(URL, decode_responses=True)
        client = f"test-{uuid.uuid4().hex[:8]}"
        try:
            await check(redis, client)
        finally:
            for pattern in (f"*{client}*", "cache:agent:test-*", "job:test-*"):
                keys = [k async for k in redis.scan_iter(pattern)]
                if keys:
                    await redis.delete(*keys)
            await redis.aclose()
    asyncio.run(scenario())


def test_the_request_counter_gets_its_expiry_in_the_same_transaction():
    async def check(redis, client):
        limits = Limits(redis, per_minute=2, clock=lambda: 1_000_000.0)
        await limits.count_request(client)
        await limits.count_request(client)
        with pytest.raises(LimitExceeded):
            await limits.count_request(client)
        ttl = await redis.ttl(f"rl:{client}:{1_000_000 // 60}")
        assert 0 < ttl <= 60
    with_redis(check)


def test_a_reservation_is_settled_to_the_real_cost_with_incrbyfloat():
    async def check(redis, client):
        limits = Limits(redis, daily_usd=1.0)
        reservation = await limits.reserve(client, 0.15)
        assert await limits.spent_today(client) == pytest.approx(0.15)
        await limits.settle(reservation, 0.0421)
        assert await limits.spent_today(client) == pytest.approx(0.0421)
        assert 0 < await redis.ttl(reservation.key) <= 2 * 24 * 3600
    with_redis(check)


def test_the_cache_keeps_an_answer_for_its_ttl():
    async def check(redis, client):
        cache = AnswerCache(redis, ttl=120)
        await cache.put("cache:agent:test-1", {"answer": "Tak [D001#1]."})
        assert await cache.get("cache:agent:test-1") == {"answer": "Tak [D001#1]."}
        assert 0 < await redis.ttl("cache:agent:test-1") <= 120
    with_redis(check)


def test_a_job_is_stored_and_read_back():
    async def check(redis, client):
        await create_job(redis, "test-job", client, ["Czy mogę kupić mieszkanie?"])
        job = await read_job(redis, "test-job", client)
        assert job.status == "queued" and job.total == 1
        assert await read_job(redis, "test-job", "someone-else") is None
        await redis.delete("job:test-job")
    with_redis(check)
