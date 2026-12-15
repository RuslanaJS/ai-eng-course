"""The four signals of the service (latency, traffic, errors, saturation) and its cost, from Redis.

Every finished request is one small record in the sorted set metrics:requests, scored by its time, kept for a
day. GET /metrics computes everything from the records of the last N minutes, so the percentiles are exact and
the API and the worker (two processes) count into the same place. The spend alert (alerts.py) sums the same
records, so its number is the one /metrics shows. At most 10 requests a minute per key (api/limits.py) keep the
set small; a service with thousands of requests a minute would use Prometheus histograms instead.

A request refused with 429 is only a counter per minute (metrics:refused:<minute>): a client that hammers the
API must not be able to fill Redis with records.

A record holds no question, answer or personal data: the client's key name, the outcome and numbers. Outcomes:
    ok, partial (a limit cut the answer), blocked (input rail), cached, model_error, error, cancelled,
    no_budget (a question of a job after the daily budget ran out)

If Redis does not answer, the record is lost and the request goes on.

Who uses it: observability/observer.py writes the records; api/app.py (GET /metrics) reads report();
alerts.py reads spend().
"""

import json
import logging
import re
import time

from arq.constants import default_queue_name
from redis.exceptions import RedisError

log = logging.getLogger("propdoc.observability")
REQUESTS, REFUSED = "metrics:requests", "metrics:refused:"
KEEP = 24 * 3600  # seconds a record lives
# the sentences the agent uses when the sources have no answer (agent_system_v8, "If the documents do not contain")
NO_DATA = re.compile(
    r"(?:dokument|źród|korpus)\w*[^.\n]{0,80}\bnie (?:ma|zawiera\w*|znalaz\w*|znajduj\w*|obejmuj\w*)"
    r"|\bnie (?:ma|znalaz\w*|zawiera\w*)[^.\n]{0,80}(?:informacji|danych|dokument)"
    r"|\bnie (?:są|jest) (?:jeszcze )?dostępn"
    r"|(?:документ|джерел)\w*[^.\n]{0,80}(?:немає|не міст\w*|не знай\w*)"
    r"|(?:немає|не знайш\w*)[^.\n]{0,80}(?:інформаці|дани|документ)"
    r"|(?:documents|sources)[^.\n]{0,60}(?:do not|don't) (?:contain|include)"
    r"|no (?:information|data)[^.\n]{0,60}(?:documents|sources)", re.IGNORECASE)
NO_DATA_CHARS = 300  # only the beginning counts: later on it is usually a remark about one detail


def percentile(values, p):
    """Linear interpolation between the closest ranks, p in 0..100 (None for no values)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 3)


def says_no_data(trace):
    """True if the answer says the sources do not contain it although every tool worked. An approximation by
    phrases: a sudden rise of its share usually means a broken search, not an honest agent."""
    return (all(c["status"] == "ok" for c in trace["tool_calls"])
            and bool(NO_DATA.search((trace["answer"] or "")[:NO_DATA_CHARS])))


class Metrics:
    """Writes one record per request and computes the report from them."""

    def __init__(self, redis, clock=time.time):
        """redis: a redis.asyncio client; clock: returns the time in seconds (tests pass a fixed one)."""
        self.redis, self.clock = redis, clock

    async def record(self, record):
        """Store one finished request: a dict with id, client, outcome, usd, tokens, seconds and the rest."""
        now = self.clock()
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.zadd(REQUESTS, {json.dumps({**record, "at": round(now, 3)}): now})
                pipe.zremrangebyscore(REQUESTS, "-inf", now - KEEP)
                await pipe.expire(REQUESTS, KEEP).execute()
        except RedisError as e:
            log.warning("metrics: a request was not recorded (%s)", type(e).__name__)

    async def refused(self, client):
        """Count one request of `client` refused with 429 (the per-minute limit or the daily budget)."""
        key = f"{REFUSED}{int(self.clock() // 60)}"
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                await pipe.hincrby(key, client, 1).expire(key, KEEP).execute()
        except RedisError as e:
            log.warning("metrics: a refusal was not counted (%s)", type(e).__name__)

    async def window(self, seconds):
        """The records of the last `seconds`."""
        now = self.clock()
        return [json.loads(r) for r in await self.redis.zrangebyscore(REQUESTS, f"({now - seconds}", "+inf")]

    async def spend(self, seconds):
        """USD spent in the last `seconds`: (total, [(client, usd), ...] with the biggest first)."""
        by_client = {}
        for r in await self.window(seconds):
            by_client[r["client"]] = by_client.get(r["client"], 0.0) + r["usd"]
        return sum(by_client.values()), sorted(by_client.items(), key=lambda x: -x[1])

    async def refusals(self, minutes):
        """{client: requests refused with 429} in the last `minutes`."""
        total, last = {}, int(self.clock() // 60)
        async with self.redis.pipeline(transaction=False) as pipe:
            for minute in range(last - minutes + 1, last + 1):
                pipe.hgetall(f"{REFUSED}{minute}")
            for counts in await pipe.execute():
                for client, n in counts.items():
                    total[client] = total.get(client, 0) + int(n)
        return total

    async def report(self, minutes, limits):
        """The four signals and the cost of the last `minutes`. limits: api.limits.Limits, for the saturation:
        how much of its daily budget every active client has used."""
        rows, refused = await self.window(minutes * 60), await self.refusals(minutes)
        model = [r for r in rows if r["outcome"] in ("ok", "partial")]
        cached = [r["seconds"] for r in rows if r["outcome"] == "cached"]
        ttft = [r["ttft"] for r in model if r.get("ttft") is not None]
        seconds = [r["seconds"] for r in model]
        clients = {}
        for r in rows:
            c = clients.setdefault(r["client"], {"requests": 0, "tokens": 0, "usd": 0.0})
            c["requests"] += 1
            c["tokens"] += r["tokens"]
            c["usd"] = round(c["usd"] + r["usd"], 6)
        for name in {*clients, *refused}:
            spent = await limits.spent_today(name)
            clients.setdefault(name, {"requests": 0, "tokens": 0, "usd": 0.0}).update(
                refused_429=refused.get(name, 0), budget_used_today=round(spent / limits.daily_usd, 3))
        tokens, usd = sum(r["tokens"] for r in rows), sum(r["usd"] for r in rows)

        def count(outcome):
            """How many requests ended with this outcome."""
            return sum(r["outcome"] == outcome for r in rows)

        return {
            "window_minutes": minutes,
            "latency": {"model": {"requests": len(model), "p50_s": percentile(seconds, 50), "p95_s": percentile(seconds, 95),
                                  "ttft_p50_s": percentile(ttft, 50), "ttft_p95_s": percentile(ttft, 95)},
                        "cache": {"requests": len(cached), "p50_s": percentile(cached, 50), "p95_s": percentile(cached, 95)}},
            "traffic": {"requests": len(rows), "requests_per_minute": round(len(rows) / minutes, 2),
                        "tokens": tokens, "tokens_per_minute": round(tokens / minutes)},
            "errors": {"model_api": count("model_error"), "provider_429": sum(r.get("status") == 429 for r in rows),
                       "internal": count("error"), "refused_429": sum(refused.values()) + count("no_budget"), "cancelled": count("cancelled"),
                       "guard_blocked": count("blocked"), "partial": count("partial"),
                       "backup_model": sum(bool(r.get("fallback")) for r in rows),
                       "search_without_vectors": sum(r.get("degraded", 0) for r in rows),
                       "critic_rejected": sum(bool(r.get("critic")) for r in rows),
                       "tool_failures": sum(r.get("tool_failures", 0) for r in rows),
                       "no_data_share": round(sum(bool(r.get("no_data")) for r in model) / len(model), 3) if model else None},
            "saturation": {"queued_jobs": await self.redis.zcard(default_queue_name),
                           "max_budget_used_today": max((c["budget_used_today"] for c in clients.values()), default=0.0),
                           "limit_requests_per_minute": limits.per_minute, "limit_usd_per_day": limits.daily_usd},
            "cost": {"usd": round(usd, 6), "usd_per_model_request": round(usd / len(model), 6) if model else None},
            "clients": clients}
