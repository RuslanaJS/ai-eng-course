"""Rate limit and daily budget per API key, both in Redis, so that one client cannot take the service down
or spend the month's money in a night.

1. Requests per minute (a fixed window). The counter rl:<client>:<minute> is increased with INCR and given a
   60 s life with EXPIRE in the same MULTI/EXEC transaction: if the process died between two separate
   commands, the counter would live forever and the client would be locked out. INCR does not reset the
   expiry, so the window does not grow with every request. Over the limit: 429 with Retry-After = the
   seconds left in this minute.

2. US dollars per day. A request count treats a 40-character and a 4000-character question alike, but the
   bill is in tokens, so every key also has a daily budget in USD (budget:<client>:<UTC date>). Before the
   agent runs, the most this request may cost is reserved with INCRBYFLOAT (the agent's own max_usd, or
   less if less is left today), so two requests at once cannot both spend the last cents. The agent is told
   that amount as its budget, so it stops within it. After the run the reservation is replaced by the real
   cost (settle()); a request that failed or that the client left is charged for the model calls it finished. Over the budget: 429 with Retry-After
   = the seconds until midnight UTC.

Cache hits count towards the request limit but cost nothing: their reservation is given back.

If Redis does not answer, requests are refused with 503: without the counters nothing protects the budget.

Who uses it: api/app.py, through deps.admit(), before every agent request.
"""

import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from redis.exceptions import RedisError

PER_MINUTE = 10  # requests a minute per key (PROPDOC_RATE_PER_MINUTE overrides it)
DAILY_USD = 1.0  # USD a day per key (PROPDOC_DAILY_USD overrides it)
MIN_REQUEST_USD = 0.02  # below this a request cannot even search and answer: refuse instead of a cut answer


class LimitExceeded(Exception):
    """A client is over its request limit or its budget; retry_after is the wait in seconds."""

    def __init__(self, message, retry_after):
        """message: why (said to the client); retry_after: seconds until the limit resets."""
        super().__init__(message)
        self.retry_after = retry_after


class LimitsUnavailable(Exception):
    """Redis did not answer, so the limits cannot be checked."""


@dataclass
class Reservation:
    """The money set aside for one request: settle() replaces it with the real cost."""

    key: str
    amount: float


def seconds_to_midnight(now):
    """Seconds from `now` (UTC) to the next midnight UTC, when the daily budget starts again."""
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((midnight - now).total_seconds()))


class Limits:
    """The request limit and the daily budget of every client, kept in one Redis."""

    @classmethod
    def from_env(cls, redis):
        """Limits with the values of PROPDOC_RATE_PER_MINUTE and PROPDOC_DAILY_USD (read after .env is loaded)."""
        return cls(redis, int(os.getenv("PROPDOC_RATE_PER_MINUTE", str(PER_MINUTE))),
                   float(os.getenv("PROPDOC_DAILY_USD", str(DAILY_USD))))

    def __init__(self, redis, per_minute=PER_MINUTE, daily_usd=DAILY_USD, clock=time.time):
        """redis: a redis.asyncio client; clock: returns the time in seconds (tests pass a fixed one)."""
        self.redis, self.per_minute, self.daily_usd, self.clock = redis, per_minute, daily_usd, clock

    async def count_request(self, client):
        """Count one request of `client` in this minute; raise LimitExceeded over the limit."""
        now = self.clock()
        key = f"rl:{client}:{int(now // 60)}"
        try:
            async with self.redis.pipeline(transaction=True) as pipe:  # MULTI ... EXEC
                count, _ = await pipe.incr(key).expire(key, 60).execute()
        except RedisError as e:
            raise LimitsUnavailable(str(e)) from e
        if count > self.per_minute:
            raise LimitExceeded(f"more than {self.per_minute} requests a minute", 60 - int(now) % 60)

    async def reserve(self, client, wanted):
        """Set aside up to `wanted` USD of today's budget for one request and return the Reservation.
        Raises LimitExceeded when less than MIN_REQUEST_USD is left today."""
        now = datetime.fromtimestamp(self.clock(), UTC)
        key = f"budget:{client}:{now.date().isoformat()}"
        try:
            spent = float(await self.redis.get(key) or 0)
            amount = round(min(wanted, self.daily_usd - spent), 6)
            if amount < MIN_REQUEST_USD:
                raise LimitExceeded(f"the daily budget of {self.daily_usd} USD is used up", seconds_to_midnight(now))
            async with self.redis.pipeline(transaction=True) as pipe:
                total, _ = await pipe.incrbyfloat(key, amount).expire(key, 2 * 24 * 3600).execute()
            if float(total) > self.daily_usd + 1e-9:  # another request reserved in between: give it back
                await self.redis.incrbyfloat(key, -amount)
                raise LimitExceeded(f"the daily budget of {self.daily_usd} USD is used up", seconds_to_midnight(now))
        except RedisError as e:
            raise LimitsUnavailable(str(e)) from e
        return Reservation(key, amount)

    async def settle(self, reservation, cost):
        """Replace the reservation with the real cost of the request (0 for a cache hit; of a request that failed
        or was left, the model calls that had finished)."""
        try:
            await self.redis.incrbyfloat(reservation.key, round(cost - reservation.amount, 6))
        except RedisError:
            pass  # the reservation stays counted: the budget errs on the safe side

    async def spent_today(self, client):
        """USD spent (and reserved) by `client` today."""
        day = datetime.fromtimestamp(self.clock(), UTC).date().isoformat()
        return float(await self.redis.get(f"budget:{client}:{day}") or 0)
