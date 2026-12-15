"""One alert, on a symptom that needs a person: the service spends more than usual.

    condition   the model calls of the last hour cost more than PROPDOC_ALERT_USD (default 0.50 USD)
    who         the owner of the service, in Telegram (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)
    action      open GET /metrics, find the key that spends, lower its budget or remove it from PROPDOC_API_KEYS

Why this threshold: a request costs about 0.03 USD, so 0.50 USD is some 15 questions an hour, and a key may
spend 1 USD a day (api/limits.py). The budget stops one key; the alert comes before that, and also sees many
keys spending at once, which no budget of one key does.

After every request check() sums the spend of the window (metrics.spend). Over the threshold it claims the alert
in Redis (SET NX with an expiry), so the API and the worker together send one message per window, not one per
request; if the sending fails, the claim is released after RETRY_AFTER and the next request tries again. Every
alert is also a line in alerts.jsonl (PROPDOC_ALERT_LOG), with "sent" true or false, so it is not lost when
Telegram is down or not configured.

The sender is any object with an async send(text); another channel is another class, tests use a fake. The bot
token is part of the Telegram URL, so an error is reported by its type and Telegram's description only, never as
the text of the httpx exception.

Set up: create a bot with @BotFather, put its token into .env, press Start in the chat with the bot (a bot cannot
write first), then
    make alert-chat-id     # the chats that wrote to the bot: put the id into .env as TELEGRAM_CHAT_ID
    make alert-test        # send a test message

Who uses it: observability/observer.py calls check() after every request.
"""

import argparse
import asyncio
import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from redis.exceptions import RedisError

from ..ingest.fetch import ROOT

log = logging.getLogger("propdoc.observability")
API = "https://api.telegram.org"
THRESHOLD_USD = 0.50  # PROPDOC_ALERT_USD overrides it
WINDOW_MINUTES = 60  # PROPDOC_ALERT_WINDOW_MINUTES overrides it
LOG_PATH = ROOT / "logs" / "alerts.jsonl"  # PROPDOC_ALERT_LOG overrides it
CLAIM = "alert:spend"
RETRY_AFTER = 300  # seconds before a failed alert may be sent again
MAX_WAIT = 60  # the longest pause Telegram may ask for (retry_after) that we wait for


class SendError(Exception):
    """The message was not delivered; the text is safe to log (no token, no URL)."""


class Telegram:
    """Sends messages of a bot to one chat (Telegram Bot API, sendMessage)."""

    def __init__(self, token, chat_id, transport=None, sleep=asyncio.sleep):
        """token, chat_id: of the bot and of the person; transport: an httpx transport (tests); sleep: async."""
        self.token, self.chat_id, self.transport, self.sleep = token, chat_id, transport, sleep

    @classmethod
    def from_env(cls):
        """The sender from TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID, or None if one of them is missing."""
        token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
        return cls(token, chat_id) if token and chat_id else None

    async def call(self, method, **params):
        """One Bot API method. On 429 waits the retry_after Telegram asks for, at most twice. Returns "result"
        or raises SendError."""
        async with httpx.AsyncClient(transport=self.transport, timeout=10.0) as http:
            for attempt in range(3):
                try:
                    r = await http.post(f"{API}/bot{self.token}/{method}", json=params)
                    body = r.json()
                except (httpx.HTTPError, ValueError) as e:
                    raise SendError(type(e).__name__) from None  # the exception's text has the URL with the token
                if body.get("ok"):
                    return body["result"]
                wait = body.get("parameters", {}).get("retry_after")
                if wait is None or wait > MAX_WAIT or attempt == 2:
                    raise SendError(f"{r.status_code} {body.get('description', '')}".strip())
                await self.sleep(wait)

    async def send(self, text):
        """Send a plain text message to the chat."""
        await self.call("sendMessage", chat_id=self.chat_id, text=text[:4096])


def message(usd, threshold, minutes, clients):
    """The text of the alert: what happened, which keys, what to do."""
    top = "\n".join(f"  {name}: ${spent:.2f}" for name, spent in clients[:3])
    return (f"PropDoc: ${usd:.2f} spent in the last {minutes} min (threshold ${threshold:.2f}).\n"
            f"Keys that spent most:\n{top}\n"
            f"What to do: open GET /metrics?minutes={minutes}. If the traffic of a key is not expected, remove it "
            "from PROPDOC_API_KEYS or lower PROPDOC_DAILY_USD, then restart the API.")


class SpendAlert:
    """Checks the spend of the last window against a threshold and sends at most one alert per window."""

    def __init__(self, metrics, sender, threshold=THRESHOLD_USD, minutes=WINDOW_MINUTES, path=LOG_PATH):
        """metrics: metrics.Metrics; sender: an object with async send(text), or None (only the file);
        threshold: USD; minutes: the window; path: the file that gets a line per alert."""
        self.metrics, self.sender, self.threshold, self.minutes = metrics, sender, threshold, minutes
        self.path = Path(path)

    @classmethod
    def from_env(cls, metrics):
        """The alert with the thresholds and the sender of the environment."""
        return cls(metrics, Telegram.from_env(), float(os.getenv("PROPDOC_ALERT_USD", str(THRESHOLD_USD))),
                   int(os.getenv("PROPDOC_ALERT_WINDOW_MINUTES", str(WINDOW_MINUTES))),
                   os.getenv("PROPDOC_ALERT_LOG") or LOG_PATH)

    async def check(self):
        """Compare the spend with the threshold; over it, alert once. Returns the alert's record or None."""
        redis = self.metrics.redis
        try:
            usd, clients = await self.metrics.spend(self.minutes * 60)
            if usd <= self.threshold or not await redis.set(CLAIM, "1", nx=True, ex=self.minutes * 60):
                return None
        except RedisError as e:
            log.warning("spend alert: not checked (%s)", type(e).__name__)
            return None
        record = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "alert": "spend", "usd": round(usd, 4),
                  "threshold_usd": self.threshold, "window_minutes": self.minutes,
                  "clients": {name: round(spent, 4) for name, spent in clients}, "sent": False, "error": None}
        try:
            if self.sender is None:
                record["error"] = "Telegram is not configured"
            else:
                await self.sender.send(message(usd, self.threshold, self.minutes, clients))
                record["sent"] = True
        except Exception as e:  # noqa: BLE001 - a failed alert must not stop the service
            record["error"] = str(e) if isinstance(e, SendError) else type(e).__name__
            try:
                await redis.expire(CLAIM, RETRY_AFTER)
            except RedisError:
                pass
        finally:  # also when the service is stopping in the middle of the sending
            self.write(record)
        return record

    def write(self, record):
        """Append the alert to the file and to the log."""
        log.warning("spend alert: $%.2f in %d min, sent: %s", record["usd"], self.minutes, record["sent"])
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as e:
            log.error("spend alert: %s not written (%s)", self.path.name, type(e).__name__)


async def chats(telegram):
    """{chat id: first name or title} of the chats that wrote to the bot in the last 24 hours (getUpdates)."""
    found = {}
    for update in await telegram.call("getUpdates", allowed_updates=["message"]):
        chat = update.get("message", {}).get("chat")
        if chat:
            found[chat["id"]] = chat.get("first_name") or chat.get("title") or ""
    return found


def main(argv=None):
    """--chat-id: print the chats that wrote to the bot; --test: send a test message to TELEGRAM_CHAT_ID."""
    from dotenv import load_dotenv
    load_dotenv()
    parser = argparse.ArgumentParser(description="Set up the Telegram alert of PropDoc")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--chat-id", action="store_true", help="show the id of every chat that wrote to the bot")
    group.add_argument("--test", action="store_true", help="send a test message")
    args = parser.parse_args(argv)
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        print("TELEGRAM_BOT_TOKEN is not set (.env)")
        return 1
    try:
        if args.chat_id:
            found = asyncio.run(chats(Telegram(token, None)))
            for chat_id, name in found.items():
                print(f"TELEGRAM_CHAT_ID={chat_id}   # {name}")
            if not found:
                print("no messages: open the chat with the bot, press Start, and run this again")
            return 0 if found else 1
        telegram = Telegram.from_env()
        if telegram is None:
            print("TELEGRAM_CHAT_ID is not set: run with --chat-id first")
            return 1
        asyncio.run(telegram.send(f"PropDoc: test message, {time.strftime('%Y-%m-%d %H:%M')}. Alerts will come here."))
        print("sent")
        return 0
    except SendError as e:
        print(f"Telegram refused: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
