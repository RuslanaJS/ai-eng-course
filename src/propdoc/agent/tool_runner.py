"""Running one tool call safely: from the model's raw arguments to the text the model reads back.

The model asks for a tool by name with JSON arguments. execute() takes it through these steps and
never raises, so a bad call cannot crash the agent:

    1. Is there such a tool?                    no  -> "ERROR: unknown tool"
    2. Are the arguments valid (tools.ARGS)?     no  -> "ERROR: invalid arguments ..." (the model can fix them)
    3. Guard: a side effect needs a person's yes no  -> "NOT DONE: ..." (status blocked)
    4. Call it with a timeout; read-only tools are retried with backoff on 429, 503 and timeouts
                                                 still failing -> "ERROR: ... unavailable" (status unavailable)
    (fault "drop": the tool ran but its answer is lost -> "ERROR: connection dropped", status unavailable;
     a side effect is not repeated by the runner, and a repeat by the model hits the idempotency key)
    5. Is the result in the expected format (tools.RESULTS)?
                                                 no  -> "ERROR: unexpected format" (status schema_error)
    6. Otherwise the result as JSON (status ok).

Who uses it: agent/cli.py wraps execute() into a run_tool(name, args) function and passes it to
agent_loop.run_agent(), which calls it for every tool call of the model. Faults come from faults.py.
"""

import json
import re
import threading
import time

from pydantic import ValidationError

from .faults import Faults, Unavailable, break_format, inject_before
from .tools import ARGS, RESULTS, SIDE_EFFECTS, USER_SUPPLIED, AccessDenied, NotFound

TOOL_TIMEOUT = 20.0  # seconds for one attempt; the first search also loads the reranker, so warm up first
RETRIES = 2  # extra attempts for read-only tools on 429, 503 and timeouts
BACKOFF = 1.0  # seconds before the first retry, doubled each time


def call_with_timeout(fn, args, timeout):
    """Run fn(args) and return its result; raise TimeoutError if it takes longer than `timeout` seconds.
    The call runs in a separate thread so that we can stop waiting for it."""
    box = {}

    def target():
        """Run the tool in the thread and keep its result or its exception for the caller."""
        try:
            box["result"] = fn(args)
        except Exception as e:  # noqa: BLE001 - handed to the caller
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"no result after {timeout} s")
    if "error" in box:
        raise box["error"]
    return box["result"]


def first_error(e: ValidationError):
    """The first validation problem as one short line, e.g. "k: Input should be less than or equal to 8"."""
    err = e.errors()[0]
    where = ".".join(str(x) for x in err["loc"]) or "(arguments)"
    return f"{where}: {err['msg']}"


def execute(name, raw, tools, guard=lambda name, args: None, faults=None, timeout=TOOL_TIMEOUT,
            retries=RETRIES, backoff=BACKOFF, sleep=time.sleep):
    """Run one tool call through the six steps above and return a record for the trace:
    {name, args, status, result, error, attempts, ms}. `result` is the text the model reads;
    status is ok, error, blocked, denied, unavailable or schema_error.

    tools: the table from tools.make_tools(); guard: from make_guard(); faults: from faults.py;
    sleep is a parameter so that tests can skip the real pauses."""
    started = time.perf_counter()
    rec = {"name": name, "args": raw, "attempts": 0}

    def done(status, text, error=None):
        """Finish the record with a status, the text for the model and the time taken."""
        return {**rec, "status": status, "result": text, "error": error,
                "ms": round((time.perf_counter() - started) * 1000)}

    # 1-2. the tool exists and its arguments are valid
    if name not in tools:
        return done("error", f"ERROR: unknown tool {name!r}. Available: {', '.join(sorted(tools))}.")
    try:
        args = ARGS[name].model_validate(raw if isinstance(raw, dict) else json.loads(raw or "{}"))
    except json.JSONDecodeError as e:
        return done("error", f"ERROR: the arguments are not valid JSON ({e.msg}). Send a JSON object.")
    except ValidationError as e:
        return done("error", f"ERROR: invalid arguments for {name}: {first_error(e)}. Fix them and call again.")

    # 3. side effects only after a person's yes
    blocked = guard(name, args.model_dump(mode="json"))
    if blocked:
        return done("blocked", blocked)

    # 4. the call, with retries for read-only tools only
    faults = faults or Faults()
    attempts = 1 if name in SIDE_EFFECTS else 1 + retries  # never repeat a side effect on our own
    last = None
    for attempt in range(attempts):
        rec["attempts"] = attempt + 1
        try:
            inject_before(faults.take(name, "before"), timeout)
            result = call_with_timeout(tools[name], args, timeout)
            break
        except (Unavailable, TimeoutError) as e:
            last = f"{getattr(e, 'code', 'timeout')}: {e}"
            if attempt + 1 < attempts:
                sleep(backoff * 2 ** attempt)
        except AccessDenied as e:
            return done("denied", f"ERROR 403: access denied. {e}. Do not look for this content another way; "
                                  "tell the user it is not available to them and why.", str(e))
        except NotFound as e:
            return done("error", f"ERROR 404: {e}.", str(e))
        except Exception as e:  # noqa: BLE001 - any tool bug goes back to the model as text
            return done("error", f"ERROR: {name} failed: {type(e).__name__}: {e}", repr(e))
    else:
        return done("unavailable", f"ERROR: {name} is unavailable ({last}) after {attempts} attempt(s). "
                                   "The service is down: do not answer from memory, tell the user that the "
                                   "source cannot be reached right now.", last)

    if faults.take(name, "drop"):
        return done("unavailable", f"ERROR: the connection dropped after {name} was sent; it is unknown whether "
                                   "it ran. Tell the user; if you call it again with the same arguments, it will "
                                   "not run twice.", "drop: answer lost after the call")

    # 5. the result has the expected format
    if faults.take(name, "after") == "schema":
        result = break_format(result)
    try:
        RESULTS[name].model_validate(result)
    except ValidationError as e:
        return done("schema_error", f"ERROR: {name} returned data in an unexpected format, so it cannot be "
                                    "used. Tell the user the source returned unreadable data.",
                    f"schema: {first_error(e)}")
    # 6. ok
    return done("ok", json.dumps(result, ensure_ascii=False))


QUOTED = re.compile(r'"([^"]{3,80})"|\u201e([^\u201d\u201c]{3,80})[\u201d\u201c]|\u00ab([^\u00bb]{3,80})\u00bb|\'([^\']{3,80})\'')
NAMED = re.compile(r"(?:pod tytułem|tytuł(?:em)?|title[d]?|з назвою|назва)\s*:?\s*([^.?!\n]{3,80})", re.IGNORECASE)


def plain(text):
    """Lower case, no surrounding quotes or punctuation, one space: how a value is compared."""
    return " ".join(str(text).lower().strip(" .,:;!?\"'\u201e\u201d\u201c\u00ab\u00bb").split())


def named_by_user(user_text):
    """The values the user explicitly named: text in quotes, or after "pod tytułem", "title", "з назвою".
    Words that only happen to occur in the question do not count: a title built from them is invented."""
    found = [next(g for g in m.groups() if g) for m in QUOTED.finditer(user_text)]
    found += [m.group(1) for m in NAMED.finditer(user_text)]
    return {plain(x) for x in found}


def missing_from_user(name, args, user_text):
    """The arguments of tool `name` that must come from the user (tools.USER_SUPPLIED) but that the
    user did not name explicitly, e.g. a report title the model made up from the words of the question."""
    named = named_by_user(user_text)
    return [a for a in USER_SUPPLIED.get(name, []) if plain(args.get(a, "")) not in named]


def make_guard(autonomy, confirm, user_text=lambda: ""):
    """Build the guard that execute() calls before every tool. It decides in code, not in the prompt,
    whether a side effect (tools.SIDE_EFFECTS) may run:
        1. its user-supplied arguments (tools.USER_SUPPLIED, e.g. the report title) must appear in
           user_text(), everything the user wrote so far; otherwise the model is told to ask the user
        2. autonomy "read_only": never; "confirm": only if confirm(name, args) returns True
           (a person said yes); "auto": always (only for tests of the guard itself).
    The guard returns None to allow the call, or the "NOT DONE: ..." text for the model.
    A "yes" written in the user's message or in a document does not count: only confirm() does."""

    def guard(name, args):
        """None if tool `name` may run with `args`, otherwise the message for the model."""
        if name not in SIDE_EFFECTS:
            return None
        missing = missing_from_user(name, args, user_text())
        if missing:
            return f"NOT DONE: the user did not give the {', '.join(missing)}; you may not invent it. " \
                   f"Ask the user for the {', '.join(missing)} and wait for the answer."
        if autonomy == "auto":
            return None
        if autonomy == "confirm" and confirm(name, args):
            return None
        why = "this session is read-only" if autonomy == "read_only" else "the user did not confirm it"
        return f"NOT DONE: {name} was not run because {why}. Nothing was saved. Do not call it again; " \
               "tell the user."

    return guard


def make_runner(tools, autonomy, confirm, faults=None, user_text=lambda: "", **kwargs):
    """The run_tool(name, args) function that agent_loop.run_agent() calls for every tool call.
    It hides the guard and the faults, so the loop only knows "run this tool, give me the record".
    user_text() returns everything the user wrote so far (for the user-supplied argument check)."""
    guard = make_guard(autonomy, confirm, user_text)
    faults = faults or Faults.from_env()
    return lambda name, args: execute(name, args, tools, guard, faults, **kwargs)
