"""Check the numbers of an answer before the user sees it, without a model.

Two checks, both on numbers with a unit (a percentage or an amount in zł / PLN / зл):

    ungrounded_numbers()  a number that is in no tool result, no calculate result and nothing the user wrote:
                          the model computed it in its head (the prompt says to use calculate) or took it
                          from training. A rounded value counts if a known number rounds to it ("ok. 105%"
                          for a calculate result of 104.8).
    numbers_from_queries()  a number that the model itself wrote into a search_docs query and that the user did
                          not give: the model searched for the answer it expected and then repeated it (eval
                          task a15: "stawka 2%" in the query, then in the answer). A value-only match cannot
                          catch this one, because some other "2.3%" in a result rounds to "2%".

check_numbers() runs both and returns one instruction for the model, or None.

Who calls it: agent_loop.run_agent(), next to critic(), before an answer is returned; the answer is sent
back once (the same retry as the citation check).
"""

import json
import re

VALUE = r"\d{1,3}(?:[  ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
CLAIM = re.compile(rf"(?<![\w.,])({VALUE})\s?(%|zł|pln|зл)(?!\w)", re.IGNORECASE)
PERCENT = re.compile(rf"(?<![\w.,])({VALUE})\s?%")
ANY = re.compile(VALUE)
SEARCH = "search_docs"


def value(text):
    """A written number as a float: '16 412' and '16,412' -> 16412, '54,5' -> 54.5, '0,3' -> 0.3. A comma
    before exactly three digits is a thousands separator (as norm() in agent_eval reads it)."""
    s = text.replace(" ", "").replace(" ", "")
    s = re.sub(r",(?=\d{3}$)", "", s)
    return float(s.replace(",", "."))


def rounding(text):
    """Half the rounding step of a written number, how far a known number may be from it:
    '105' -> 0.5, '0,3' -> 0.05, '16 400' -> 50, '8 000' -> 500. At most 500, so a round thousand
    is not matched by everything nearby."""
    s = text.replace(" ", "").replace(" ", "")
    s = re.sub(r",(?=\d{3}$)", "", s).replace(",", ".")
    if "." in s:
        return 10 ** -len(s.split(".")[1]) / 2
    zeros = len(s) - len(s.rstrip("0")) if s.strip("0") else 0
    return 10 ** min(zeros, 3) / 2


def numbers(texts, pattern=ANY):
    """The absolute values of all numbers in the texts that `pattern` finds (its first group, or the match)."""
    out = set()
    for text in texts:
        for m in pattern.finditer(text or ""):
            try:
                out.add(abs(value(m.group(1) if m.groups() else m.group(0))))
            except ValueError:
                continue
    return out


def calculated(tool_calls):
    """The results of the calculate calls that worked."""
    out = set()
    for c in tool_calls:
        if c["name"] == "calculate" and c["status"] == "ok":
            try:
                out.add(abs(float(json.loads(c["result"])["result"])))
            except (TypeError, ValueError, KeyError):
                continue
    return out


def ungrounded_numbers(answer, user_texts, tool_calls):
    """The percentages and amounts of the answer that no tool result, calculate result or user text has.
    A percentage needs a percentage (or a calculate result); an amount may match any number."""
    ok = [c for c in tool_calls if c["status"] == "ok" and c["name"] != "calculate"]
    results = [c["result"] for c in ok] + list(user_texts)
    percents = numbers(results, PERCENT) | calculated(tool_calls)
    amounts = numbers(results) | calculated(tool_calls)
    out = []
    for m in CLAIM.finditer(answer or ""):
        known = percents if m.group(2) == "%" else amounts
        v, near = abs(value(m.group(1))), rounding(m.group(1))
        if not any(abs(k - v) <= near + 1e-9 for k in known):
            out.append(m.group(0))
    return out


def numbers_from_queries(answer, user_texts, tool_calls):
    """The percentages and amounts of the answer whose exact value is in a search query the model wrote and
    in nothing the user wrote."""
    queried = numbers([str(c["args"].get("query", "")) for c in tool_calls
                       if c["name"] == SEARCH and isinstance(c.get("args"), dict)])
    given = numbers(user_texts)
    return [m.group(0) for m in CLAIM.finditer(answer or "")
            if abs(value(m.group(1))) in queried - given]


def check_numbers(answer, user_texts, tool_calls):
    """None if the numbers of the answer are fine, otherwise one instruction for one more try."""
    echoed = numbers_from_queries(answer, user_texts, tool_calls)
    if echoed:
        return (f"Your answer gives {', '.join(dict.fromkeys(echoed))}, which comes from your own search query, "
                "not from a tool result or the user. Remove it, and do not quote your search queries with "
                "numbers in them.")
    loose = ungrounded_numbers(answer, user_texts, tool_calls)
    if loose:
        return (f"Your answer gives {', '.join(dict.fromkeys(loose))}, which no tool result contains. Compute "
                "every sum, difference or percentage with calculate, and give no number that the tools did "
                "not return.")
    return None
