"""A conversation with one user: memory in the system prompt, history within a budget, feedback, sessions.

One question in a conversation goes like this:

    profile, rules, episodes  <- memory.MemoryStore (SQLite), for this user
    system prompt + memory_block()                  what the model is told before the conversation
    history: earlier question/answer pairs that fit HISTORY_BUDGET, newest first, whole pairs only
    await agent_loop.run_agent(question, history=...)   the usual loop; the tool remember writes facts
    the pair (question, answer) is added to the history; the next question sees it

Short-term memory is the history: kept only in this object, cut to the budget (the oldest pairs go first,
and the model is told how many were left out); tool results are not kept, only questions and answers.
Long-term memory is the SQLite store: it survives new sessions and restarts.

end_session() writes one line about the session (its questions and the documents cited) and starts a
new history. feedback() turns a thumbs-down with a comment into a rule for the next answers.

Who uses it: agent/chat.py (make chat) and evaluation/agent_eval.py (tasks with several sessions).
"""

import uuid

from ..observability.observer import Observer
from .agent_loop import REF, run_agent
from .guards import Guard
from .memory import memory_block

HISTORY_BUDGET = 3000  # tokens of earlier questions and answers sent with each new question
CHARS_PER_TOKEN = 3


def tokens(text):
    """A rough token count without a tokenizer."""
    return len(text or "") // CHARS_PER_TOKEN + 1


def fit_history(pairs, budget=HISTORY_BUDGET):
    """The newest (question, answer) pairs that fit the budget, as messages, and how many pairs were left out.
    Pairs are never split, so every kept answer has its question."""
    kept, used = [], 0
    for question, answer in reversed(pairs):
        cost = tokens(question) + tokens(answer)
        if kept and used + cost > budget:
            break
        kept.append((question, answer))
        used += cost
    messages = [m for q, a in reversed(kept) for m in ({"role": "user", "content": q},
                                                         {"role": "assistant", "content": a or "(no answer)"})]
    return messages, len(pairs) - len(kept)


class Session:
    """One user's conversation. `runner_for(user_text)` builds the run_tool function for each question, so
    that the guard sees what the user wrote in this session."""

    def __init__(self, user, store, llm, specs, system, runner_for, limits=None, budget=HISTORY_BUDGET,
                 observer=None):
        """user: the user's id in the memory store; store: memory.MemoryStore; llm, specs, system: as for
        run_agent; runner_for: function(user_text) -> run_tool; budget: tokens of history per question;
        observer: an observability.observer.Observer that records every question (None: nothing is recorded)."""
        self.user, self.store, self.llm, self.specs, self.system = user, store, llm, specs, system
        self.runner_for, self.limits, self.budget = runner_for, limits, budget
        self.number = len(store.episodes(user, n=10_000)) + 1
        self.pairs, self.traces = [], []
        self.observer = observer or Observer()
        self.guard = Guard()  # the placeholders of personal data for this conversation, in memory only

    def system_prompt(self, dropped=0):
        """The system prompt with this user's memory, and a note if older messages were left out."""
        block = memory_block(self.store.profile(self.user), self.store.rules(self.user), self.store.episodes(self.user))
        note = f"\n\n({dropped} earlier question(s) of this conversation are not shown.)" if dropped else ""
        return self.system + ("\n\n" + block if block else "") + note

    async def ask(self, question, on_event=None):
        """Answer one question in this conversation and return its trace (with "memory" and "history" added).
        on_event: passed to run_agent (a listener for the streamed events; evaluation/bench.py uses it to
        measure the time to the first text)."""
        history, dropped = fit_history(self.pairs, self.budget)
        system = self.system_prompt(dropped)
        question = self.guard.mask(question)  # history, memory and the trace keep only placeholders
        said = "\n".join([q for q, _ in self.pairs] + [question])
        async with self.observer.request(uuid.uuid4().hex, question, "chat", "chat", self.guard) as watch:
            trace = await run_agent(watch.llm(self.llm), question, self.specs, watch.tools(self.runner_for(said)),
                                    system, self.limits, history, on_event=watch.events(on_event), guard=self.guard)
            watch.done(trace)
        trace["memory"] = {"profile": self.store.profile(self.user), "rules": self.store.rules(self.user)}
        trace["history"] = {"pairs_sent": len(history) // 2, "pairs_dropped": dropped}
        self.pairs.append((question, trace["answer"] or ""))
        self.traces.append(trace)
        return trace

    def feedback(self, rating, comment=""):
        """Rate the last answer: "down" with a comment becomes a rule for the next answers. Returns True if a
        rule was stored."""
        return self.store.record_feedback(self.user, rating, comment)

    def end_session(self):
        """Write one line about this session to long-term memory and start a new, empty history."""
        if self.traces:
            questions = " | ".join(t["question"][:70] for t in self.traces)
            refs = sorted({r for t in self.traces for r in REF.findall(t["answer"] or "")})
            self.store.add_episode(self.user, self.number,
                                   f"asked: {questions}" + (f"; cited: {', '.join(refs[:6])}" if refs else ""))
        self.number += 1
        self.pairs, self.traces = [], []
