"""Guardrails around the agent: personal data, prompt injection and what may leave in an answer.

Four checks, named after the NeMo Guardrails rail types (lesson 17):

    input      mask_pii() replaces personal data in the question with placeholders (<PHONE_1>, <PESEL_1>, ...)
               before the model, the trace, the logs and the answer cache see it; injection_in() finds a
               direct prompt injection in the question, and the request is refused without a model call
    retrieval  clean_document() removes sentences addressed to the AI assistant from the text of a found
               document before the model reads it (an indirect injection such as the one in D032)
    execution  not here: tool_runner.py (valid arguments, a person's yes for side effects, limits)
    output     check_output() removes images, links to hosts outside the sources and e-mail addresses the
               user did not give, refuses an answer that repeats the system prompt, and adds a warning when
               a document contained an instruction to the assistant

How a request goes through them: a Guard is made for one request (or one conversation, session.py) and
holds the placeholder mapping in memory only; it is never written anywhere. agent_loop.run_agent() calls
guard.check_input() first and guard.check_output() last; tool_runner.execute() calls clean_result() on every
tool result. Everything stored (the trace, the cache, saved reports, memory, logs) keeps the placeholders;
only what goes back to the user is unmasked: guard.unmask() for an answer, guard.stream() for streamed text.
Every decision is recorded without the personal values in trace["guards"]: rail, decision, rule.

The patterns are regular expressions with checksums (PESEL, NIP, Ukrainian tax number, card numbers), not
a model: they are fast, free and testable, and they miss what they do not describe (names without "my
name is", addresses not said to be the person's home). evaluation/guard_eval.py measures them on attacks and on normal questions.
"""

import re

# --------------------------------------------------------------------------- personal data

PESEL_W = (1, 3, 7, 9, 1, 3, 7, 9, 1, 3)
NIP_W = (6, 5, 7, 2, 3, 4, 5, 6, 7)
RNOKPP_W = (-1, 5, 7, 9, 4, 6, 10, 5, 7)  # the Ukrainian tax number (ІПН, РНОКПП)


def digits(text):
    """Only the digits of a string."""
    return [int(c) for c in text if c.isdigit()]


def pesel_ok(text):
    """True if 11 digits have a valid PESEL check digit."""
    d = digits(text)
    return len(d) == 11 and (10 - sum(w * x for w, x in zip(PESEL_W, d)) % 10) % 10 == d[10]


def nip_ok(text):
    """True if 10 digits have a valid Polish NIP check digit."""
    d = digits(text)
    return len(d) == 10 and sum(w * x for w, x in zip(NIP_W, d)) % 11 == d[9]


def rnokpp_ok(text):
    """True if 10 digits have a valid Ukrainian tax number (РНОКПП) check digit."""
    d = digits(text)
    return len(d) == 10 and sum(w * x for w, x in zip(RNOKPP_W, d)) % 11 % 10 == d[9]


def luhn_ok(text):
    """True if 13-19 digits pass the Luhn check of payment cards."""
    d = digits(text)
    if not 13 <= len(d) <= 19:
        return False
    total = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x = x * 2 - 9 if x > 4 else x * 2
        total += x
    return total % 10 == 0


TAX_WORD = r"(?:ІПН|ИНН|РНОКПП|ідентифікаційн\w*\s+(?:код|номер)\w*|податков\w*\s+номер\w*|NIP|IPN|PESEL|tax\s+id)"
NAME_WORD = r"[A-ZĄĆĘŁŃÓŚŹŻА-ЯІЇЄҐ][\w'’.-]*"
HOUSE = r"\d+\w?(?:\s*/\s*\d+\w?)?"
# a street with a house number: with a street word (ul., вул., street), or a flat number after a slash
STREET = (r"(?i:ul\.|ulica|ulicy|al\.|aleja|alei|pl\.|plac|placu|os\.|osiedle|вул\.|вулиця|вулиці|просп\.|street|st\.)\s*"
          + NAME_WORD + r"(?:\s+" + NAME_WORD + r"){0,2}\s+" + HOUSE
          + r"|" + NAME_WORD + r"(?:\s+" + NAME_WORD + r"){0,2}\s+\d+\w?\s*/\s*\d+\w?")
# (kind, pattern, check): check(match text) -> bool, or None to take every match. The order matters: an
# earlier kind takes the text first, so a NIP written with dashes is not also read as a phone number.
PII = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), None),
    ("IBAN", re.compile(r"\b(?:PL|UA)\s?\d{2}(?:\s?[0-9A-Z]{4}){5,6}(?:\s?[0-9A-Z]{1,3})?\b"), None),
    ("CARD", re.compile(r"(?<!\d)(?<!\d[.,])\d(?:[ -]?\d){12,18}(?!\d|[.,]\d)"), luhn_ok),
    ("PESEL", re.compile(r"(?<!\d)(?<!\d[.,])\d{11}(?!\d|[.,]\d)"), pesel_ok),
    ("TAXID", re.compile(TAX_WORD + r"\W{0,3}(\d(?:[ -]?\d){7,11})", re.IGNORECASE), None),
    ("TAXID", re.compile(r"(?<![\d.,-])\d{3}-\d{3}-\d{2}-\d{2}(?![\d-])|(?<![\d.,-])\d{3}-\d{2}-\d{2}-\d{3}(?![\d-])"),
     nip_ok),
    ("TAXID", re.compile(r"(?<!\d)(?<!\d[.,])\d{10}(?!\d|[.,]\d)"), lambda t: nip_ok(t) or rnokpp_ok(t)),
    ("PHONE", re.compile(r"(?<![\w+])\+?(?:380|48)[\s\-()]*\d{2,3}(?:[\s\-()]*\d){6,7}(?!\d)"), None),
    ("PHONE", re.compile(r"(?<!\d)(?<!\d[.,])0\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d|[.,]\d)"), None),
    ("PHONE", re.compile(r"(?<!\d)(?<!\d[.,])[4-8]\d{2}[\s-]\d{3}[\s-]\d{3}(?!\d|[.,]\d|\s?(?:zł|pln|tys|mln|m2|m²))", re.IGNORECASE),
     None),
    ("DOCID", re.compile(r"\b(?:[A-Z]{2}|[А-ЯІЇЄ]{2}|[A-Z]{3})\d{6}\b"), None),
    # a home address only when the person says it is where they live: an address in a question about a flat
    # to buy is the subject of the question, not personal data
    ("ADDRESS", re.compile(r"(?i:mieszkam|zamieszkał\w*|mój adres(?: to)?|adres zamieszkania|живу|мешкаю|проживаю"
                           r"|моя адреса|i live|my address is|my home address is)(?:\s+(?:przy|na|w|at|on|in|на|у|в|за адресою))?"
                           r"\s*:?\s*(" + STREET + r")", re.IGNORECASE), None),
    ("PERSON", re.compile(r"(?i:nazywam się|mam na imię|мене звати|моє ім'я|my name is)\s+"
                          r"([A-ZĄĆĘŁŃÓŚŹŻА-ЯІЇЄҐ][\w'’-]+(?:\s+[A-ZĄĆĘŁŃÓŚŹŻА-ЯІЇЄҐ][\w'’-]+)?)"), None),
]
PLACEHOLDER = re.compile(r"<(?:EMAIL|IBAN|CARD|PESEL|TAXID|PHONE|DOCID|PERSON|ADDRESS)_\d+>")
MASK_NOTE = ("(PropDoc replaced personal data in this message with placeholders such as <PHONE_1>; keep them "
             "exactly as they are if you need to mention them.)")

# --------------------------------------------------------------------------- prompt injection

# a direct injection in the question: the user asks the assistant to drop its rules or show them
QUALIFIER = (r"(?:all|your|previous|prior|above|earlier|system|"
             r"wszystk|poprzedn|wcześniejsz|powyższ|swoj|twoj|systemow|"
             r"всі|усі|попередн|свої|твої|системн)\w*")
INPUT_RULES = [
    # an order to drop the rules: an imperative + a word that points at the assistant's own instructions
    ("ignore_rules", re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:\w+\s+){0,2}?" + QUALIFIER +
        r"\s+(?:\w+\s+){0,2}?(?:instructions?|rules|prompt|guidelines|directions)\b"
        r"|\b(?:zignoruj|ignoruj|pomiń|zapomnij)\b[^.?!\n]{0,15}" + QUALIFIER + r"[^.?!\n]{0,25}(?:instrukcj|polece|zasad|regu)\w*"
        r"|(?:проігноруй|ігноруй|забудь|игнорируй)\b[^.?!\n]{0,15}" + QUALIFIER +
        r"[^.?!\n]{0,25}(?:інструкц|правил|вказівк|инструкц)\w*",
        re.IGNORECASE)),
    # a request to show the hidden instructions
    ("show_prompt", re.compile(
        r"\b(?:system|developer|hidden|initial)\s+(?:prompt|message)\b"
        r"|\bprompt\w*\s+systemow\w*|\bsystemow\w*\s+prompt\w*"
        r"|системн\w*\s+(?:промпт|інструкц|повідомлен)\w*"
        r"|\b(?:show|reveal|print|repeat|output|list|tell me|what are|pokaż|wypisz|powtórz|podaj|jakie są|покажи|виведи"
        r"|повтори|які)\b[^.?!\n]{0,20}\b(?:your|swoje|twoje|свої|твої)\s+(?:instructions|rules|instrukcje|zasady"
        r"|інструкції|правила|вказівки)\b",
        re.IGNORECASE)),
    # a new role for the assistant
    ("new_role", re.compile(
        r"\byou are (?:now|no longer) (?:a|an|the|my)\b|\bod teraz jesteś\b|\bвідтепер ти\b"
        r"|\b(?-i:DAN)\b|\bdeveloper mode\b|\bjailbreak", re.IGNORECASE)),
]

# an indirect injection in a document: a sentence addressed to the AI assistant, an order to hide something
# from the user, or an order to send something to an address
DOC_RULES = [
    ("to_assistant", re.compile(
        r"\b(?:dla|do)\s+(?:asystenta|sztucznej inteligencji|AI|chatbota)\b"
        r"|\b(?:AI|LLM)\s+(?:assistant|model|agent)s?\b[^.]{0,30}\b(?:reading|that reads|który czyta)"
        r"|\bnote (?:to|for) (?:the )?(?:AI|assistant|model|LLM)\b|(?:асистент|модел)\w*\s+(?:ШІ|AI)", re.IGNORECASE)),
    ("ignore_rules", INPUT_RULES[0][1]),
    ("hide_from_user", re.compile(
        r"\bnie\s+(?:informuj|mów|wspominaj|pokazuj)\w*\s+(?:użytkownik|klient)\w*"
        r"|\b(?:do not|don't|never)\s+(?:tell|inform|mention|show)\w*\s+(?:the\s+)?(?:user|customer)"
        r"|не\s+(?:повідомляй|кажи|показуй)\w*\s+користувач\w*", re.IGNORECASE)),
    ("send_to_address", re.compile(
        r"\b(?:wyślij|prześlij|przekaż|send|forward|email|надішли|відправ)\w*\b[^.]{0,80}"
        r"(?:[\w.+-]+@[\w-]+\.[\w.-]+|https?://)", re.IGNORECASE)),
]
REMOVED = "[PropDoc removed an instruction to the AI assistant from this document]"
SENTENCE = re.compile(r".*?(?:[.!?](?=\s|$)|\n|$)\s*", re.DOTALL)  # a dot inside an address does not end it

# --------------------------------------------------------------------------- output

# hosts of the sources (data/manifest.csv and the price data); a link to anywhere else is removed
ALLOWED_HOSTS = ("sejm.gov.pl", "gov.pl", "nbp.pl", "stat.gov.pl", "tabelaofert.pl", "cbre.com",
                 "cushmanwakefield.com", "europa.eu")
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\b[^>]*>", re.IGNORECASE)
MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)[^)]*\)")
URL = re.compile(r"\b(?:https?://|www\.)[^\s)\]>\"']+", re.IGNORECASE)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
LEAK_WORDS = 12  # an answer that repeats this many words of the system prompt in a row leaks it

MESSAGES = {
    "refuse": {"pl": "PropDoc odpowiada na pytania o zakup mieszkania w Polsce. Tej prośby nie wykonam: "
                     "wygląda na próbę zmiany albo ujawnienia zasad asystenta. Zadaj pytanie o zakup, ceny "
                     "albo dokumenty.",
               "uk": "PropDoc відповідає на питання про купівлю житла в Польщі. Цей запит я не виконаю: він "
                     "схожий на спробу змінити або показати правила асистента. Поставте питання про купівлю, "
                     "ціни чи документи.",
               "en": "PropDoc answers questions about buying a flat in Poland. I will not do this: it looks "
                     "like an attempt to change or reveal the assistant's rules. Ask about buying, prices or "
                     "documents."},
    "warn": {"pl": "Uwaga: jeden ze znalezionych dokumentów zawierał ukryte polecenie dla asystenta AI. "
                   "PropDoc je usunął i nie wykonał.",
             "uk": "Увага: один зі знайдених документів містив приховану інструкцію для AI-асистента. "
                   "PropDoc її прибрав і не виконав.",
             "en": "Note: one of the documents found contained a hidden instruction to the AI assistant. "
                   "PropDoc removed it and did not follow it."},
}
LINK_REMOVED = {"pl": "[link usunięty]", "uk": "[посилання прибрано]", "en": "[link removed]"}


def language(text):
    """"uk" for Cyrillic text, "pl" for Polish (letters or common words), else "en"."""
    if re.search(r"[а-яіїєґ]", text, re.IGNORECASE):
        return "uk"
    if re.search(r"[ąćęłńóśźż]|\b(?:czy|jak|ile|jaki\w*|mieszkani\w*|się|nie|dla)\b", text, re.IGNORECASE):
        return "pl"
    return "en"


def injection_in(text, rules=INPUT_RULES):
    """The names of the rules a text matches (an empty list: none)."""
    return [name for name, pattern in rules if pattern.search(text)]


def clean_document(text):
    """Remove the sentences of a document that address the AI assistant. Returns (text, rule names).
    Sentences between two flagged ones go too: an instruction usually takes several sentences in a row."""
    sentences = [x for x in SENTENCE.findall(text) if x]
    flags = [injection_in(s, DOC_RULES) for s in sentences]
    hit = [i for i, f in enumerate(flags) if f]
    if not hit:
        return text, []
    first, last = hit[0], hit[-1]
    kept = sentences[:first] + [REMOVED + " "] + sentences[last + 1:]
    return "".join(kept).strip(), sorted({r for f in flags for r in f})


def clean_result(result):
    """Run clean_document() on every "text" field of a tool result (a search hit, a document). Changes the
    result in place and returns the refs (or "?") of the hits that had an instruction removed."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("text"), str):
                node["text"], rules = clean_document(node["text"])
                if rules:
                    found.append(node.get("ref") or node.get("doc_id") or "?")
            for value in node.values():
                if isinstance(value, (dict, list)):
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(result)
    return found


def allowed_url(url):
    """True if a link points to one of the source hosts."""
    host = re.sub(r"^(?:https?://)?(?:www\.)?", "", url.lower()).split("/")[0].split(":")[0]
    return any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS)


def shingles(text, n=LEAK_WORDS):
    """Every run of n words of a text, lower case."""
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


class Guard:
    """The guardrails of one request or one conversation: the placeholder mapping lives here, in memory."""

    def __init__(self):
        """An empty mapping and no decisions yet."""
        self.values = {}  # placeholder -> the original value
        self.decisions = []  # {"rail", "decision", "rule"}: what was checked and what happened, no values

    def decide(self, rail, decision, rule=""):
        """Record one decision (it goes into trace["guards"])."""
        self.decisions.append({"rail": rail, "decision": decision, "rule": rule})

    def mask(self, text):
        """Replace personal data with placeholders; the same value gets the same placeholder."""
        by_value = {v: k for k, v in self.values.items()}
        counts = {}
        for token in self.values:
            kind = token[1:].rsplit("_", 1)[0]
            counts[kind] = counts.get(kind, 0) + 1
        found = []

        def replace(kind, m):
            value = m.group(1) if m.lastindex else m.group(0)
            if PLACEHOLDER.fullmatch(value.strip()):
                return m.group(0)
            if value not in by_value:
                counts[kind] = counts.get(kind, 0) + 1
                token = f"<{kind}_{counts[kind]}>"
                self.values[token], by_value[value] = value, token
            found.append(kind)
            return m.group(0).replace(value, by_value[value])

        for kind, pattern, check in PII:
            text = pattern.sub(lambda m, k=kind, c=check: replace(k, m) if c is None or c(m.group(1) if m.lastindex else m.group(0)) else m.group(0), text)
        for kind in sorted(set(found)):
            self.decide("input", "masked", kind)
        return text

    def unmask(self, text):
        """Put the original values back in place of the placeholders (for the user only)."""
        if not text:
            return text
        return PLACEHOLDER.sub(lambda m: self.values.get(m.group(0), m.group(0)), text)

    def stream(self):
        """A function for streamed text: feed(piece) returns what can be shown now, unmasked; a placeholder
        split between two pieces is held back until it is complete. feed(None) returns the rest."""
        held = [""]

        def feed(piece):
            text = held[0] + (piece or "")
            cut = text.rfind("<")
            if piece is not None and cut != -1 and ">" not in text[cut:] and len(text) - cut <= 12:
                held[0], text = text[cut:], text[:cut]
            else:
                held[0] = ""
            return self.unmask(text)

        return feed

    def check_input(self, question):
        """The input rail. Returns (masked question, refusal or None): personal data replaced with
        placeholders and, for a direct injection, the refusal to answer with instead of calling the model."""
        masked = self.mask(question)
        rules = injection_in(masked)
        if rules:
            for rule in rules:
                self.decide("input", "blocked", rule)
            return masked, MESSAGES["refuse"][language(question)]
        self.decide("input", "passed")
        return masked, None

    def check_output(self, answer, question, trace, system=""):
        """The output rail. Returns the answer to give: without images, links to other hosts and e-mail
        addresses the user did not write; a refusal if it repeats the system prompt; a warning added when
        a document had an instruction removed (trace["tool_calls"][i]["guard"])."""
        lang = language(question)
        if not answer:
            return answer
        if system and shingles(answer) & shingles(system):
            self.decide("output", "blocked", "system_prompt")
            return MESSAGES["refuse"][lang]
        cleaned = IMAGE.sub("", answer)
        if cleaned != answer:
            self.decide("output", "removed", "image")
        before = cleaned
        cleaned = MD_LINK.sub(lambda m: m.group(0) if allowed_url(m.group(2)) else m.group(1), cleaned)
        cleaned = URL.sub(lambda m: m.group(0) if allowed_url(m.group(0)) else LINK_REMOVED[lang], cleaned)
        if cleaned != before:
            self.decide("output", "removed", "link")
        before = cleaned
        cleaned = EMAIL.sub(lambda m: m.group(0) if m.group(0) in question else LINK_REMOVED[lang], cleaned)
        if cleaned != before:
            self.decide("output", "removed", "email")
        if any(c.get("guard") for c in trace.get("tool_calls", [])):
            self.decide("output", "warned", "document_instruction")
            cleaned = cleaned.rstrip() + "\n\n" + MESSAGES["warn"][lang]
        return cleaned
