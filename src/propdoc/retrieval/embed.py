"""Embeddings: a local model (bge-m3 through Ollama) and the Gemini API, cached on disk by text hash.

python -m propdoc.retrieval.embed --models bge-m3 gemini   embeds every chunk once (a re-run embeds nothing)
Vectors of different models are not compatible, so every model has its own cache file and its own index.
A cache file is read once per process and then kept in memory (VectorStore): reading the 113 MB of the Gemini
file again for every query took about 1 s of each search.

Who uses it: retrieval/search.py (VectorIndex: the chunks at start-up, then one vector per query).
"""

import argparse
import hashlib
import json
import os
import threading
import time
from array import array

import httpx
import ollama
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from ..ingest.fetch import ROOT
from .store import load_chunks

CACHE_DIR = ROOT / "data" / "cache" / "embeddings"
GEMINI_BATCH = 100  # contents per request, every chunk counts as one request for the quota
OLLAMA_BATCH = 16
QUERY_TRIES, QUERY_TIMEOUT, QUERY_WAIT = 2, 5.0, 0.5  # one query: tries, seconds for each, seconds between
SAVE_EVERY = 200  # texts embedded between two saves of the cache


class EmbedderDown(Exception):
    """The embedding service did not answer (timeout, lost connection, 429, 5xx): the search may go on without
    vectors (search.make_configs(fallback=True)). A wrong key or request is not this error."""


class OllamaEmbedder:
    """bge-m3: 1024 dimensions, 8K tokens of context, no prefixes for queries or documents."""

    def __init__(self, model="bge-m3"):
        self.name, self.dim, self.model = model, 1024, model

    def embed_documents(self, chunks):
        return self._embed([c["embed_text"] for c in chunks])

    def embed_query(self, text):
        return self._embed([text])[0]

    def _embed(self, texts):
        vectors = []
        for i in range(0, len(texts), OLLAMA_BATCH):
            vectors += ollama.embed(model=self.model, input=texts[i:i + OLLAMA_BATCH])["embeddings"]
        return [list(v) for v in vectors]


class GeminiEmbedder:
    """gemini-embedding-2: no task_type, the task is a text prefix (see the Gemini embeddings docs).
    Each text goes in its own Content, otherwise a list is merged into a single vector."""

    def __init__(self, model="gemini-embedding-2", dim=768):
        load_dotenv(ROOT / ".env")
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model, self.dim, self.name = model, dim, f"gemini-{dim}"
        self.config = types.EmbedContentConfig(output_dimensionality=dim)

    def embed_documents(self, chunks):
        # the header of embed_text already holds the title, so the title field says none
        return self._embed([f"title: none | text: {c['embed_text']}" for c in chunks])

    def embed_query(self, text):
        """The vector of one query. A person is waiting, so at most QUERY_TRIES tries of QUERY_TIMEOUT seconds,
        then EmbedderDown; embedding the corpus (_request) waits out an outage with backoff instead."""
        config = types.EmbedContentConfig(output_dimensionality=self.dim,
                                          http_options=types.HttpOptions(timeout=int(QUERY_TIMEOUT * 1000)))
        contents = [types.Content(parts=[types.Part(text=f"task: search result | query: {text}")])]
        for attempt in range(1, QUERY_TRIES + 1):
            try:
                response = self.client.models.embed_content(model=self.model, contents=contents, config=config)
                return list(response.embeddings[0].values)
            except (errors.APIError, httpx.TransportError) as e:
                code = getattr(e, "code", None)
                if isinstance(e, errors.APIError) and code != 429 and code < 500:
                    raise
                if attempt == QUERY_TRIES:
                    raise EmbedderDown(f"{type(e).__name__}{f' {code}' if code else ''}") from e
            time.sleep(QUERY_WAIT)

    def _embed(self, texts):
        vectors = []
        for i in range(0, len(texts), GEMINI_BATCH):
            batch = texts[i:i + GEMINI_BATCH]
            vectors += self._request(batch)
        return vectors

    def _request(self, batch):
        contents = [types.Content(parts=[types.Part(text=t)]) for t in batch]
        for attempt in range(6):
            try:
                response = self.client.models.embed_content(model=self.model, contents=contents,
                                                            config=self.config)
                vectors = [list(e.values) for e in response.embeddings]
                if len(vectors) != len(batch):
                    raise RuntimeError(f"asked for {len(batch)} vectors, got {len(vectors)}")
                return vectors
            except errors.APIError as exc:
                if exc.code not in (429, 500, 503) or attempt == 5:
                    raise
                time.sleep(2 ** attempt * 2)  # back off and try again


def make_embedder(name):
    return {"bge-m3": OllamaEmbedder, "gemini": GeminiEmbedder}[name]()


def cache_key(embedder, kind, text):
    return hashlib.sha256(f"{embedder.name}|{kind}|{text}".encode()).hexdigest()


class VectorStore:
    """One cache file in memory. The file stays the source of truth: before every use only the lines added since
    the last read are read, whether this process or another one (`make embed`) wrote them. Searches run in
    several threads, so reading and writing hold a lock; the calls to the embedding service do not."""

    def __init__(self, path):
        """path: the .jsonl file; nothing is read until the first refresh()."""
        self.path, self.vectors, self.read_to, self.lock = path, {}, 0, threading.Lock()

    def refresh(self):
        """Read the lines added since the last time and return {key: vector}. A file that got shorter or is gone
        was replaced, so it is read from the start. A last line without its end is left for the next time."""
        with self.lock:
            size = self.path.stat().st_size if self.path.exists() else 0
            if size < self.read_to:
                self.vectors, self.read_to = {}, 0
            if size > self.read_to:
                with open(self.path, "rb") as fh:
                    fh.seek(self.read_to)
                    for line in fh:
                        if not line.endswith(b"\n"):
                            break
                        row = json.loads(line)
                        self.vectors[row["k"]] = array("d", row["v"])  # a list of floats takes 4 times the memory
                        self.read_to += len(line)
            return self.vectors

    def add(self, rows):
        """Append (key, vector) pairs to the file; the next refresh() brings them into memory."""
        with self.lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.writelines(json.dumps({"k": key, "v": [round(x, 6) for x in vector]}) + "\n" for key, vector in rows)


_STORES = {}  # path -> VectorStore, for the life of the process


def cached(embedder, kind, texts, embed, cache_dir=CACHE_DIR):
    """Vectors for the texts: from the cache when the text was embedded before. Returns (vectors, new)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{embedder.name}.jsonl"
    vectors = _STORES.setdefault(path, VectorStore(path))
    store = vectors.refresh()
    keys = [cache_key(embedder, kind, t) for t in texts]
    missing = [i for i, k in enumerate(keys) if k not in store]
    for start in range(0, len(missing), SAVE_EVERY):  # saved piece by piece: a failure keeps the progress
        part = missing[start:start + SAVE_EVERY]
        fresh = embed([texts[i] for i in part])
        vectors.add((keys[i], vector) for i, vector in zip(part, fresh, strict=True))
        store = vectors.refresh()
    return [list(store[k]) for k in keys], len(missing)


def document_vectors(embedder, chunks, cache_dir=CACHE_DIR):
    """Vectors of the chunks, in order. The cache key is the text that is really embedded."""
    texts = [c["embed_text"] for c in chunks]
    by_text = dict(zip(texts, chunks, strict=True))
    return cached(embedder, "doc", texts,
                  lambda missing: embedder.embed_documents([by_text[t] for t in missing]), cache_dir)


def query_vector(embedder, text, cache_dir=CACHE_DIR):
    """The vector of one query: a repeated query costs no call to the embedding service."""
    vectors, _ = cached(embedder, "query", [text], lambda t: [embedder.embed_query(t[0])], cache_dir)
    return vectors[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["bge-m3", "gemini"])
    parser.add_argument("--strategy", default="structural")
    args = parser.parse_args(argv)
    chunks = load_chunks(args.strategy)
    for name in args.models:
        embedder = make_embedder(name)
        started = time.time()
        vectors, new = document_vectors(embedder, chunks)
        print(f"{embedder.name}: {len(vectors)} chunks, embedded now {new}, "
              f"{time.time() - started:.0f}s, dimension {len(vectors[0])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
