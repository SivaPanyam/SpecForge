"""Bounded, document-local suffix lookup over token IDs."""
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
from time import perf_counter
from typing import Iterable, Sequence

MAGIC = b"SFIDX1\0\0"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


@dataclass(frozen=True)
class IndexConfig:
    max_tokens: int = 50_000
    memory_bytes: int = 64 << 20
    max_suffix: int = 16

    def __post_init__(self):
        if not (0 < self.max_tokens < 2**32 and 0 < self.memory_bytes and 1 <= self.max_suffix <= 64):
            raise ValueError("invalid index limits")

    def workspace(self, count, source_bytes):
        return 48 * source_bytes + (128 + 8 * self.max_suffix) * count


@dataclass(frozen=True)
class CorpusDocument:
    id: str
    source: str
    revision: str
    license: str
    split: str
    text: str

    def __post_init__(self):
        if self.split not in ("build", "validation", "test") or any(
            not isinstance(value, str) or not value.strip() for value in asdict(self).values()
        ):
            raise ValueError("documents require identity, source, revision, license, split and text")


@dataclass(frozen=True)
class IndexTokenizer:
    tokenizer: object
    revision: str
    vocabulary_size: int


def identity(adapter):
    if isinstance(adapter, IndexTokenizer):
        tokenizer, revision, width = adapter.tokenizer, adapter.revision, adapter.vocabulary_size
    else:
        tokenizer = adapter.tokenizer
        revision, width = adapter.metadata.revision, adapter.metadata.vocabulary_size
    if not re.fullmatch("[0-9a-f]{40}", revision or ""):
        raise ValueError("a pinned tokenizer revision is required")
    return {
        "revision": revision, "width": width,
        "tokenizer_sha256": hashlib.sha256(canonical({
            "backend": json.loads(tokenizer.backend_tokenizer.to_str()),
            "special_tokens": tokenizer.special_tokens_map,
            "special_ids": tokenizer.all_special_ids,
        })).hexdigest(),
    }


@dataclass(frozen=True)
class Candidate:
    tokens: tuple[int, ...]
    frequency: int
    sources: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Lookup:
    candidates: tuple[Candidate, ...] = ()
    suffix_length: int = 0
    reason: str = "miss"
    seconds: float = 0.
    index_id: str = ""
    occurrences_inspected: int = 0


def shingles(text):
    words = re.findall(r"\w+", text.casefold())
    return set(zip(words, words[1:], words[2:]))


def little_endian(values):
    if sys.byteorder != "little":
        values = array("I", values)
        values.byteswap()
    return values.tobytes()


class SuffixIndex:
    def __init__(self, meta, tokens, offsets):
        self._meta, self._tokens, self._offsets = meta, tokens, offsets
        self._docs = [doc for doc in meta["documents"] if "end" in doc]
        self._ends = [doc["end"] for doc in self._docs]

    @classmethod
    def build(cls, adapter, documents: Iterable[CorpusDocument], *, config=IndexConfig(), kind="synthetic") -> "SuffixIndex":
        if kind not in ("synthetic", "external"):
            raise ValueError("unknown corpus kind")
        documents = sorted(documents, key=lambda doc: doc.id)
        if not documents or len({doc.id for doc in documents}) != len(documents):
            raise ValueError("a corpus requires unique document IDs")
        if kind == "external" and {doc.split for doc in documents} != {"build", "validation", "test"}:
            raise ValueError("external corpora require build, validation and test partitions")
        provenance = [asdict(doc) for doc in documents]
        source_bytes = sum(len(canonical(row)) for row in provenance)
        if config.workspace(0, source_bytes) > config.memory_bytes:
            raise ValueError("corpus input exceeds memory budget")
        heldout = [shingles(doc.text) for doc in documents if doc.split != "build"]
        hashes = [hashlib.sha256(doc.text.encode()).hexdigest() for doc in documents]
        seen = {digest for doc, digest in zip(documents, hashes) if doc.split != "build"}
        tokens = array("I")
        model = identity(adapter)
        for doc, row, digest in zip(documents, provenance, hashes):
            del row["text"]
            row["sha256"] = digest
            if doc.split != "build":
                continue
            grams = shingles(doc.text)
            if digest in seen or any(grams and other and len(grams & other) / len(grams | other) >= .8
                                     for other in heldout):
                row["excluded"] = "duplicate or heldout overlap"
                continue
            seen.add(digest)
            ids = adapter.tokenizer.encode(doc.text, add_special_tokens=False)
            if not ids:
                row["excluded"] = "empty tokenization"
                continue
            size = len(tokens) + len(ids)
            if size > config.max_tokens or config.workspace(size, source_bytes) > config.memory_bytes:
                raise ValueError("index exceeds token or memory budget")
            if any(i >= model["width"] for i in ids):
                raise ValueError("token ID exceeds model vocabulary")
            tokens.extend(ids)
            row["end"] = size
        if not tokens:
            raise ValueError("corpus contains no indexable tokens")
        meta = {"format": 1, "kind": kind, "tokenizer": model, "config": asdict(config),
                "corpus_sha256": hashlib.sha256(canonical(provenance)).hexdigest(), "documents": provenance,
                "token_count": len(tokens)}
        index = cls(meta, tokens, array("I"))
        index._offsets = array("I", sorted(range(len(tokens)), key=index._key))
        return index

    def _key(self, offset):
        end = self._ends[bisect_right(self._ends, offset)]
        return tuple(self._tokens[offset:min(end, offset + self._meta["config"]["max_suffix"])])

    def assert_compatible(self, adapter):
        if identity(adapter) != self._meta["tokenizer"]:
            raise ValueError("suffix index tokenizer or model vocabulary is incompatible")

    def manifest(self):
        return json.loads(canonical(self._meta))

    @property
    def resident_bytes(self):
        return (sys.getsizeof(self._tokens) + sys.getsizeof(self._offsets)
                + len(canonical(self._meta)) + sys.getsizeof(self._ends))

    def save(self, path):
        manifest = canonical(self._meta)
        payload = little_endian(self._tokens) + little_endian(self._offsets)
        with Path(path).open("xb") as file:
            file.write(MAGIC + struct.pack("<I", len(manifest)) + manifest + payload)
            file.write(hashlib.sha256(manifest + payload).digest())

    @classmethod
    def load(cls, path, *, memory_bytes=64 << 20):
        path = Path(path)
        if path.stat().st_size * 8 > memory_bytes:
            raise ValueError("index exceeds load memory budget")
        with path.open("rb") as file:
            if file.read(8) != MAGIC:
                raise ValueError("unrecognized suffix index")
            header = file.read(4)
            if len(header) != 4:
                raise ValueError("truncated suffix index")
            length = struct.unpack("<I", header)[0]
            if length > path.stat().st_size - 44:
                raise ValueError("invalid suffix index manifest length")
            manifest, body = file.read(length), file.read()
        payload, checksum = body[:-32], body[-32:]
        if hashlib.sha256(manifest + payload).digest() != checksum:
            raise ValueError("index checksum mismatch")
        try:
            meta = json.loads(manifest)
            config = IndexConfig(**meta["config"])
            count = meta["token_count"]
            width = meta["tokenizer"]["width"]
            if (meta["format"] != 1 or not 0 < count <= config.max_tokens or len(payload) != 8 * count
                    or config.workspace(count, length) > memory_bytes):
                raise ValueError("invalid index dimensions or load budget")
            tokens, offsets = array("I"), array("I")
            tokens.frombytes(payload[:4 * count])
            offsets.frombytes(payload[4 * count:])
            if sys.byteorder != "little":
                tokens.byteswap()
                offsets.byteswap()
            index = cls(meta, tokens, offsets)
            if (not index._ends or index._ends[-1] != count or
                    any(a >= b for a, b in zip([0, *index._ends], index._ends)) or
                    max(tokens) >= width or sorted(offsets) != list(range(count)) or
                    any(index._key(a) > index._key(b) for a, b in zip(offsets, offsets[1:]))):
                raise ValueError("invalid index tokens, boundaries or suffix ordering")
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError("invalid index metadata") from error
        return index

    def _bound(self, query, right=False):
        lo, hi = 0, len(self._offsets)
        while lo < hi:
            middle = (lo + hi) // 2
            key = self._key(self._offsets[middle])[:len(query)]
            if key < query or (right and key == query):
                lo = middle + 1
            else:
                hi = middle
        return lo

    def retrieve(self, history: Sequence[int], length: int, *, min_suffix: int = 1, max_candidates: int = 4,
                 occurrence_limit: int = 256, timeout_ms: float = 50.) -> Lookup:
        if not (1 <= min_suffix <= 64 and 1 <= length <= 64 and 1 <= max_candidates <= 64
                and 1 <= occurrence_limit <= 4096 and 0 <= timeout_ms <= 60_000):
            raise ValueError("invalid retrieval bounds")
        started = perf_counter()
        deadline = started + timeout_ms / 1000
        inspected = 0

        def result(candidates=(), size=0, reason="miss"):
            return Lookup(candidates, size, reason, perf_counter() - started,
                          self._meta["corpus_sha256"], inspected)
        for size in range(min(len(history), self._meta["config"]["max_suffix"]), min_suffix - 1, -1):
            if perf_counter() >= deadline:
                return result(reason="timeout")
            query = tuple(history[-size:])
            low, high = self._bound(query), self._bound(query, right=True)
            frequencies = Counter()
            sources = defaultdict(list)
            for position in range(low, min(high, low + occurrence_limit)):
                if perf_counter() >= deadline:
                    return result(reason="timeout")
                inspected += 1
                offset = self._offsets[position]
                doc = bisect_right(self._ends, offset)
                start = offset + size
                end = self._ends[doc]
                continuation = tuple(self._tokens[start:min(end, start + length)])
                if continuation:
                    frequencies[continuation] += 1
                    relative = start - (self._ends[doc - 1] if doc else 0)
                    sources[continuation].append((self._docs[doc]["id"], relative))
            if frequencies:
                ranked = sorted(frequencies, key=lambda ids: (-frequencies[ids], -len(ids), ids))
                if perf_counter() >= deadline:
                    return result(reason="timeout")
                return result(tuple(Candidate(ids, frequencies[ids], tuple(sources[ids]))
                                    for ids in ranked[:max_candidates]), size, "hit")
        return result()
