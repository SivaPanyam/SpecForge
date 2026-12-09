"""Frozen model, prompt, and run identities."""
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re

from benchmarks.long_context.memory import geometry, inventory
from specforge.retrieval_index import canonical, identity

SCHEMA = 1
KINDS = ("natural", "technical", "code", "repetitive", "low_overlap")
METHODS = ("cached", "experimental_mixed_width", "canonical_adaptive")


def digest(value):
    return sha256(canonical(value)).hexdigest()


def hash_file(path):
    with Path(path).open("rb") as reader:
        return file_digest(reader, "sha256").hexdigest()


def prompt_source(adapter, path, expected_sha, kind, source, license_name):
    if kind not in KINDS or not source.strip() or not license_name.strip():
        raise ValueError("prompt requires condition, source and license")
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected_sha:
        raise ValueError("source SHA-256 mismatch")
    tokens = tuple(adapter.encode(data.decode("utf-8"), add_special_tokens=False))
    return tokens, dict(sha256=expected_sha, kind=kind, source=source, license=license_name,
                        available_tokens=len(tokens), tokenizer=identity(adapter))


def prefix(tokens, length, budget, limit):
    if min(length, budget, limit) < 1 or length + budget > limit:
        raise ValueError("requested input and output exceed the context budget")
    if length > len(tokens):
        raise ValueError("source has too few tokens for the requested prefix")
    return tuple(tokens[:length])


def model_profile(adapter, identifier):
    model = adapter.model
    config = model.config.get_text_config()
    if not re.fullmatch(r"[0-9a-f]{40}", adapter.metadata.revision or ""):
        raise ValueError("pinned checkpoint revision required")
    if not 1 <= adapter.metadata.context_window <= config.max_position_embeddings:
        raise ValueError("invalid configured context")
    weights = inventory((tensor,) for tensor in model.parameters())["devices"]
    placements = sorted({str(t.device) for t in (*model.parameters(), *model.buffers())})
    q = getattr(model.config, "quantization_config", None)
    return dict(identifier=identifier, revision=adapter.metadata.revision,
                architecture=type(model).__name__, model_type=config.model_type,
                parameters=sum(t.numel() for t in model.parameters()),
                layers=[asdict(layer) for layer in geometry(config)], attention_heads=config.num_attention_heads,
                configured_context=config.max_position_embeddings, effective_limit=adapter.metadata.context_window,
                validated_context=None, rope=getattr(config, "rope_parameters", None),
                sliding_window=getattr(config, "sliding_window", None),
                weight_dtype=str(model.dtype), quantization=q.to_dict() if hasattr(q, "to_dict") else q,
                expected_kv_dtype=str(model.dtype), weight_storage=weights, placement=placements,
                cache="DynamicCache", backend=model.config._attn_implementation,
                device_map=getattr(model, "hf_device_map", None), offloading=any(p != str(model.device) for p in placements))


def write_new(path, value):
    temp = path.with_suffix(".partial")
    with temp.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    if os.name == "nt":
        os.rename(temp, path)  # Windows rename fails if the destination exists.
    else:
        os.link(temp, path)
        temp.unlink()


class Ledger:
    def __init__(self, root, config):
        manifest = dict(schema=SCHEMA, **config)
        self.id = digest(manifest)
        self.directory = Path(root) / self.id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest = self.directory / "manifest.json"
        frozen = dict(manifest, experiment_id=self.id)
        if not self.manifest.exists():
            try:
                write_new(self.manifest, frozen)
            except FileExistsError:
                if not self.manifest.is_file():
                    raise ValueError("incomplete manifest; preserve the run directory") from None
        if json.loads(self.manifest.read_bytes()) != frozen:
            raise ValueError("existing manifest differs from its frozen configuration")

    def begin(self, cell):
        if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", cell):
            raise ValueError("invalid cell identifier")
        result = self.directory / f"{cell}.json"
        if result.exists() or result.with_suffix(".partial").exists():
            return None
        try:
            with result.with_suffix(".started").open("x", encoding="utf-8") as stream:
                stream.write(self.id)
        except FileExistsError:
            return None
        return result
