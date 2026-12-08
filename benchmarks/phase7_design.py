"""Prepare and validate a frozen, content-addressed Phase 7 experiment."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from specforge.retrieval_index import CorpusDocument, IndexTokenizer, SuffixIndex

BOOKS = {1342: ("Pride and Prejudice", "build"), 84: ("Frankenstein", "calibration"),
         11: ("Alice's Adventures in Wonderland", "validation"),
         1661: ("The Adventures of Sherlock Holmes", "test"), 345: ("Dracula", "test")}
PRIMARY = ("B0", "B7", "B10", "B11")
ALL = ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10", "B11", "B12")
CASES = (
    ("holmes-short", 1661, "continuation", 32, 16, 500, "external", ALL),
    ("dracula-medium", 345, "continuation", 128, 32, 1000, "external", (*PRIMARY, "B3", "B12")),
    ("holmes-long", 1661, "continuation", 512, 64, 3000, "external", PRIMARY),
    ("dracula-long", 345, "continuation", 1024, 128, 5000, "external", PRIMARY),
    ("code", "code", "code", 32, 16, 0, "high", ALL),
    ("math", "math", "mathematics", 128, 32, 0, "external", PRIMARY),
    ("repetition", "repetition", "patterned", 512, 16, 0, "high", (*PRIMARY, "B14")),
    ("low-overlap", "low-overlap", "technical", 1024, 16, 0, "low", (*PRIMARY, "B14")),
)
FIXTURES = {
    "code": ("# Add two signed integers without side effects and always return the resulting value.\n"
             "def add(left: int, right: int) -> int:\n    return"),
    "math": ("A recurrence relates each term to earlier terms. For a sequence of natural numbers, "
             "derive its closed form and check boundary conditions. " * 8),
    "repetition": "red blue green red blue green red blue green " * 100,
    "low-overlap": ("A precision accelerometer measures displacement in a suspended proof mass. "
                    "The readout filters common-mode drift and reports a calibrated residual. " * 80),
}
CONTROL_TEXT = ("An arithmetic helper returns one value.\ndef add(left: int, right: int) -> int:\n"
                "    return left + right\nThe helper does not mutate its arguments.")
METHODS = {
    "B0": "cached", **{f"B{i}": f"neural-{n}" for i, n in enumerate((1, 2, 4, 8), 1)},
    **{f"B{i}": f"linear-{n}" for i, n in enumerate((1, 2, 4, 8), 5)},
    "B9": "tree-reference-4", "B10": "adaptive", "B11": "adaptive-no-hysteresis",
    "B12": "adaptive-no-soft-cap", "B13": "adaptive-validation-tuned",
    "B14": "prompt-only-linear-4",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode()


def write_new(path, value):
    with Path(path).open("xb") as file:
        file.write(json_bytes(value))


def book_body(data):
    text = data.decode("utf-8-sig")
    start = re.search(r"^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", text, re.M)
    end = re.search(r"^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", text, re.M)
    if not start or not end or start.end() >= end.start():
        raise ValueError("Project Gutenberg text is missing expected content boundaries")
    return text[start.end():end.start()].strip()


def build_manifest(source_dir, output, model):
    from transformers import AutoConfig, AutoTokenizer
    from benchmarks.phase5_retrieval import DRAFT_REVISION, TARGET_REVISION

    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("experiment already prepared")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    width = AutoConfig.from_pretrained(model, local_files_only=True).get_text_config().vocab_size
    tokenizer.model_max_length = 10**12  # Dataset tokenization precedes fixed-window slicing.
    adapter = IndexTokenizer(tokenizer, TARGET_REVISION, width)
    sources, texts, tokenized = {}, {}, {}
    all_hashes = set()
    for number, (title, split) in BOOKS.items():
        data = (source_dir / f"{number}.txt").read_bytes()
        revision = digest(data)
        if revision in all_hashes:
            raise ValueError("duplicate source edition across splits")
        all_hashes.add(revision)
        key = str(number)
        texts[key] = book_body(data)
        sources[key] = dict(dataset="Project Gutenberg", title=title, split=split, revision=revision,
                            license="Public domain in the USA; Project Gutenberg terms apply",
                            url=f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt",
                            bytes=len(data))
    for name, text in FIXTURES.items():
        texts[name] = text
        sources[name] = dict(dataset="SpecForge controlled fixtures", title=name, split="test",
                             revision=digest(text.encode()), license="MIT")
    for name, text in texts.items():
        if sources[name]["split"] != "build":
            tokenized[name] = tokenizer.encode(text, add_special_tokens=False)
    prompts, cases = {}, []
    for name, source, category, length, budget, offset, condition, arms in CASES:
        source = str(source)
        ids = tokenized[source][-length:] if name == "code" else tokenized[source][offset:offset + length]
        if len(ids) != length:
            raise ValueError(f"prompt {name} has {len(ids)} tokens, expected {length}")
        prompts[name] = ids
        cases.append(dict(id=name, source=source, split="test", category=category, context=length,
                          budget=budget, offset=offset, condition=condition, arms=arms, eos=False,
                          hash=digest(json_bytes(ids)), inclusion="predeclared stratified test"))
    for name, source, length in (("cal-short", "84", 32), ("cal-long", "84", 512), ("validation", "11", 128)):
        ids = tokenized[source][600:600 + length]
        assert len(ids) == length
        prompts[name] = ids
        cases.append(dict(id=name, source=source, split=sources[source]["split"], category="continuation",
                          context=length, budget=8, offset=600, condition="external", arms=(), eos=False,
                          hash=digest(json_bytes(ids)), inclusion="predeclared non-test split"))
    for case in tuple(cases):
        if case["id"] in ("holmes-short", "code"):
            name = case["id"] + "-eos"
            prompts[name] = prompts[case["id"]]
            cases.append(dict(case, id=name, arms=("B0", "B7", "B10"), eos=True))

    def row(key, text, suffix=""):
        source = sources[key]
        split = "validation" if source["split"] in ("calibration", "validation") else source["split"]
        return CorpusDocument(key + suffix, source.get("url", source["dataset"]), source["revision"],
                              source["license"], split, text)

    # Held-out text consists of evaluated excerpts and following source tokens, never model completions.
    held = []
    for case in cases:
        if case["eos"]:
            continue
        source = case["source"]
        offset = case["offset"]
        ids = tokenized[source][offset:offset + case["context"] + case["budget"]]
        if case["id"] == "code":
            ids = tokenized[source]
        held.append(row(source, tokenizer.decode(ids), "-" + case["id"]))
    words = texts["1342"].split()[:6000]
    train = [row("1342", " ".join(words[i:i + 1000]), f"-{i}") for i in range(0, len(words), 1000)]
    license_name = "MIT"
    high = [
        CorpusDocument("high-code", "benchmarks/phase7_design.py", digest(CONTROL_TEXT.encode()),
                       license_name, "build", CONTROL_TEXT),
        CorpusDocument("high-pattern", "benchmarks/phase7_design.py", "v1", license_name, "build",
                       "red blue green " * 12 + "red blue green yellow purple orange"),
    ]
    low = [CorpusDocument("low-symbols", "benchmarks/phase7_design.py", "v1", license_name,
                          "build", "ΩЖλѬζֆ" * 30)]
    indexes = {}
    for name, build in (("external", train), ("high", high), ("low", low)):
        index = SuffixIndex.build(adapter, [*build, *held], kind="external" if name == "external" else "synthetic")
        target_path = output / f"{name}.sfi"
        index.save(target_path)
        indexes[name] = dict(file=target_path.name, hash=digest(target_path.read_bytes()), metadata=index.manifest())
    for case in cases:
        if "B14" in case["arms"]:
            name = "prompt-" + case["id"]
            text = tokenizer.decode(prompts[case["id"]], clean_up_tokenization_spaces=False)
            index = SuffixIndex.build(adapter, [CorpusDocument(name, "request prefix", case["hash"], "MIT",
                                                               "build", text)])
            target_path = output / f"{name}.sfi"
            index.save(target_path)
            indexes[name] = dict(file=target_path.name, hash=digest(target_path.read_bytes()), metadata=index.manifest())
    write_new(output / "prompts.json", prompts)
    manifest = dict(
        version=1, frozen_utc=datetime.now(timezone.utc).isoformat(), target=TARGET_REVISION, draft=DRAFT_REVISION,
        environment=dict(device="NVIDIA GeForce RTX 2050", dtype="float16", python="3.12.10",
                         torch="2.11.0+cu128", transformers="5.6.2", cpu_threads=4),
        sources=sources, indexes=indexes, cases=cases, methods=METHODS, repetitions=5, warmups=1,
        order_seed=701, bootstrap_seed=702, resamples=5000, cluster="source",
        limits=dict(max_gpu_hours=2, estimated_target_positions=90000, estimated_target_forwards=18000,
                    estimated_draft_forwards=4000, expected_runtime_minutes=55, estimated_disk_mib=64,
                    reserve_mib=256, hard_peak_allocated_limit_mib=3072),
        primary=dict(arms=PRIMARY[1:], endpoint="median paired B0 seconds / arm seconds", null=1.0,
                     interval="95% marginal source-cluster percentile bootstrap",
                     hypotheses={"B7": "benefit varies with agreement; median ratio may exceed 1",
                                 "B10": "short budgets and entry cost may leave median ratio at or below 1",
                                 "B11": "removing hysteresis may improve short-request latency"}),
        exclusions="Reject parity, budget, nonfinite timing, and allocation ceiling failures from speedup only. Retain raw failures.",
        oracle="Fastest measured B0/B7 per same prompt and repetition across the whole primary stratum",
        sensitivity="Other fixed arms and EOS runs are exploratory; intervals are marginal and unadjusted.",
        unrun=["B13 validation-tuned variant", "context/transition/acceptance/telemetry policy ablations",
               "small versus larger matched-corpus index", "summarization benchmark and external code/math dataset"],
    )
    validate_manifest(manifest, prompts)
    write_new(output / "manifest.json", manifest)
    print(digest((output / "manifest.json").read_bytes()), flush=True)


def validate_manifest(manifest, prompts):
    if manifest["version"] != 1 or not isinstance(manifest["repetitions"], int) or manifest["repetitions"] < 1:
        raise ValueError("unsupported experiment design")
    ids = [case["id"] for case in manifest["cases"]]
    if len(set(ids)) != len(ids) or set(ids) != set(prompts):
        raise ValueError("duplicate or missing prompt ID")
    distinct = set()
    for case in manifest["cases"]:
        ids = prompts[case["id"]]
        if type(case["budget"]) is not int or case["budget"] < 1 or type(case["eos"]) is not bool:
            raise ValueError("invalid output budget or EOS policy")
        if (case["split"] != manifest["sources"][case["source"]]["split"] or len(ids) != case["context"] or
                any(type(token) is not int or token < 0 for token in ids) or digest(json_bytes(ids)) != case["hash"]):
            raise ValueError("prompt provenance or token content mismatch")
        if case["hash"] in distinct and not case["eos"]:
            raise ValueError("duplicate prompt content")
        distinct.add(case["hash"])
        if (len(case["arms"]) != len(set(case["arms"])) or
                any(arm not in manifest["methods"] for arm in case["arms"]) or
                (case["split"] == "test" and "B0" not in case["arms"])):
            raise ValueError("invalid experiment arm matrix")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("data/phase7"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("models/tokenizers/SmolLM2-360M"))
    a = p.parse_args()
    build_manifest(a.source, a.output, a.model)
