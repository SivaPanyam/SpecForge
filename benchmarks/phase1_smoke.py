"""Opt-in, local-only SmolLM2 validation and preliminary baseline measurements."""

import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from time import perf_counter
import tomllib

import psutil
import torch
from transformers import AutoTokenizer

from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.model import ModelConfig, load_model

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024**2


def check_tokenizers(target_path: Path, draft_path: Path) -> None:
    target, draft = (AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
                     for path in (target_path, draft_path))
    assert target.get_vocab() == draft.get_vocab()
    assert target.special_tokens_map == draft.special_tokens_map
    assert (target.bos_token_id, target.eos_token_id) == (draft.bos_token_id, draft.eos_token_id)
    examples = ["  café 👩‍💻\t", "தமிழ் 中文", "x = 1\n    print(x)", "a<|endoftext|>b"]
    for sample in examples:
        ids = target.encode(sample)
        assert ids == draft.encode(sample)
        assert target.decode(ids, clean_up_tokenization_spaces=False) == sample
        assert draft.decode(ids, clean_up_tokenization_spaces=False) == sample
    for path, tokenizer in ((target_path, target), (draft_path, draft)):
        model_config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        assert max(tokenizer.get_vocab().values()) < model_config["vocab_size"]
        assert model_config["bos_token_id"] == tokenizer.bos_token_id
        assert model_config["eos_token_id"] == tokenizer.eos_token_id
    print(f"Tokenizer parity passed for full vocabulary ({len(target)} IDs), specials, and four round trips.")


def preflight(checkpoint: Path, device: torch.device, dtype: str) -> dict:
    weights = (checkpoint / "model.safetensors").stat().st_size
    if weights != 723674912:
        raise ValueError(f"unexpected pinned SmolLM2-360M file size: {weights}")
    with (checkpoint / "model.safetensors").open("rb") as checkpoint_file:
        digest = file_digest(checkpoint_file, "sha256").hexdigest()
    if digest != "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f":
        raise ValueError("local target weights do not match the pinned checkpoint SHA-256")
    ram = psutil.virtual_memory().available
    disk = shutil.disk_usage(checkpoint).free
    vram = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else None
    memory = {"ram_available_bytes": ram, "disk_free_bytes": disk, "vram_available_bytes": vram}
    print(f"Resource preflight: {memory}", flush=True)
    model_bytes = weights * (2 if dtype == "float32" else 1)
    # One resident model plus headroom for this short single-request smoke run.
    if ram < model_bytes + 512 * MIB or disk < 512 * MIB:
        raise RuntimeError("insufficient RAM or disk headroom for this model load")
    if vram is not None and vram < model_bytes + 512 * MIB:
        raise RuntimeError("insufficient GPU headroom for this model load")
    return memory


def collect(checkpoint: Path, device: torch.device, dtype: str, prompt: str, revision: str) -> dict:
    process = psutil.Process()
    cuda = device.type == "cuda"
    memory = preflight(checkpoint, device, dtype)
    start = perf_counter()
    adapter = load_model(ModelConfig(str(checkpoint), revision, str(device), dtype, offline=True))
    if cuda:
        torch.cuda.synchronize(device)
    load_time = perf_counter() - start
    engine = AutoregressiveEngine(adapter)
    runs = []

    for budget in (8, 16, 32):
        cfg = GenerationConfig(max_new_tokens=budget)
        calls = 0

        def count_forward(_module, _args, kwargs):
            nonlocal calls
            assert kwargs["use_cache"] is False
            calls += 1

        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        with adapter.model.register_forward_pre_hook(count_forward, with_kwargs=True):
            result = engine.generate(prompt, cfg)
        if cuda:
            torch.cuda.synchronize(device)
        assert calls == result.generated_token_count
        working_set = process.memory_info()
        runs.append({
            "configuration": asdict(cfg), "input_tokens": result.input_token_count,
            "generated_tokens": result.generated_token_count, "generation_seconds": result.duration_seconds,
            "tokens_per_second": result.generated_token_count / result.duration_seconds,
            "forward_passes": calls, "termination": result.termination,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
            "process_rss_after_generation_bytes": working_set.rss,
            "process_peak_rss_bytes": getattr(working_set, "peak_wset", None),
        })

        ids = torch.tensor([result.input_token_ids], device=device)
        with torch.inference_mode():
            reference = adapter.model.generate(
                ids, attention_mask=torch.ones_like(ids), max_new_tokens=budget,
                do_sample=False, use_cache=False, eos_token_id=list(adapter.metadata.eos_token_ids),
                pad_token_id=adapter.metadata.eos_token_ids[0],
            )
        assert tuple(reference[0, ids.shape[1]:].tolist()) == result.generated_token_ids
        events = list(engine.stream(prompt, cfg))
        assert events[-1].final.generated_token_ids == result.generated_token_ids
        assert "".join(event.text_delta for event in events) == result.text

    stochastic = GenerationConfig(do_sample=True, seed=42, top_k=20, top_p=.9, max_new_tokens=8)
    assert engine.generate(prompt, stochastic).generated_token_ids == engine.generate(prompt, stochastic).generated_token_ids
    metadata = asdict(adapter.metadata)
    metadata["identifier"] = "HuggingFaceTB/SmolLM2-360M"
    return {
        "kind": "preliminary uncached smoke", "model": metadata, "torch": torch.__version__,
        "threads": torch.get_num_threads(), "prompt": prompt, "resources_before_load": memory,
        "model_load_seconds": load_time, "runs": runs, "greedy_reference_equal": True,
        "streaming_equal": True, "same_seed_equal": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--draft-tokenizer", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (args.device or args.draft_tokenizer):
        parser.error("provide --device or --draft-tokenizer")
    if args.device and args.output is None:
        parser.error("--device requires --output")
    if args.draft_tokenizer:
        check_tokenizers(args.target, args.draft_tokenizer)
    if args.device:
        with (ROOT / "configs" / "phase0.toml").open("rb") as file:
            revision = tomllib.load(file)["models"]["target_revision"]
        torch.set_num_threads(2)
        result = collect(args.target, torch.device(args.device), args.dtype,
                         "Speculative decoding accelerates language models by", revision)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
