"""Optional small cross-model controls and bounded projection dispatch probe."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from benchmarks.long_context.config import digest
from benchmarks.long_context.memory import feasibility
from benchmarks.phase10_3 import RESERVE, checkpoint_state
from benchmarks.phase10_3_divergence import PIN, difference, sources
from benchmarks.phase10_3_final import record, run_cell
from benchmarks.phase3_draft import PINS, load_stage, memory, verify_checkpoint
from specforge.retrieval_index import identity

MODELS = {
    "draft": ("SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "target": ("SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
}
ARMS = ("cached", "canonical_adaptive", "experimental_mixed_width")


def smol(root, output, role):
    name, revision = MODELS[role]
    checkpoint = root / name
    verify_checkpoint(checkpoint, role)
    weight, checksum = PINS[role]
    config = SimpleNamespace(**json.loads((checkpoint / "config.json").read_bytes()))
    device = torch.device("cuda")
    before = memory(device)
    gate = feasibility(config.max_position_embeddings, 1, 1,
                       {"host": (before["available_ram_bytes"], 2 * weight),
                        "device": (before["free_vram_bytes"], weight)}, RESERVE)
    record(output, f"smol-{role}-admission", lambda: dict(gate=gate, before=before, revision=revision,
                                                         weights_sha256=checksum))
    if gate != "feasible_estimate":
        return
    target, loading = load_stage(checkpoint, revision, device, "float16", RESERVE, weight)
    if target.model.config._attn_implementation != "sdpa":
        raise ValueError("unexpected attention backend")
    fixtures = {source: (target.tokenizer.encode(data.decode(), add_special_tokens=False, verbose=False)[:256],
                         sha256(data).hexdigest()) for source, data, *_ in sources()}
    record(output, f"smol-{role}-inputs", lambda: dict(loading=loading, tokenizer=identity(target),
           sources={source: dict(prefix=digest(ids), sha256=h) for source, (ids, h) in fixtures.items()}))
    for name, (tokens, _) in fixtures.items():
        record(output, f"smol-{role}-{name}", lambda: run_cell(target, tokens, 32, ARMS, diagnostic=True))


@torch.inference_mode()
def projection_probe(checkpoint):
    pin = json.loads(PIN.read_bytes())
    checkpoint_info = checkpoint_state(checkpoint, pin, True)
    available = memory(torch.device("cuda"))
    if not checkpoint_info["complete"] or min(available["available_ram_bytes"],
                                             available["free_vram_bytes"]) < RESERVE + (16 << 20):
        return dict(status="rejected", available=available, checkpoint=checkpoint_info)
    prefix = "model.layers.0.self_attn.q_proj"
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as weights:
        weight = weights.get_tensor(prefix+".weight").to("cuda", torch.float16)
        bias = weights.get_tensor(prefix+".bias").to("cuda", torch.float16)
    base = torch.randn((1, 5, weight.shape[1]), generator=torch.Generator().manual_seed(731)).to("cuda", torch.float16)
    rows, outputs = [], []
    for width in (1, 5):
        x = base[:, :width, :]
        torch.nn.functional.linear(x, weight, bias)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            values = torch.nn.functional.linear(x, weight, bias)
            torch.cuda.synchronize()
        outputs.append(values[:, 0].cpu())
        rows.append(dict(width=width, shape=list(x.shape), stride=list(x.stride()), contiguous=x.is_contiguous(),
                         dtype=str(x.dtype), operators=sorted({event.name for event in prof.events()
                                                              if event.name.startswith("aten::")}),
                         cuda_events=sorted({event.name for event in prof.events()
                                             if str(event.device_type).endswith(".CUDA")})))
    return dict(status="measured", available=available, checkpoint=checkpoint_info, weight_shape=list(weight.shape),
                fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                rows=rows, first_row=difference(*outputs), activation="deterministic synthetic")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role", choices=tuple(MODELS))
    parser.add_argument("--skip-operator", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for role in (args.role,) if args.role else MODELS:
        try:
            smol(args.models, args.output, role)
        except (RuntimeError, ValueError, OSError) as error:
            record(args.output, f"smol-{role}-error", lambda: dict(status="failed", error=str(error)))
        torch.cuda.empty_cache()
    if not args.skip_operator:
        try:
            record(args.output, "operator-probe", lambda: projection_probe(args.qwen))
        except (RuntimeError, ValueError, OSError) as error:
            record(args.output, "operator-probe-failure", lambda: dict(status="failed", error=str(error)))
