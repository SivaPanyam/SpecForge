"""Probe CUDA SDPA dispatch with small synthetic Qwen-shaped tensors."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.long_context.config import write_new
from benchmarks.phase3_draft import memory


def probe():
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        return dict(status="cuda_unavailable")
    before = memory(device)
    if before["free_vram_bytes"] < 256 << 20 or before["available_ram_bytes"] < 256 << 20:
        return dict(status="insufficient_memory", before=before)
    variants = {"auto": None, "math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION,
                "flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}
    rows = []
    for width in (1, 5):
        query = torch.ones(1, 14, width, 64, device=device, dtype=torch.float16)
        keys = torch.ones(1, 14, 256 + width, 64, device=device, dtype=torch.float16)
        mask = torch.arange(keys.shape[-2], device=device)[None, :] <= 256 + torch.arange(width, device=device)[:, None]
        for name, kernel in variants.items():
            try:
                context = sdpa_kernel(kernel) if kernel is not None else nullcontext()
                with context, torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    result = torch.nn.functional.scaled_dot_product_attention(
                        query, keys, keys, attn_mask=mask if width > 1 else None)
                    torch.cuda.synchronize()
                ops = sorted(event.key for event in prof.key_averages() if "attention" in event.key)
                rows.append(dict(width=width, requested=name, status="measured", operators=ops,
                                 finite=bool(result.isfinite().all())))
            except RuntimeError as error:
                rows.append(dict(width=width, requested=name, status="unavailable_for_probe", error=str(error)))
    return dict(status="measured", torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), bf16_native=torch.cuda.is_bf16_supported(including_emulation=False),
                before=before, after=memory(device), synthetic=True, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    write_new(parser.parse_args().output, probe())
