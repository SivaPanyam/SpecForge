"""Model geometry, physical storage accounting, and admission estimates."""
from collections import defaultdict
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Layer:
    heads: int
    dimension: int
    window: int | None = None

    def __post_init__(self):
        if min(self.heads, self.dimension) < 1 or (self.window is not None and self.window < 1):
            raise ValueError("invalid KV geometry")


def geometry(config):
    heads = config.num_attention_heads
    kv = getattr(config, "num_key_value_heads", None) or heads
    dim = getattr(config, "head_dim", None)
    if min(heads, kv, config.num_hidden_layers) < 1 or heads % kv:
        raise ValueError("invalid attention geometry")
    if dim is None:
        if config.hidden_size % heads:
            raise ValueError("invalid hidden size")
        dim = config.hidden_size // heads
    window = getattr(config, "sliding_window", None) if getattr(config, "use_sliding_window", True) else None
    kinds = getattr(config, "layer_types", None)
    if kinds is None:
        kinds = ["sliding_attention" if window else "full_attention"] * config.num_hidden_layers
    if len(kinds) != config.num_hidden_layers:
        raise ValueError("invalid layer count")
    result = []
    for kind in kinds:
        if kind in ("sliding_attention", "sliding") and window:
            result.append(Layer(kv, dim, window))
        elif kind in ("full_attention", "full"):
            result.append(Layer(kv, dim))
        else:
            raise ValueError(f"unsupported KV geometry: {kind}")
    return tuple(result)


def payload(layers, positions, *, batch=1, itemsize=2):
    if positions < 0 or min(batch, itemsize) < 1 or not layers:
        raise ValueError("invalid KV payload dimensions")
    return sum(2 * batch * layer.heads * layer.dimension * itemsize
               * min(positions, layer.window or positions) for layer in layers)


def crossover(weight_bytes, bytes_per_position):
    if weight_bytes < 0 or bytes_per_position < 1:
        raise ValueError("invalid crossover inputs")
    return weight_bytes // bytes_per_position + 1


def inventory(groups):
    seen = set()
    totals = defaultdict(lambda: {"logical": 0, "storage": 0})
    layers = []
    for group in groups:
        row = []
        for tensor in group:
            if tensor is None:
                continue
            device = str(tensor.device)
            storage = tensor.untyped_storage()
            key = (device, storage.data_ptr())
            unique = storage.nbytes() if key not in seen else 0
            seen.add(key)
            totals[device]["logical"] += tensor.nbytes
            totals[device]["storage"] += unique
            row.append(dict(device=device, dtype=str(tensor.dtype), shape=list(tensor.shape),
                            logical=tensor.nbytes, capacity=storage.nbytes(), unique=unique))
        layers.append(row)
    return dict(devices=dict(totals), layers=layers)


def cache_inventory(storage):
    result = inventory((k, v) for k, v, _ in storage)
    result["positions"] = [int(storage.get_seq_length(i)) for i in range(len(result["layers"]))]
    result["offloaded_bytes"] = 0
    return result


def feasibility(limit, prompt, budget, domains, reserve, *, alternative=None):
    if min(limit, prompt, budget) < 1 or reserve < 0:
        raise ValueError("invalid capacity")
    if prompt + budget > limit:
        return "unsupported_context"
    if any(need < 0 or (free is not None and free < 0) for free, need in domains.values()):
        raise ValueError("invalid memory budget")
    if any(free is not None and need + reserve > free for free, need in domains.values()):
        if alternative in ("requires_offloading", "requires_quantization"):
            return alternative
        return "insufficient_memory"
    return "unknown_feasibility" if not domains or any(free is None for free, _ in domains.values()) else "feasible_estimate"


def compare_tensors(left, right, *, chunk=4096, cap=None):
    if (left.shape != right.shape or left.device != right.device or chunk < 1
            or not left.is_contiguous() or not right.is_contiguous()
            or (cap is not None and cap < 1)):
        raise ValueError("unaligned tensor samples")
    a, b = left.view(-1), right.view(-1)
    count = min(len(a), cap) if cap is not None else len(a)
    maximum = total = different = 0
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        delta = (a[start:end].double() - b[start:end].double()).abs()
        if not torch.isfinite(delta).all():
            raise ValueError("nonfinite diagnostic difference")
        maximum = max(maximum, delta.max().item())
        total += delta.sum().item()
        different += (delta != 0).sum().item()
    return dict(max_abs=maximum, mean_abs=total / count if count else None, differing=different, count=count)
