"""Bounded, same-history diagnostics in a separate instrumentation replay."""
from dataclasses import asdict
from unittest.mock import patch

import torch

from benchmarks.long_context.config import digest
from benchmarks.long_context.memory import cache_inventory, compare_tensors
from specforge.kv_cache import RequestCache


def parity(reference, candidate, prompt_length):
    matching = next((index for index, (a, b) in enumerate(zip(reference, candidate)) if a != b),
                    min(len(reference), len(candidate)))
    equal = matching == len(reference) == len(candidate)
    return dict(exact=equal, matching_prefix=matching, first_mismatch=None if equal else matching,
                absolute_position=None if equal else prompt_length + matching,
                reference_token=reference[matching] if matching < len(reference) else None,
                candidate_token=candidate[matching] if matching < len(candidate) else None)


def trace(run, prompt_length, row_limit, elements):
    if not 1 <= row_limit <= 128 or not 1 <= elements <= 64:
        raise ValueError("diagnostic bounds exceeded")
    score, close = RequestCache._score, RequestCache.close
    rows, samples, forwards = {}, {}, []
    history = []
    final = None

    def observe(cache, ids, mask, start):
        logits = score(cache, ids, mask, start)
        end = start + ids.shape[-1]
        if start > len(history):
            raise ValueError("diagnostic history lost its prefix")
        del history[start:]
        history.extend(ids[0].tolist())
        forwards.append(dict(start=start, stop=end, width=end-start, cursor=asdict(cache.position),
                             pending_token=history[start] if cache.position.pending else None,
                             position_ids=[start, end-1], attention_shape=list(mask.shape),
                             mask_all_ones=bool(mask.all().item())))
        for position in range(max(start, prompt_length - 1), end):
            if position >= prompt_length - 1 + row_limit:
                break
            if position in rows:
                # A rejected provisional row can be rescored under the eventual committed history.
                del rows[position], samples[position]
            values, top = torch.topk(logits[position - start].float(), 2)
            rows[position] = dict(history=digest(history[:position+1]), width=end-start,
                                  top_ids=top.tolist(), top_logits=values.tolist(),
                                  margin=float(values[0]-values[1]))
            samples[position] = [
                pair[0, 0, position, :elements].detach().to("cpu", copy=True).contiguous()
                for keys, values_cache, _ in cache.storage for pair in (keys, values_cache)
            ]
        return logits

    def measure(cache):
        nonlocal final
        if cache.storage is not None:
            final = cache_inventory(cache.storage)
        close(cache)

    with patch.object(RequestCache, "_score", observe), patch.object(RequestCache, "close", measure):
        result = run()
    return result.generated_token_ids, dict(rows=rows, samples=samples, forwards=forwards, cache=final)


def aligned(reference, candidate):
    paired, rejected = [], 0
    for position, row in sorted(candidate["rows"].items()):
        base = reference["rows"].get(position)
        if base is None:
            continue
        if base["history"] != row["history"]:
            rejected += 1
            continue
        left, right = reference["samples"][position], candidate["samples"][position]
        if len(left) != len(right):
            raise ValueError("cache layer count differs")
        layers = [
            dict(key=compare_tensors(left[i], right[i]), value=compare_tensors(left[i+1], right[i+1]))
            for i in range(0, len(left), 2)
        ]
        paired.append(dict(position=position, per_layer=layers, reference_margin=base["margin"],
                           candidate_margin=row["margin"],
                           top_logits_differ=base["top_ids"] != row["top_ids"]
                           or base["top_logits"] != row["top_logits"]))
    first = next((row["position"] for row in paired if row["top_logits_differ"] or any(
        entry[kind]["differing"] for entry in row["per_layer"] for kind in ("key", "value"))), None)
    return dict(rows=paired, history_mismatches_excluded=rejected, first_sampled_difference=first)
