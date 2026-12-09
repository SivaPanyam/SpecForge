"""Bounded, same-history diagnostics in a separate instrumentation replay."""
from dataclasses import asdict
from unittest.mock import patch

import torch

from benchmarks.long_context.config import digest
from benchmarks.long_context.memory import cache_inventory, compare_tensors
from specforge.kv_cache import CacheTransaction, RequestCache


def parity(reference, candidate, prompt_length):
    matching = next((index for index, (a, b) in enumerate(zip(reference, candidate)) if a != b),
                    min(len(reference), len(candidate)))
    equal = matching == len(reference) == len(candidate)
    return dict(exact=equal, matching_prefix=matching, first_mismatch=None if equal else matching,
                absolute_position=None if equal else prompt_length + matching,
                reference_token=reference[matching] if matching < len(reference) else None,
                candidate_token=candidate[matching] if matching < len(candidate) else None)


def trace(run, prompt_length, row_limit, elements, *, full_logits=False):
    if not 1 <= row_limit <= 128 or not 1 <= elements <= 64:
        raise ValueError("diagnostic bounds exceeded")
    score, close = RequestCache._score, RequestCache.close
    rows, samples, forwards = {}, {}, []
    scores, rollback = {}, []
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
            slices = [pair[0, 0, position, :elements] for keys, values_cache, _ in cache.storage
                      for pair in (keys, values_cache)]
            if full_logits:
                scores[position] = logits[position-start].detach().to("cpu", copy=True)
                samples[position] = torch.stack(slices).cpu()
            else:
                samples[position] = [part.detach().to("cpu", copy=True).contiguous() for part in slices]
        return logits

    def measure(cache):
        nonlocal final
        if cache.storage is not None:
            final = cache_inventory(cache.storage)
        close(cache)

    commit = CacheTransaction.commit

    def commit_observed(transaction, committed, resident):
        cropped = transaction.resident - resident
        commit(transaction, committed, resident)
        if cropped:
            rollback.append(dict(committed=committed, resident=resident, cropped=cropped))

    with (patch.object(RequestCache, "_score", observe), patch.object(RequestCache, "close", measure),
          patch.object(CacheTransaction, "commit", commit_observed)):
        result = run()
    return result.generated_token_ids, dict(rows=rows, samples=samples, forwards=forwards, cache=final, scores=scores, rollback=rollback)


def relative_stats(left, right):
    delta = (left.float() - right.float()).abs()
    peak = delta.amax(dim=-1)
    scale = left.abs().amax(dim=-1).float()
    maximum, baseline, mean, differing = (result.tolist() for result in
                                           (peak, scale, delta.mean(dim=-1), (delta != 0).sum(dim=-1)))
    return [dict(max_abs=a, relative_linf=a/b if b else None, mean_abs=m, differing=d,
                 count=left.shape[-1]) for a,b,m,d in zip(maximum, baseline, mean, differing)]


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
        logit = None
        if position in reference.get("scores", {}) and position in candidate.get("scores", {}):
            spectra = reference["scores"][position], candidate["scores"][position]
            logit = relative_stats(*(value.unsqueeze(0) for value in spectra))[0]
            measures = relative_stats(left, right)
        else:
            measures = [compare_tensors(a, b) for a, b in zip(left, right)]
        layers = [dict(key=measures[i], value=measures[i+1]) for i in range(0, len(measures), 2)]
        paired.append(dict(position=position, per_layer=layers, reference_margin=base["margin"],
                           candidate_margin=row["margin"], logits=logit,
                           top_logits_differ=base["top_ids"] != row["top_ids"]
                           or base["top_logits"] != row["top_logits"]))
    first = next((row["position"] for row in paired if row["top_logits_differ"] or any(
        entry[kind]["differing"] for entry in row["per_layer"] for kind in ("key", "value"))), None)
    first_kv = next((row["position"] for row in paired if any(
        entry[kind]["differing"] for entry in row["per_layer"] for kind in ("key", "value"))), None)
    first_logit = next((row["position"] for row in paired
                        if (row["logits"] or {}).get("differing")), None)
    return dict(rows=paired, history_mismatches_excluded=rejected, first_sampled_difference=first,
                first_sampled_kv_difference=first_kv, first_full_logit_difference=first_logit)
