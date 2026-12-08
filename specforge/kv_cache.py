"""Request-owned full-attention KV state backed by Transformers DynamicCache."""

from dataclasses import dataclass
from typing import Sequence

import psutil
import torch
from torch import Tensor
from transformers import DynamicCache, PreTrainedModel


def kv_bytes(model: PreTrainedModel, length: int, batch_size: int = 1) -> int:
    """Theoretical key/value tensor payload at model precision."""
    config = model.config.get_text_config()
    heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    dimension = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 2 * config.num_hidden_layers * heads * dimension * length * batch_size * model.dtype.itemsize


def require_headroom(model: PreTrainedModel, estimated_bytes: int, reserve_bytes: int) -> None:
    available = (torch.cuda.mem_get_info(model.device)[0] if model.device.type == "cuda"
                 else psutil.virtual_memory().available)
    if estimated_bytes + reserve_bytes > available:
        raise RuntimeError(
            f"insufficient {model.device} memory: need {estimated_bytes + reserve_bytes:,} bytes "
            f"including reserve, have {available:,}; reduce prompt or output length"
        )


@dataclass(frozen=True)
class CachePosition:
    committed: int
    resident: int

    @property
    def pending(self) -> int:
        return self.committed - self.resident

    @property
    def next_position(self) -> int:
        return self.resident


class RequestCache:
    """Own KV storage and the cursor that separates emitted from forwarded tokens."""

    def __init__(self, model: PreTrainedModel, context: int, prompt_length: int):
        self.model = model
        self.context = context
        self.position = CachePosition(prompt_length, 0)
        config = model.config.get_text_config()
        self.layer_count = config.num_hidden_layers
        layer_types = getattr(config, "layer_types", None) or ()
        if any(kind not in ("full_attention", "full") for kind in layer_types):
            raise ValueError("cached generation requires full-attention layers")
        if getattr(config, "sliding_window", None) and getattr(config, "use_sliding_window", True):
            raise ValueError("cached generation requires full-attention layers")
        self.storage: DynamicCache | None = DynamicCache()
        self._in_transaction = False

    def __enter__(self) -> "RequestCache":
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()

    def close(self) -> None:
        # Drop ownership without zeroing or reallocating device tensors.
        self.storage = None

    def payload_bytes(self) -> int:
        if self.storage is None:
            raise RuntimeError("cache is closed")
        return sum(keys.nbytes + values.nbytes for keys, values, _ in self.storage)

    def forward(self, ids: Tensor, attention_mask: Tensor) -> Tensor:
        storage = self.storage
        if storage is None or self._in_transaction:
            raise RuntimeError("cache is closed or in a transaction")
        start = self.position.resident
        end = self.position.committed
        expected = end if start == 0 else 1
        if (self.position.pending != expected or expected < 1 or end > self.context
                or ids.shape != (1, expected) or attention_mask.shape != (1, end)):
            raise RuntimeError("cache input does not match the pending prefix or context")
        logits = self._score(ids, attention_mask, start)
        self.position = CachePosition(end, end)
        return logits[-1]

    def _score(self, ids: Tensor, attention_mask: Tensor, start: int) -> Tensor:
        storage = self.storage
        if storage is None:
            raise RuntimeError("cache is closed")
        end = start + ids.shape[1]
        absolute = torch.arange(start, end, device=ids.device).unsqueeze(0)
        output = self.model(
            input_ids=ids, attention_mask=attention_mask, position_ids=absolute,
            past_key_values=storage, use_cache=True,
        )
        if output.past_key_values is not storage:
            raise RuntimeError("model did not update the request-owned DynamicCache")
        if any(storage.get_seq_length(layer) != end for layer in range(self.layer_count)):
            raise RuntimeError("cache layer length diverged from the forwarded prefix")
        return output.logits[0]

    def commit_token(self) -> None:
        if (self.storage is None or self._in_transaction or self.position.pending
                or self.position.committed >= self.context):
            raise RuntimeError("cannot commit a token at the current cache position")
        self.position = CachePosition(self.position.committed + 1, self.position.resident)

    def transaction(self) -> "CacheTransaction":
        return CacheTransaction(self)


class CacheTransaction:
    """Use DynamicCache.crop to publish an accepted prefix or restore the boundary."""

    def __init__(self, cache: RequestCache):
        self.cache = cache
        self.mark = cache.position
        self.resident = self.mark.resident
        self._active = False
        self._committed = False

    def __enter__(self) -> "CacheTransaction":
        if self.cache.storage is None or self.cache._in_transaction or self.cache.position != self.mark:
            raise RuntimeError("cache transaction requires the original open boundary")
        self.cache._in_transaction = self._active = True
        return self

    def append(self, tokens: Sequence[int]) -> Tensor:
        end = self.resident + len(tokens)
        if not self._active or self._committed or not tokens or end > self.cache.context:
            raise RuntimeError("invalid provisional cache append")
        ids = torch.tensor([tuple(tokens)], dtype=torch.long, device=self.cache.model.device)
        mask = torch.ones((1, end), dtype=torch.long, device=ids.device)
        logits = self.cache._score(ids, mask, self.resident)
        self.resident = end
        return logits

    def _crop(self, length: int) -> None:
        storage = self.cache.storage
        if storage is None:
            raise RuntimeError("cache is closed")
        storage.crop(length)
        if any(storage.get_seq_length(layer) != length for layer in range(self.cache.layer_count)):
            raise RuntimeError("cache rollback did not restore the intended layer lengths")

    def commit(self, committed: int, resident: int) -> None:
        if (not self._active or self._committed or not self.mark.resident <= resident <= self.resident
                or not max(resident, self.mark.committed) <= committed <= self.cache.context):
            raise RuntimeError("invalid committed cache boundary")
        if resident < self.resident:
            self._crop(resident)
        self.cache.position = CachePosition(committed, resident)
        self._committed = True

    def __exit__(self, exc_type: type | None, *_exception: object) -> None:
        try:
            if exc_type is not None or not self._committed:
                self._crop(self.mark.resident)
                self.cache.position = self.mark
        except Exception:
            self.cache.close()
            raise
        finally:
            self.cache._in_transaction = self._active = False
