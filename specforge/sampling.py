"""Sampling over the target model's logit vocabulary."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class SamplingConfig:
    do_sample: bool = False
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k < 1):
            raise ValueError("top_k must be a positive integer or None")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**64):
            raise ValueError("seed must be an integer in [0, 2**64)")

    @property
    def stochastic(self) -> bool:
        return self.do_sample and self.temperature > 0


def random_generator(device: torch.device, seed: int | None) -> torch.Generator:
    generator = torch.Generator(device=device)
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return generator


def probabilities(logits: Tensor, config: SamplingConfig) -> Tensor:
    """Return a normalized law after temperature, top-k, then top-p."""
    if logits.ndim != 1 or logits.numel() == 0 or not logits.is_floating_point():
        raise ValueError("logits must be a nonempty floating-point vector")
    if config.top_k is not None and config.top_k > logits.numel():
        raise ValueError("top_k exceeds the model vocabulary")
    values = logits if logits.dtype == torch.float64 else logits.float()
    maximum = values.max()
    if not torch.isfinite(maximum).item():
        raise ValueError("logits contain NaN, positive infinity, or are fully masked")
    if not config.stochastic:
        return torch.zeros_like(values).scatter_(0, values.argmax().view(1), 1)

    limits = torch.finfo(values.dtype)
    if not limits.tiny <= config.temperature <= limits.max:
        values = values.double()
        maximum = maximum.double()
    if config.temperature > 1:
        values = values / config.temperature - maximum / config.temperature
    else:
        values = (values - maximum) / config.temperature
    if config.top_k is None and config.top_p == 1:
        return values.softmax(0)

    order = torch.argsort(values, descending=True, stable=True)
    sorted_values = values[order]
    if config.top_k is not None:
        order = order[:config.top_k]
        sorted_values = sorted_values[:config.top_k]
    weights = sorted_values.softmax(0)
    if config.top_p < 1:
        cumulative = weights.cumsum(0)
        remove = torch.cat((torch.zeros_like(cumulative[:1], dtype=torch.bool),
                            cumulative[:-1] >= config.top_p))
        weights = weights.masked_fill(remove, 0)
        weights = weights / weights.sum()
    return torch.zeros_like(values).scatter_(0, order, weights)


def select_token(distribution: Tensor, config: SamplingConfig, generator: torch.Generator | None) -> Tensor:
    if config.stochastic:
        if generator is None:
            raise ValueError("stochastic sampling requires a request generator")
        return torch.multinomial(distribution, 1, generator=generator)
    return distribution.argmax().view(1)
