"""Local Hugging Face model and tokenizer adapter."""

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Literal, Sequence

import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

log = logging.getLogger(__name__)
Dtype = Literal["auto", "float32", "float16", "bfloat16"]
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


class ModelLoadError(RuntimeError):
    def __init__(self, stage: str, identifier: str, detail: str):
        self.stage = stage
        self.identifier = identifier
        super().__init__(f"{stage} failed for {identifier}: {detail}")


@dataclass(frozen=True)
class ModelConfig:
    identifier: str
    revision: str | None = None
    device: str = "auto"
    dtype: Dtype = "auto"
    offline: bool = False


@dataclass(frozen=True)
class ModelMetadata:
    identifier: str
    revision: str | None
    device: str
    dtype: str
    context_window: int
    vocabulary_size: int
    tokenizer_size: int
    bos_token_id: int | None
    eos_token_ids: tuple[int, ...]


class ModelAdapter:
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase,
                 identifier: str, revision: str | None = None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = model.device
        context = model.config.max_position_embeddings
        if not isinstance(context, int) or context < 1:
            raise ValueError("model must expose a positive max_position_embeddings")
        tokenizer_limit = tokenizer.model_max_length
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        self.metadata = ModelMetadata(
            identifier, revision, str(self.device), str(model.dtype).removeprefix("torch."),
            min(context, tokenizer_limit), model.config.vocab_size, len(tokenizer),
            tokenizer.bos_token_id, (eos,) if isinstance(eos, int) else tuple(eos or ()),
        )

    def encode(self, prompt: str, *, chat_template: bool = False, add_special_tokens: bool = True) -> tuple[int, ...]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must contain non-whitespace text")
        if chat_template:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            add_special_tokens = False
        ids = tuple(self.tokenizer.encode(prompt, add_special_tokens=add_special_tokens))
        if not ids:
            raise ValueError("prompt produced no tokens")
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def vocabulary(self) -> dict[str, int]:
        return self.tokenizer.get_vocab()

    def next_logits(self, ids: Tensor, attention_mask: Tensor) -> Tensor:
        return self.model(input_ids=ids, attention_mask=attention_mask, use_cache=False).logits[0, -1]


def load_model(config: ModelConfig) -> ModelAdapter:
    local = Path(config.identifier).is_dir()
    if not local and not re.fullmatch(r"[a-f0-9]{40}", config.revision or ""):
        raise ModelLoadError("configuration", config.identifier, "a remote model requires a 40-character commit revision")
    stage = "device selection"
    try:
        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                              if config.device == "auto" else config.device)
        if device.type not in {"cpu", "cuda"} or (device.type == "cpu" and device.index is not None):
            raise ValueError("use auto, cpu, cuda, or cuda:N")
        if device.type == "cuda" and (not torch.cuda.is_available()
                                     or (device.index is not None and device.index >= torch.cuda.device_count())):
            raise ValueError("CUDA device unavailable. Use --device cpu or auto, or install a compatible CUDA build")
        dtype = (torch.float16 if device.type == "cuda" else torch.float32) if config.dtype == "auto" else DTYPES[config.dtype]
        if device.type == "cuda" and dtype == torch.bfloat16:
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise ValueError("selected CUDA device lacks native BF16 support")
        source = {"revision": None if local else config.revision,
                  "local_files_only": config.offline or local, "trust_remote_code": False}
        stage = "tokenizer load"
        tokenizer = AutoTokenizer.from_pretrained(config.identifier, **source)
        stage = "model load"
        model = AutoModelForCausalLM.from_pretrained(config.identifier, dtype=dtype, **source)
        stage = "model placement"
        adapter = ModelAdapter(model.to(device), tokenizer, config.identifier, config.revision)
        log.info("Loaded %s revision=%s device=%s dtype=%s", config.identifier, config.revision, device, dtype)
        return adapter
    except (OSError, RuntimeError, ValueError, KeyError, AttributeError, ImportError) as error:
        raise ModelLoadError(stage, config.identifier, str(error)) from error
