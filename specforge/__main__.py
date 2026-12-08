"""SpecForge command-line interface."""

import argparse
import json


def model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local model directory")
    parser.add_argument("--revision", help="Required commit SHA for a remote or cached model ID")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--eos-token-id", type=int, action="append", help="Override model EOS IDs (repeatable)")
    parser.add_argument("--sample", action="store_true", help="Use categorical sampling")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--chat-template", action="store_true")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m specforge")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    model_options(generate)
    generate.add_argument("--max-new-tokens", type=int, default=32)
    generate.add_argument("--cache-mode", choices=("uncached", "cached", "speculative"), default="uncached")
    generate.add_argument("--stream", action="store_true")
    generate.add_argument("--draft-model", help="Draft checkpoint for speculative generation")
    generate.add_argument("--draft-revision", help="Pinned SHA for a remote or cached draft")
    generate.add_argument("--draft-length", type=int, default=4)
    draft = commands.add_parser("draft", help="Inspect independent neural proposals")
    model_options(draft)
    draft.add_argument("--draft-length", type=int, default=4)
    args = parser.parse_args()

    try:
        from .drafting import DraftGenerator
        from .generation import AutoregressiveEngine, GenerationConfig
        from .model import ModelConfig, load_model
        from .sampling import SamplingConfig
    except ImportError:
        parser.exit(2, "specforge: install the inference extra before generating text\n")
    options = dict(do_sample=args.sample, temperature=args.temperature, top_k=args.top_k,
                   top_p=args.top_p, seed=args.seed)
    eos = None if args.eos_token_id is None else tuple(args.eos_token_id)
    try:
        model_config = ModelConfig(args.model, args.revision, args.device, args.dtype, args.offline)
        if args.command == "draft":
            sampling = SamplingConfig(**options)
            adapter = load_model(model_config)
            prefix = adapter.encode(args.prompt, chat_template=args.chat_template)
            proposal = DraftGenerator(adapter).propose(
                prefix, args.draft_length, sampling, eos_token_ids=eos, profile=True,
            )
            print(json.dumps(proposal.summary(), indent=2))
            return 0

        config = GenerationConfig(**options, max_new_tokens=args.max_new_tokens,
                                  cache_mode=args.cache_mode, eos_token_ids=eos)
        if args.cache_mode == "speculative":
            if not args.draft_model:
                raise ValueError("speculative generation requires --draft-model")
            from .speculative import SpeculativeEngine

            target = load_model(model_config)
            draft_adapter = load_model(ModelConfig(
                args.draft_model, args.draft_revision, str(target.device), args.dtype, args.offline,
            ))
            engine = SpeculativeEngine(target, draft_adapter, draft_length=args.draft_length)
        else:
            engine = AutoregressiveEngine(load_model(model_config))
        if args.stream:
            for event in engine.stream(args.prompt, config, chat_template=args.chat_template):
                print(event.text_delta, end="", flush=True)
            print()
        else:
            print(engine.generate(args.prompt, config, chat_template=args.chat_template).text)
    except (ValueError, RuntimeError) as error:
        parser.exit(2, f"specforge: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
