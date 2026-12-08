"""SpecForge command-line interface."""

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m specforge")
    generate = parser.add_subparsers(dest="command", required=True).add_parser("generate")
    generate.add_argument("--model", required=True, help="Hugging Face model ID or local model directory")
    generate.add_argument("--revision", help="Required commit SHA for a remote or cached model ID")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    generate.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    generate.add_argument("--max-new-tokens", type=int, default=32)
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--top-k", type=int)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--eos-token-id", type=int, action="append", help="Override model EOS IDs (repeatable)")
    generate.add_argument("--sample", action="store_true", help="Use categorical sampling")
    generate.add_argument("--cache-mode", choices=("uncached", "cached"), default="uncached")
    generate.add_argument("--stream", action="store_true")
    generate.add_argument("--offline", action="store_true")
    generate.add_argument("--chat-template", action="store_true")
    args = parser.parse_args()

    try:
        from .generation import AutoregressiveEngine, GenerationConfig
        from .model import ModelConfig, load_model
    except ImportError:
        parser.exit(2, "specforge: install the inference extra before generating text\n")
    try:
        config = GenerationConfig(
            do_sample=args.sample, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
            seed=args.seed, max_new_tokens=args.max_new_tokens, cache_mode=args.cache_mode,
            eos_token_ids=None if args.eos_token_id is None else tuple(args.eos_token_id),
        )
        engine = AutoregressiveEngine(load_model(ModelConfig(args.model, args.revision, args.device, args.dtype, args.offline)))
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
