"""SpecForge command-line interface."""

import argparse
import json
from pathlib import Path
import re
import sys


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


def index_command(args: argparse.Namespace) -> None:
    from .retrieval_index import CorpusDocument, IndexConfig, IndexTokenizer, SuffixIndex

    if args.index_command == "inspect":
        index = SuffixIndex.load(args.path, memory_bytes=args.memory_mib << 20)
        print(json.dumps(dict(index.manifest(), estimated_resident_bytes=index.resident_bytes,
                              serialized_bytes=args.path.stat().st_size), indent=2))
        return
    from transformers import AutoConfig, AutoTokenizer

    if re.fullmatch(r"[0-9a-f]{40}", args.revision) is None:
        raise ValueError("index build requires a 40-character tokenizer commit revision")
    cfg = IndexConfig(args.max_tokens, args.memory_mib << 20, args.max_suffix)
    source = args.input
    if cfg.workspace(0, source.stat().st_size) > cfg.memory_bytes:
        raise ValueError("corpus input exceeds memory budget")
    corpus = json.loads(source.read_text(encoding="utf-8"))
    local = Path(args.model).is_dir()
    options = {"revision": None if local else args.revision,
               "local_files_only": args.offline or local, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **options)
    model_config = AutoConfig.from_pretrained(args.model, **options)
    adapter = IndexTokenizer(tokenizer, args.revision, model_config.get_text_config().vocab_size)
    index = SuffixIndex.build(adapter, (CorpusDocument(**row) for row in corpus["documents"]),
                              config=cfg, kind=corpus["kind"])
    index.save(args.output)
    print(json.dumps(index.manifest(), indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m specforge")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    model_options(generate)
    generate.add_argument("--max-new-tokens", type=int, default=32)
    generate.add_argument("--cache-mode", choices=("uncached", "cached", "speculative", "retrieval"), default="uncached")
    generate.add_argument("--stream", action="store_true")
    generate.add_argument("--draft-model", help="Draft checkpoint for speculative generation")
    generate.add_argument("--draft-revision", help="Pinned SHA for a remote or cached draft")
    generate.add_argument("--draft-length", type=int, default=4)
    generate.add_argument("--index-path", type=Path, help="Persisted suffix index for retrieval generation")
    generate.add_argument("--retrieval-strategy", choices=("linear", "tree-reference"), default="linear")
    generate.add_argument("--max-candidates", type=int, default=4)
    generate.add_argument("--min-suffix", type=int, default=1)
    generate.add_argument("--lookup-ms", type=float, default=50.)
    draft = commands.add_parser("draft", help="Inspect independent neural proposals")
    model_options(draft)
    draft.add_argument("--draft-length", type=int, default=4)
    index = commands.add_parser("index").add_subparsers(dest="index_command", required=True)
    build = index.add_parser("build")
    build.add_argument("--model", required=True)
    build.add_argument("--revision", required=True)
    build.add_argument("--input", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--max-tokens", type=int, default=50000)
    build.add_argument("--max-suffix", type=int, default=16)
    build.add_argument("--memory-mib", type=int, default=64)
    build.add_argument("--offline", action="store_true")
    inspect = index.add_parser("inspect")
    inspect.add_argument("--path", type=Path, required=True)
    inspect.add_argument("--memory-mib", type=int, default=64)
    args = parser.parse_args()
    if args.command == "index":
        try:
            index_command(args)
        except (ValueError, OSError, ImportError, KeyError, TypeError, RuntimeError) as error:
            parser.exit(2, f"specforge: {error}\n")
        return 0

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
        if args.cache_mode == "retrieval":
            if not args.index_path:
                raise ValueError("retrieval generation requires --index-path")
            from .retrieval import RetrievalEngine
            from .retrieval_index import SuffixIndex

            index = SuffixIndex.load(args.index_path)
            engine = RetrievalEngine(load_model(model_config), index, strategy=args.retrieval_strategy,
                                     draft_length=args.draft_length, max_candidates=args.max_candidates,
                                     min_suffix=args.min_suffix, timeout_ms=args.lookup_ms)
            if config.stochastic:
                print("specforge: stochastic retrieval uses cached target-only sampling", file=sys.stderr)
        elif args.cache_mode == "speculative":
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
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(2, f"specforge: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
