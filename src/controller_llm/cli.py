from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .config import CommandLibrary
from .llm import LLMConfig, LLMError, LlamaCppClient
from .resolver import CommandResolver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank robot commands from free-form text.")
    parser.add_argument("text", help="User input to resolve into commands.")
    parser.add_argument(
        "--commands-file",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "commands.json",
        help="Path to the command definition JSON file.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to a local GGUF model compatible with llama-cpp-python. Optional: fallback heuristics are used when omitted.",
    )
    parser.add_argument("--max-results", type=int, default=3, help="Number of ranked commands to return.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature for the LLM.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p for nucleus sampling.")
    parser.add_argument("--ctx", type=int, default=2048, help="Context window for the LLM.")
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=-1,
        help="Number of layers to offload to GPU (-1 uses the maximum supported by llama-cpp).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    library = CommandLibrary.from_json_file(args.commands_file)

    llm_client = None
    if args.model_path is not None:
        config = LLMConfig(
            model_path=args.model_path,
            temperature=args.temperature,
            top_p=args.top_p,
            n_ctx=args.ctx,
            n_gpu_layers=args.gpu_layers,
        )
        llm_client = LlamaCppClient(config)

    resolver = CommandResolver(library=library, llm_client=llm_client)

    try:
        ranked = resolver.rank(args.text, max_results=args.max_results)
    except LLMError as exc:
        parser.error(str(exc))
        return 2

    for result in ranked:
        slots_repr = ", ".join(f"{k}={v}" for k, v in result.slots.items()) or "no slots"
        print(f"{result.name}: score={result.score:.2f} | {slots_repr}")
        if result.rationale:
            print(f"  reason: {result.rationale}")

    if not ranked:
        print("No matching commands.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
