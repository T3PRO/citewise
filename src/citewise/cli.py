"""Command line: index, ask, eval, serve."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .chunking import SUPPORTED, load
from .embedding import make_embedder
from .engine import ask
from .evaluate import answers, load_questions, retrieval, summarize, write_report
from .index import Index, Mode
from .providers import ProviderError, make_provider

MODES: tuple[Mode, ...] = ("keyword", "vector", "hybrid")


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--index", type=Path, default=Path("citewise.db"), help="index file")
    common.add_argument("--embedder", choices=["bge", "hash"], default="bge")
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--provider", choices=["ollama", "claude", "extractive"], default="ollama")
    model.add_argument("--model", help="model name, if not the provider's default")
    model.add_argument("--top", type=int, default=4, help="passages given to the model")

    parser = argparse.ArgumentParser(prog="citewise", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("index", parents=[common], help="add or update documents")
    add.add_argument("paths", type=Path, nargs="+")
    question = commands.add_parser("ask", parents=[common, model], help="ask one question")
    question.add_argument("question")
    test = commands.add_parser("eval", parents=[common, model], help="run a question set")
    test.add_argument("questions", type=Path)
    test.add_argument("--report", type=Path, help="write every outcome to this JSON file")
    test.add_argument("--retrieval-only", action="store_true")
    test.add_argument("--min-precision", type=float, help="exit 1 below this precision")
    serve = commands.add_parser("serve", parents=[common, model], help="start the web UI and API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def _files(paths: Sequence[Path]) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for path in paths:
        if path.is_dir():
            inside = sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)
            found += [(p, p.relative_to(path).as_posix()) for p in inside]
        elif path.is_file():
            found.append((path, path.name))
        else:
            raise ValueError(f"{path} does not exist")
    if not found:
        raise ValueError("no .md, .txt or .pdf files found")
    return found


def _index(args: argparse.Namespace) -> int:
    index = Index(args.index, make_embedder(args.embedder))
    for path, name in _files(args.paths):
        print(f"{name}: {index.replace(name, load(path, name))} passages")
    return 0


def _ask(args: argparse.Namespace) -> int:
    index = Index(args.index, make_embedder(args.embedder))
    answer = ask(args.question, index, make_provider(args.provider, args.model), args.top)
    print(f"\n{answer.text}\n")
    for verdict in answer.kept:
        source = answer.hits[verdict.claim.source - 1].passage
        print(f'  [{verdict.claim.source}] {source.document}, {source.location}: "{verdict.quote}"')
    for verdict in answer.blocked:
        print(f"  blocked: {verdict.claim.text} ({verdict.reason})")
    print(f"\n  {answer.seconds:.1f} s")
    return 0


def _eval(args: argparse.Namespace) -> int:
    index = Index(args.index, make_embedder(args.embedder))
    questions = load_questions(args.questions)
    for mode in MODES:
        scores = retrieval(questions, index, mode, args.top)
        print(f"{mode:8} " + "  ".join(f"{name} {value:.3f}" for name, value in scores.items()))
    if args.retrieval_only:
        return 0
    provider = make_provider(args.provider, args.model)
    outcomes = answers(
        questions,
        index,
        provider,
        args.top,
        lambda o: print(f"{o.result:9} {o.id:28} {o.answer[:90]}", flush=True),
    )
    summary = summarize(outcomes)
    print("\n" + "\n".join(f"{name:26} {value}" for name, value in summary.items()))
    if args.report:
        settings = {"provider": provider.name, "embedder": index.embedder.name, "top": args.top}
        write_report(args.report, dict(settings), outcomes)
    if args.min_precision and summary["precision_when_answering"] < args.min_precision:
        print(f"precision is below {args.min_precision}", file=sys.stderr)
        return 1
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    index = Index(args.index, make_embedder(args.embedder))
    app = create_app(index, make_provider(args.provider, args.model), args.top)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    run = {"index": _index, "ask": _ask, "eval": _eval, "serve": _serve}[args.command]
    try:
        return run(args)
    except (ProviderError, ValueError, OSError) as error:
        print(f"citewise: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
