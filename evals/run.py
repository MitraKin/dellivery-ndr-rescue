"""Runs the eval harness from the command line: `python -m evals.run`.

With no options it is a dry run. Every chat is played against an AI that answers from the gold answers, nothing is
sent, and the report says how many AI calls a real run needs. `--real-ai` uses the real AI and needs `--max-calls`,
so a run has a fixed price ceiling. The report is written even when a run stops early, marked incomplete.
"""

import argparse
import sys
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.llm.prices import UnknownModel, cost_in_rupees
from evals.ai import AiLine, CallLimitReached
from evals.cases import BadCases, Case, load_cases
from evals.play import HookFailed, play
from evals.report import Result, summarise, write_report
from evals.score import score

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = (ROOT / "data/sample_conversations.jsonl", ROOT / "evals/hard_cases.jsonl")
DEFAULT_OUT = Path(__file__).resolve().parent / "out"
DRY_MODEL = "claude-haiku-5-5"
# Written in the report instead of a model name, so a dry run's perfect scores are not read as the real AI's.
DRY_REPORT_MODEL = "none. This is a dry run, with perfect answers instead of an AI"
# A dry run sends nothing, so its key and address are never used. They only fill the settings.
DRY_KEY = "dry-run"
DRY_BASE_URL = "https://ai.test"
NO_LIMIT = 10_000_000


class AiSettings(BaseSettings):
    """The only settings the real AI needs. The app's own settings, with the database and TMS, are never loaded."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    cmd_api_key: SecretStr | None = None
    cmd_model: str = DRY_MODEL
    cmd_base_url: str = "https://api.commandcode.ai/provider/v1"


def main(argv: Sequence[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    """Run the harness and write the report. Returns 0 only for a complete run."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.real_ai and (args.max_calls is None or args.max_calls < 1):
        parser.error("--real-ai needs --max-calls of at least 1")
    if args.workers < 1:
        parser.error("--workers needs at least 1")
    try:
        groups = _load_groups(args.cases or DEFAULT_CASES)
    except BadCases as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 2
    line, model = _ai_line(args, transport)
    if line is None:
        return 2
    results, missing = _play_groups(groups, line, args.workers)
    complete = not missing
    _print_run(results, args.real_ai, line.calls)
    _report_missing(missing)
    text = write_report(results, model=model, complete=complete)
    _write(args.out, text)
    print(f"Report written to {args.out / 'report.md'}")
    return 0 if complete else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description="Play the eval chats and report.")
    parser.add_argument("--real-ai", action="store_true", help="use the real AI (needs --max-calls)")
    parser.add_argument("--max-calls", type=int, help="stop after this many AI calls")
    parser.add_argument("--cases", type=Path, action="append", help="a case file; can be given more than once")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for report.md")
    parser.add_argument("--workers", type=int, default=4, help="chats played at the same time")
    return parser


def _load_groups(paths: Sequence[Path]) -> dict[str, list[Case]]:
    """One group per file, named after the file. Two files with the same name would hide one another."""
    groups: dict[str, list[Case]] = {}
    for path in paths:
        if path.stem in groups:
            raise BadCases(f"two case files are both called {path.stem}")
        groups[path.stem] = load_cases(path)
    return groups


def _ai_line(args: argparse.Namespace, transport: httpx.BaseTransport | None) -> tuple[AiLine | None, str]:
    """The dry AI unless --real-ai is given, and the model name for the report. None if the real AI is unusable."""
    if not args.real_ai:
        dry = AiLine(None, api_key=DRY_KEY, model=DRY_MODEL, base_url=DRY_BASE_URL, max_calls=NO_LIMIT)
        return dry, DRY_REPORT_MODEL
    settings = AiSettings()
    key = settings.cmd_api_key.get_secret_value().strip() if settings.cmd_api_key else ""
    if not key:
        print("Stopped: CMD_API_KEY is not set, so the real AI cannot be used.", file=sys.stderr)
        return None, ""
    try:
        cost_in_rupees(settings.cmd_model, 0, 0)
    except UnknownModel:
        print(f"Stopped: there is no price for the model {settings.cmd_model}.", file=sys.stderr)
        return None, ""
    line = AiLine(
        transport if transport is not None else httpx.HTTPTransport(),
        api_key=key,
        model=settings.cmd_model,
        base_url=settings.cmd_base_url,
        max_calls=args.max_calls,
    )
    return line, settings.cmd_model


def _play_groups(
    groups: dict[str, list[Case]], line: AiLine, workers: int
) -> tuple[dict[str, list[Result]], list[str]]:
    """Play every group. Returns the results, and the ids of the chats that were not played."""
    stop = threading.Event()
    results: dict[str, list[Result]] = {}
    missing: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, cases in groups.items():
            outcomes = list(pool.map(lambda case: _play_one(case, line, stop), cases))
            results[name] = [outcome for outcome in outcomes if outcome is not None]
            missing += [case.conversation_id for case, outcome in zip(cases, outcomes, strict=True) if outcome is None]
    return results, missing


def _play_one(case: Case, line: AiLine, stop: threading.Event) -> Result | None:
    """One chat, or None if it was not played: the run hit its AI limit, or the app's hook failed for this chat."""
    if stop.is_set():
        return None
    try:
        played = play(case, line)
    except CallLimitReached:
        stop.set()
        return None
    except HookFailed:
        return None
    except Exception as error:  # noqa: BLE001 - one broken chat must not lose a paid-for run; only its id and type are shown
        print(f"Chat {case.conversation_id} was not played: {type(error).__name__}", file=sys.stderr)
        return None
    return Result(case, played, score(case, played))


def _print_run(results: dict[str, list[Result]], real_ai: bool, calls: int) -> None:
    for name, group in results.items():
        tally = summarise(group).overall
        print(f"{name}: {tally.right} of {tally.total} right")
    if real_ai:
        print(f"{calls} AI calls made.")
    else:
        print(f"Dry run: nothing was sent. A real run needs {calls} AI calls.")


def _report_missing(missing: list[str]) -> None:
    if missing:
        print(
            f"Incomplete: {len(missing)} chats were not played (the AI limit was reached or the chat failed): "
            + ", ".join(missing),
            file=sys.stderr,
        )


def _write(out: Path, text: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("*\n", encoding="utf-8")
    (out / "report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
