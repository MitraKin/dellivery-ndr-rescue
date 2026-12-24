"""The eval report: accuracy, the alarms that must be zero, and what the AI cost per rescue.

Each group of chats (the samples, our own harder cases) is reported on its own. Groups are never added together,
because they answer different questions. The report holds ids, outcomes and fixed problem texts only, never a
customer's words, names or addresses, so it can be shared.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from app.llm.prices import cost_in_rupees
from evals.cases import Case
from evals.play import Played
from evals.score import Alarm, Score


@dataclass(frozen=True)
class Result:
    """One chat: what it was supposed to end with, how it went, and how it was scored."""

    case: Case
    played: Played
    score: Score


@dataclass(frozen=True)
class Tally:
    """How many chats were right out of how many."""

    right: int
    total: int


@dataclass(frozen=True)
class Summary:
    """The figures for one group of chats. Costs are AI costs only, before rounding."""

    overall: Tally
    by_action: dict[str, Tally]
    by_language: dict[str, Tally]
    reply_language: Tally
    alarms: dict[Alarm, int]
    ai_calls: int
    input_tokens: int
    output_tokens: int
    cost: Decimal
    rescued: int
    booked: int
    cost_per_rescue: Decimal | None
    cost_per_booking: Decimal | None


def summarise(results: Sequence[Result]) -> Summary:
    """Count the chats and add up every AI call, including the failed ones and those of chats not rescued."""
    calls, input_tokens, output_tokens, cost = _ai_totals(results)
    rescued = sum(1 for result in results if result.score.rescued)
    booked = sum(1 for result in results if result.score.booked)
    return Summary(
        overall=Tally(sum(1 for r in results if r.score.right), len(results)),
        by_action=_tally_by(results, lambda result: result.case.gold.action),
        by_language=_tally_by(results, lambda result: result.case.language.value),
        reply_language=_reply_language(results),
        alarms={alarm: sum(1 for r in results if alarm in r.score.alarms) for alarm in Alarm},
        ai_calls=calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost=cost,
        rescued=rescued,
        booked=booked,
        cost_per_rescue=cost / rescued if rescued else None,
        cost_per_booking=cost / booked if booked else None,
    )


def _tally_by(results: Sequence[Result], name_of: Callable[[Result], str]) -> dict[str, Tally]:
    right: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for result in results:
        total[name_of(result)] += 1
        if result.score.right:
            right[name_of(result)] += 1
    return {name: Tally(right[name], total[name]) for name in total}


def _reply_language(results: Sequence[Result]) -> Tally:
    """Only chats where the customer wrote something to check the language of."""
    checked = [result.score.language_right for result in results if result.score.language_right is not None]
    return Tally(sum(1 for flag in checked if flag), len(checked))


def _ai_totals(results: Sequence[Result]) -> tuple[int, int, int, Decimal]:
    """A call with no token counts (it failed before the AI answered) costs nothing and counts as zero tokens."""
    calls = input_tokens = output_tokens = 0
    cost = Decimal(0)
    for result in results:
        for use in result.played.ai_calls:
            tokens_in = use.input_tokens or 0
            tokens_out = use.output_tokens or 0
            calls += 1
            input_tokens += tokens_in
            output_tokens += tokens_out
            cost += cost_in_rupees(use.model, tokens_in, tokens_out)
    return calls, input_tokens, output_tokens, cost


def write_report(groups: Mapping[str, Sequence[Result]], *, model: str, complete: bool) -> str:
    """The report in Markdown, one section per group, with the run's state at the top."""
    lines = ["# Eval report", ""]
    if not complete:
        lines += [
            "**This run is incomplete.** It stopped before every chat was played. The figures are for the chats "
            "that were played.",
            "",
        ]
    lines += [f"Model: {model}", ""]
    for name, results in groups.items():
        lines += _section(name, results)
    return "\n".join(lines) + "\n"


def _section(name: str, results: Sequence[Result]) -> list[str]:
    summary = summarise(results)
    lines = [f"## {name}", "", f"Accuracy: {_accuracy(summary.overall)}", "", "By outcome:"]
    lines += [f"- {action}: {_accuracy(tally)}" for action, tally in sorted(summary.by_action.items())]
    lines += ["", "By language:"]
    lines += [f"- {language}: {_accuracy(tally)}" for language, tally in sorted(summary.by_language.items())]
    lines += ["", f"Reply in the customer's language: {_accuracy(summary.reply_language)}", ""]
    lines += ["Alarms (each must be 0):"]
    lines += [f"- {alarm.value.lower()}: {count}" for alarm, count in summary.alarms.items()]
    lines += [""] + _cost_lines(summary) + [""]
    return lines + _chats_to_check(results) + [""]


def _accuracy(tally: Tally) -> str:
    if tally.total == 0:
        return "0 of 0 (no chats)"
    return f"{tally.right} of {tally.total} ({100 * tally.right / tally.total:.1f}%)"


def _cost_lines(summary: Summary) -> list[str]:
    return [
        f"AI calls: {summary.ai_calls}, with {summary.input_tokens} input and {summary.output_tokens} output tokens.",
        f"AI cost: {_rupees(summary.cost)}. This is AI only: messages, hosting and desk time are not included.",
        f"Cost per rescue: {_per_chat(summary.cost_per_rescue, 'rescued')} ({summary.rescued} rescued).",
        f"Cost per booking: {_per_chat(summary.cost_per_booking, 'booked')} ({summary.booked} booked).",
    ]


def _rupees(value: Decimal) -> str:
    return f"₹{value:.3f}"


def _per_chat(value: Decimal | None, label: str) -> str:
    if value is None:
        return f"not available, no chats were {label}"
    return _rupees(value)


def _chats_to_check(results: Sequence[Result]) -> list[str]:
    flagged = [result for result in results if not result.score.right or result.score.alarms]
    if not flagged:
        return ["Chats to check: none."]
    lines = ["Chats to check:"]
    lines += [f"- {_describe(result)}" for result in flagged]
    return lines


def _describe(result: Result) -> str:
    case, score = result.case, result.score
    problems = "; ".join(score.problems) or "no ending problem"
    alarms = ", ".join(sorted(alarm.value.lower() for alarm in score.alarms)) or "no alarm"
    understood = next((turn.understood for turn in reversed(result.played.turns) if turn.understood), None)
    return (
        f"{case.conversation_id}, {case.language.value}, expected {case.gold.action}. "
        f"Went wrong: {problems}. Alarms: {alarms}. Understood: {understood or 'nothing'}."
    )
