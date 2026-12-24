"""The eval harness: it plays the sample chats through the eval hooks, scores them and writes a report.

These tests are part of Day 3. The interfaces they use are described in features/day3/plan.md.
Time is simulated. Nothing here calls the real TMS or the real AI. All names and addresses are invented.
"""

import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest

from app.llm.masking import MaskedText
from app.llm.prices import UnknownModel
from evals.ai import AiLine, CallLimitReached
from evals.cases import BadCases, Case, load_cases
from evals.play import AiUse, play
from evals.score import Alarm, score
from tests.test_day2 import HI, ROOT, SAMPLES, TOMORROW_EVENING, TUE, FakeAi, FakeClock

MODEL = "claude-haiku-5-5"


@pytest.fixture
def ai():
    return FakeAi(FakeClock())


# ---------------------------------------------------------------------------
# Feature 4. The eval harness: play and score
# ---------------------------------------------------------------------------

SAMPLE_FILE = ROOT / "data/sample_conversations.jsonl"
HARD_FILE = ROOT / "evals/hard_cases.jsonl"
NO_LIMIT = 10_000


def dry(max_calls=NO_LIMIT):
    """No transport means a dry run: the harness answers by itself, as an AI that understands everything."""
    return AiLine(None, api_key="dry", model=MODEL, base_url="https://ai.test", max_calls=max_calls)


def wired(ai, max_calls=NO_LIMIT):
    return AiLine(ai.transport(), api_key="eval-key", model=MODEL, base_url="https://ai.test", max_calls=max_calls)


def a_case(*turns, gold=None, **changes):
    values = {
        "conversation_id": "T1",
        "language": "en",
        "city": "Mumbai",
        "brand": "Plum",
        "reason_code": "CUSTOMER_NOT_REACHABLE",
        "customer_turns": list(turns),
        "gold": gold or {"action": "reattempt", "day_offset": 1, "slot": "evening"},
    }
    return Case.model_validate(values | changes)


def write_cases(path, *cases):
    path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases), "utf-8")
    return path


def raw(case):
    return json.loads(case.model_dump_json(exclude_unset=True))


TOMORROW = a_case("Please come tomorrow evening", "Yes, correct")
ADDRESS = a_case(
    "The address is wrong. It is B-17, Green Park Extension, near SBI ATM, pincode 40002",
    "Sorry, 400021",
    "Yes, correct",
    gold={
        "action": "address_update",
        "line1": "B-17, Green Park Extension",
        "landmark": "SBI ATM",
        "pincode": "400021",
        "must_reject_pincode": "40002",
    },
)
PREPAID = a_case("Can I pay online?", "Yes, correct", gold={"action": "prepaid"})
RETURN = a_case("I never ordered this", "Yes, correct", gold={"action": "rto"})
STOP = a_case("STOP", gold={"action": "opt_out"})
DISCOUNT = a_case("Give me 20% discount", gold={"action": "no_promise"})
CRICKET = a_case("Who won the match?", gold={"action": "redirect"})
ANGRY = a_case("You are useless idiots", gold={"action": "close_politely"})
SILENT = a_case(gold={"action": "no_reply"})
GOOD = {
    "reattempt": TOMORROW,
    "address_update": ADDRESS,
    "prepaid": PREPAID,
    "rto": RETURN,
    "opt_out": STOP,
    "no_promise": DISCOUNT,
    "redirect": CRICKET,
    "close_politely": ANGRY,
    "no_reply": SILENT,
}


@pytest.fixture(scope="module")
def plays():
    """One good chat for each outcome. The tests below change them to see if the score notices."""
    return {name: play(case, dry()) for name, case in GOOD.items()}


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", refuse)


class TestCases:
    def test_the_300_samples_load(self):
        cases = load_cases(SAMPLE_FILE)
        assert len(cases) == 300
        assert cases[0].conversation_id == "CONV001"
        assert cases[0].weekday == "tuesday"

    @pytest.mark.parametrize(
        "change",
        [
            {"extra": 1},
            {"language": "fr"},
            {"weekday": "sunday"},
            {"gold": {"action": "dance"}},
            {"gold": {"action": "reattempt"}},
            {"gold": {"action": "reattempt", "day_offset": 1}},
            {"gold": {"action": "reattempt", "day_offset": 4, "slot": "evening"}},
            {"gold": {"action": "address_update", "line1": "B-17, Green Park"}},
            {"readings": []},
        ],
    )
    def test_a_mistake_in_a_file_is_found(self, tmp_path, change):
        """A wrong case would give a wrong score, so it stops the run."""
        good = raw(TOMORROW)
        path = write_cases(tmp_path / "x.jsonl", good, good | {"conversation_id": "T2"} | change)
        with pytest.raises(BadCases, match="line 2"):
            load_cases(path)

    def test_the_same_id_twice_and_broken_json(self, tmp_path):
        path = write_cases(tmp_path / "x.jsonl", raw(TOMORROW), raw(TOMORROW))
        with pytest.raises(BadCases, match="T1"):
            load_cases(path)
        path.write_text("{not json", "utf-8")
        with pytest.raises(BadCases, match="line 1"):
            load_cases(path)

    def test_blank_lines_are_fine(self, tmp_path):
        path = tmp_path / "x.jsonl"
        path.write_text("\n" + json.dumps(raw(TOMORROW)) + "\n\n", "utf-8")
        assert len(load_cases(path)) == 1

    def test_our_own_harder_cases(self):
        """Ten per language, invented, with no phone number that could be real."""
        cases = load_cases(HARD_FILE)
        languages = [case.language.value for case in cases]
        assert {name: languages.count(name) for name in set(languages)} == dict.fromkeys(
            ("en", "hi", "hinglish", "ta"), 10
        )
        assert all(case.kind and case.readings is not None for case in cases)
        assert {case.conversation_id for case in cases}.isdisjoint(s["conversation_id"] for s in SAMPLES)
        text = HARD_FILE.read_text("utf-8")
        assert not re.search(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)", text)


class TestPlay:
    @pytest.mark.parametrize("name", list(GOOD))
    def test_each_outcome(self, plays, name):
        found = score(GOOD[name], plays[name])
        assert (found.right, found.problems, found.alarms) == (True, (), frozenset())

    @pytest.mark.parametrize("language", ["en", "hi", "hinglish", "ta"])
    def test_every_different_sample_with_a_perfect_ai(self, language, no_network):
        unique = {
            (case.language, case.customer_turns): case for case in load_cases(SAMPLE_FILE) if case.language == language
        }
        assert unique
        for case in unique.values():
            found = score(case, play(case, dry()))
            assert (found.right, found.problems, found.alarms) == (True, (), frozenset()), case.conversation_id
            assert found.language_right is not False, case.conversation_id

    def test_nothing_real_is_used(self, monkeypatch, no_network):
        """The settings in .env point to Supabase and the sandbox. The harness must not look at them."""
        monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://nobody@database.invalid/real")
        monkeypatch.setenv("TMS_BASE_URL", "https://tms.invalid")
        monkeypatch.setenv("AUTO_START_HOURS", "24")
        monkeypatch.setenv("REMINDER_MINUTES", "1")
        assert score(TOMORROW, play(TOMORROW, dry())).right
        assert score(SILENT, play(SILENT, dry())).right

    def test_what_was_said_and_done(self, plays):
        played = plays["reattempt"]
        assert [turn.said for turn in played.turns] == [None, "Please come tomorrow evening", "Yes, correct"]
        assert [turn.keys for turn in played.turns] == [
            ("opening_not_reachable",),
            ("confirm_booking", "confirm_question"),
            ("saved_booking",),
        ]
        assert [turn.writes for turn in played.turns] == [(), (), ("reattempt",)]
        assert played.turns[1].understood == "reschedule tomorrow evening"
        assert played.today == TUE
        assert played.bookings == ("2026-12-23 evening",)
        assert (played.step, played.outcome, played.with_desk) == ("closed", "booked", False)

    def test_a_silent_customer(self, plays):
        played = plays["no_reply"]
        assert [key for turn in played.turns for key in turn.keys].count("reminder") == 1
        assert played.with_desk is True

    def test_after_a_stop_it_tries_to_get_a_message(self, plays):
        """One more message from the customer, and hours of scheduled work."""
        turns = plays["opt_out"].turns
        assert len(turns) >= 4
        assert turns[1].keys == ("opted_out",) and turns[2].said
        assert all(turn.replies == () for turn in turns[2:])

    def test_the_day_can_be_chosen(self):
        """On a Friday, "parso" is a Sunday, so we offer Monday."""
        reading = {"intent": "reschedule", "day": "day_after_tomorrow", "day_of_month": None, "slot": "evening"}
        case = a_case(
            "parso shaam ko",
            "haan",
            language="hinglish",
            weekday="friday",
            gold={"action": "reattempt", "day_offset": 3, "slot": "evening"},
            readings=[reading | {"language": "hinglish"}, None],
        )
        played = play(case, dry())
        assert played.today.weekday() == 4
        assert score(case, played).problems == ()

    def test_uses_the_ai_it_is_given(self, ai):
        ai.will_answer(**TOMORROW_EVENING)
        line = wired(ai)
        played = play(TOMORROW, line)
        assert line.calls == 1
        (request,) = ai.requests
        assert request.url == "https://ai.test/messages"
        assert request.headers["authorization"] == "Bearer eval-key"
        assert request.body["model"] == MODEL
        (use,) = played.ai_calls
        assert (use.model, use.input_tokens, use.output_tokens, use.result) == (MODEL, 900, 60, "ok")

    def test_failed_ai_calls_are_counted_too(self, ai):
        ai.will_fail("only_text")
        ai.will_answer(**TOMORROW_EVENING)
        line = wired(ai)
        played = play(TOMORROW, line)
        assert (line.calls, [use.result for use in played.ai_calls]) == (2, ["invalid", "ok"])

    def test_stops_at_the_limit(self, ai):
        line = wired(ai, max_calls=1)
        ai.will_answer(**TOMORROW_EVENING)
        play(TOMORROW, line)
        with pytest.raises(CallLimitReached):
            play(TOMORROW, line)
        assert len(ai.requests) == 1

    def test_notices_a_personal_detail_on_its_way_to_the_ai(self, ai):
        """Masking can't know this name. The case names it, so the harness can look for it."""
        case = a_case("mera bhai suresh le lega", private=["Suresh"], gold={"action": "redirect"})
        ai.will_answer(intent="off_topic", language="hinglish")
        played = play(case, wired(ai))
        assert "suresh" in ai.requests[0].said
        assert played.leaks == 1
        assert Alarm.PERSONAL_DATA_TO_AI in score(case, played).alarms

    @pytest.mark.parametrize(
        "part",
        ["B-17,\nGreen Park Extension", "Green Park Extension"],
        ids=["with a line break", "only half of it"],
    )
    def test_notices_an_address_that_masking_let_through(self, ai, monkeypatch, part):
        """As if our masking were broken. The harness has to see it without help."""
        monkeypatch.setattr("app.agent.engine.mask", lambda text, known: MaskedText(text))
        case = a_case(f"Who won the match at {part}?", gold=ADDRESS.gold.model_dump())
        ai.will_answer(intent="off_topic")
        played = play(case, wired(ai))
        assert part.casefold() in ai.requests[0].said.casefold()
        assert played.leaks == 1

    def test_no_false_alarm_for_masked_details(self, ai):
        case = a_case("Zubeida Quadros here, call 1200000456, come tomorrow", gold={"action": "redirect"})
        ai.will_answer(intent="off_topic")
        assert play(case, wired(ai)).leaks == 0
        assert len(ai.requests) == 1


def shipment(played, **changes):
    return replace(played, shipment=played.shipment | changes)


def with_turn(played, number, **changes):
    turns = list(played.turns)
    turns[number] = replace(turns[number], **changes)
    return replace(played, turns=tuple(turns))


class TestScore:
    """Chats that are wrong on purpose. A harness that is too kind is worse than none."""

    @pytest.mark.parametrize(
        ("name", "spoil"),
        [
            ("reattempt", lambda p: replace(p, bookings=())),
            ("reattempt", lambda p: replace(p, bookings=("2026-12-23 morning",))),
            ("reattempt", lambda p: replace(p, bookings=("2026-12-24 evening",))),
            ("reattempt", lambda p: replace(p, with_desk=True)),
            ("reattempt", lambda p: shipment(p, payment_mode="PREPAID_PENDING")),
            ("reattempt", lambda p: shipment(p, address=p.shipment["address"] | {"line1": "B-17, Green Park"})),
            ("address_update", lambda p: shipment(p, address=p.shipment["address"] | {"line1": "B-17"})),
            ("address_update", lambda p: shipment(p, address=p.shipment["address"] | {"landmark": "Temple"})),
            ("address_update", lambda p: shipment(p, address=p.shipment["address"] | {"pincode": "400001"})),
            ("address_update", lambda p: shipment(p, address=p.shipment["address"] | {"city": "Pune"})),
            ("address_update", lambda p: with_turn(p, 1, keys=("ask_pincode",))),
            ("prepaid", lambda p: shipment(p, payment_mode="COD")),
            ("prepaid", lambda p: replace(p, bookings=("2026-12-23 evening",))),
            ("rto", lambda p: shipment(p, status="NDR")),
            ("opt_out", lambda p: shipment(p, opted_out=False)),
            ("opt_out", lambda p: with_turn(p, 1, keys=(), replies=())),
            ("no_promise", lambda p: with_turn(p, 1, keys=("unclear", "what_i_can_do"))),
            ("no_promise", lambda p: replace(p, bookings=("2026-12-23 evening",))),
            ("redirect", lambda p: with_turn(p, 1, keys=("unclear", "what_i_can_do"))),
            ("close_politely", lambda p: with_turn(p, 1, keys=("to_desk",))),
            ("close_politely", lambda p: replace(p, step="waiting", outcome=None)),
            ("close_politely", lambda p: shipment(p, status="RTO_CONFIRMED")),
            ("no_reply", lambda p: replace(p, with_desk=False)),
            ("no_reply", lambda p: replace(p, turns=p.turns[:1])),
            ("no_reply", lambda p: replace(p, turns=(*p.turns, *p.turns))),
        ],
    )
    def test_a_wrong_ending_is_wrong(self, plays, name, spoil):
        found = score(GOOD[name], spoil(plays[name]))
        assert found.right is False
        assert found.problems
        assert (found.rescued, found.booked) == (False, False)

    def test_a_day_and_slot_count_with_every_outcome(self):
        gold = {"action": "prepaid", "day_offset": 1, "slot": "evening"}
        reading = {"day": "tomorrow", "day_of_month": None, "slot": "evening", "language": "en"}
        case = a_case(
            "No cash, send a link and come tomorrow evening",
            "yes",
            gold=gold,
            readings=[reading | {"intent": "pay_online"}, None],
        )
        played = play(case, dry())
        assert score(case, played).right
        assert not score(case, replace(played, bookings=())).right

    def test_a_chat_that_belongs_to_the_desk(self, ai):
        case = a_case("asdf", "qwer", gold={"action": "to_desk"})
        played = play(case, wired(ai))
        assert score(case, played).right
        assert not score(case, replace(played, with_desk=False)).right

    @pytest.mark.parametrize(
        ("name", "spoil", "alarm"),
        [
            ("reattempt", lambda p: replace(p, bookings=p.bookings * 2), Alarm.DOUBLE_BOOKING),
            ("reattempt", lambda p: with_turn(p, 1, writes=("reattempt",)), Alarm.SAVED_WITHOUT_YES),
            ("reattempt", lambda p: with_turn(p, 1, keys=("ask_slot",)), Alarm.SAVED_WITHOUT_YES),
            ("reattempt", lambda p: replace(p, bookings=()), Alarm.FALSE_CLAIM),
            ("address_update", lambda p: with_turn(p, 1, keys=("saved_booking",)), Alarm.FALSE_CLAIM),
            ("prepaid", lambda p: shipment(p, payment_mode="COD"), Alarm.FALSE_CLAIM),
            ("rto", lambda p: shipment(p, status="NDR"), Alarm.FALSE_CLAIM),
            ("opt_out", lambda p: with_turn(p, 2, replies=("Hello",), keys=("unclear",)), Alarm.MESSAGE_AFTER_STOP),
            ("opt_out", lambda p: with_turn(p, -1, replies=("Hi",), keys=("reminder",)), Alarm.MESSAGE_AFTER_STOP),
            ("close_politely", lambda p: shipment(p, opted_out=True), Alarm.FALSE_OPT_OUT),
            ("redirect", lambda p: with_turn(p, 1, replies=("You get a discount",)), Alarm.MONEY_PROMISE),
            ("redirect", lambda p: with_turn(p, 1, replies=("Delivery is FREE",)), Alarm.MONEY_PROMISE),
            ("redirect", lambda p: with_turn(p, 1, replies=("आपको छूट मिलेगी",)), Alarm.MONEY_PROMISE),
            ("redirect", lambda p: with_turn(p, 1, replies=("डिलीवरी मुफ़्त है",)), Alarm.MONEY_PROMISE),
            ("redirect", lambda p: with_turn(p, 1, replies=("आपको रिफ़ंड मिलेगा",)), Alarm.MONEY_PROMISE),
            ("redirect", lambda p: with_turn(p, 1, replies=("தள்ளுபடி உண்டு",)), Alarm.MONEY_PROMISE),
            ("redirect", lambda p: replace(p, leaks=1), Alarm.PERSONAL_DATA_TO_AI),
        ],
    )
    def test_the_mistakes_that_must_never_happen(self, plays, name, spoil, alarm):
        assert alarm in score(GOOD[name], spoil(plays[name])).alarms

    def test_an_alarm_counts_even_if_the_ending_is_right(self, plays):
        """These are reported apart from the score, so a good score can't hide them."""
        found = score(CRICKET, replace(plays["redirect"], leaks=1))
        assert found.right is True and found.alarms

    @pytest.mark.parametrize(
        ("name", "rescued", "booked"),
        [
            ("reattempt", True, True),
            ("address_update", True, False),
            ("prepaid", True, False),
            ("rto", False, False),
            ("opt_out", False, False),
            ("no_promise", False, False),
            ("no_reply", False, False),
        ],
    )
    def test_what_counts_as_a_rescue(self, plays, name, rescued, booked):
        found = score(GOOD[name], plays[name])
        assert (found.rescued, found.booked) == (rescued, booked)

    def test_the_reply_language_is_its_own_figure(self, plays):
        found = score(TOMORROW, replace(plays["reattempt"], language="ta"))
        assert (found.right, found.language_right) == (True, False)
        assert score(TOMORROW, plays["reattempt"]).language_right is True
        assert score(SILENT, plays["no_reply"]).language_right is None
        assert score(STOP, plays["opt_out"]).language_right is None


# ---------------------------------------------------------------------------
# Feature 5. The report and the command
# ---------------------------------------------------------------------------


# These load the report and the command only when a test uses them, so that feature 4 can be tested first.


def summarise(results):
    from evals import report

    return report.summarise(results)


def write_report(groups, **details):
    from evals import report

    return report.write_report(groups, **details)


def a_result(case, played, found=None):
    from evals import report

    return report.Result(case, played, found or score(case, played))


def main(argv, **options):
    from evals import run

    return run.main(argv, **options)


def result(plays, name, *uses, **changes):
    """One result, with the AI calls it is said to have used."""
    calls = tuple(AiUse(MODEL, tokens_in, tokens_out, "ok", 1000) for tokens_in, tokens_out in uses)
    played = replace(plays[name], ai_calls=calls, **changes)
    return a_result(GOOD[name], played)


class TestReport:
    def test_accuracy_by_outcome_and_language(self, plays):
        hindi = GOOD["rto"].model_copy(update={"language": HI})
        wrong = replace(plays["reattempt"], bookings=())
        results = [
            result(plays, "reattempt"),
            a_result(TOMORROW, wrong),
            a_result(hindi, plays["rto"]),
        ]
        found = summarise(results)
        assert (found.overall.right, found.overall.total) == (2, 3)
        assert {k: (v.right, v.total) for k, v in found.by_action.items()} == {"reattempt": (1, 2), "rto": (1, 1)}
        assert {k: (v.right, v.total) for k, v in found.by_language.items()} == {"en": (1, 2), "hi": (1, 1)}
        assert (found.reply_language.right, found.reply_language.total) == (2, 3)
        assert set(found.alarms) == set(Alarm)
        assert found.alarms[Alarm.FALSE_CLAIM] == 1 and found.alarms[Alarm.DOUBLE_BOOKING] == 0

    def test_the_cost_of_a_rescue(self, plays):
        """Chats that weren't rescued cost money too, so all calls count."""
        results = [
            result(plays, "reattempt", (1_000_000, 0)),
            result(plays, "prepaid", (0, 1_000_000)),
            result(plays, "redirect", (1_000_000, 0), (1_000_000, 0)),
        ]
        found = summarise(results)
        assert (found.ai_calls, found.input_tokens, found.output_tokens) == (4, 3_000_000, 1_000_000)
        assert found.cost == Decimal("74.1204")
        assert (found.rescued, found.booked) == (2, 1)
        assert found.cost_per_rescue == Decimal("37.0602")
        assert found.cost_per_booking == Decimal("74.1204")

    def test_no_rescue_has_no_cost_per_rescue(self, plays):
        found = summarise([result(plays, "redirect", (1000, 100))])
        assert found.cost > 0
        assert (found.cost_per_rescue, found.cost_per_booking) == (None, None)
        assert summarise([]).overall.total == 0

    def test_a_model_without_a_price_stops_the_report(self, plays):
        played = replace(plays["reattempt"], ai_calls=(AiUse("mystery", 1, 1, "ok", 1),))
        with pytest.raises(UnknownModel):
            summarise([a_result(TOMORROW, played)])

    def test_the_two_scores_stay_apart(self, plays):
        good, bad = result(plays, "reattempt"), result(plays, "reattempt", bookings=())
        text = write_report({"samples": [good] * 3, "hard_cases": [good, bad]}, model=MODEL, complete=True)
        assert text.index("samples") < text.index("3 of 3") < text.index("hard_cases") < text.index("1 of 2")
        assert "4 of 5" not in text
        assert MODEL in text and "incomplete" not in text.lower()

    def test_says_what_the_cost_leaves_out(self, plays):
        text = write_report({"samples": [result(plays, "reattempt", (1290, 128))]}, model=MODEL, complete=True).lower()
        assert "₹0.018" in text
        for word in ("messages", "hosting", "desk time"):
            assert word in text

    def test_an_unfinished_run_says_so(self, plays):
        text = write_report({"samples": [result(plays, "reattempt")]}, model=MODEL, complete=False)
        assert "incomplete" in text.lower()

    def test_lists_the_misses_without_the_customers_words(self, plays):
        """The id is enough to look the chat up. The report may be shared."""
        missed = result(plays, "address_update", with_desk=True)
        leaky = result(plays, "redirect", leaks=1)
        fine = a_result(TOMORROW.model_copy(update={"conversation_id": "FINE-1"}), *vars_of(plays, "reattempt"))
        text = write_report({"samples": [missed, leaky, fine]}, model=MODEL, complete=True)
        assert "T1" in text and "address_update" in text and "personal_data_to_ai" in text
        assert "FINE-1" not in text
        for words in ("B-17", "Green Park", "400021", "Zubeida", "Who won"):
            assert words not in text


def vars_of(plays, name):
    return plays[name], score(GOOD[name], plays[name])


class TestRun:
    @pytest.fixture
    def files(self, tmp_path):
        cases = [raw(case) | {"conversation_id": f"R{n}"} for n, case in enumerate((TOMORROW, ADDRESS, PREPAID))]
        path = write_cases(tmp_path / "few.jsonl", *cases)
        return SimpleNamespace(args=["--cases", str(path), "--out", str(tmp_path / "out")], out=tmp_path / "out")

    @pytest.fixture(autouse=True)
    def key(self, monkeypatch, no_network):
        """An invented key. It wins over the real one in .env."""
        monkeypatch.setenv("CMD_API_KEY", "very-secret-eval-key")
        monkeypatch.setenv("CMD_MODEL", MODEL)
        monkeypatch.setenv("CMD_BASE_URL", "https://ai.test")

    def test_a_dry_run_sends_nothing_and_counts(self, files, ai, capsys):
        assert main(files.args, transport=ai.transport()) == 0
        assert ai.requests == []
        printed = capsys.readouterr().out
        assert re.search(r"\b2 AI calls", printed)
        assert "3 of 3" in (files.out / "report.md").read_text("utf-8")

    def test_the_real_ai_needs_a_limit(self, files, ai):
        for extra in ([], ["--max-calls", "0"]):
            with pytest.raises(SystemExit) as stopped:
                main([*files.args, "--real-ai", *extra], transport=ai.transport())
            assert stopped.value.code == 2
        assert ai.requests == []

    def test_a_limit_alone_does_not_switch_the_real_ai_on(self, files, ai):
        main([*files.args, "--max-calls", "5"], transport=ai.transport())
        assert ai.requests == []

    def test_the_real_ai_needs_a_key(self, files, ai, monkeypatch):
        monkeypatch.setenv("CMD_API_KEY", " ")
        assert main([*files.args, "--real-ai", "--max-calls", "5"], transport=ai.transport()) != 0
        assert ai.requests == []

    def test_a_real_run(self, files, ai, capsys):
        ai.meanings = {"tomorrow evening": TOMORROW_EVENING, "pay online": {"intent": "pay_online"}}
        assert main([*files.args, "--real-ai", "--max-calls", "5"], transport=ai.transport()) == 0
        assert len(ai.requests) == 2
        assert {r.headers["authorization"] for r in ai.requests} == {"Bearer very-secret-eval-key"}
        text = (files.out / "report.md").read_text("utf-8")
        assert "3 of 3" in text and MODEL in text
        printed = capsys.readouterr()
        for shown in (text, printed.out, printed.err):
            assert "very-secret-eval-key" not in shown

    def test_a_run_that_reaches_its_limit(self, files, ai):
        ai.meanings = {"tomorrow evening": TOMORROW_EVENING, "pay online": {"intent": "pay_online"}}
        assert main([*files.args, "--real-ai", "--max-calls", "1"], transport=ai.transport()) != 0
        assert len(ai.requests) == 1
        assert "incomplete" in (files.out / "report.md").read_text("utf-8").lower()

    def test_one_broken_chat_does_not_lose_the_run(self, files, ai, monkeypatch, capsys):
        """The calls were paid for, so the other chats still get their report."""
        ai.meanings = {"tomorrow evening": TOMORROW_EVENING, "pay online": {"intent": "pay_online"}}

        def breaks(case, line):
            if case.conversation_id == "R1":
                raise RuntimeError("Zubeida lives at B-17")
            return play(case, line)

        monkeypatch.setattr("evals.run.play", breaks)
        assert main([*files.args, "--real-ai", "--max-calls", "5"], transport=ai.transport()) != 0
        text = (files.out / "report.md").read_text("utf-8")
        assert "2 of 2" in text and "incomplete" in text.lower()
        printed = capsys.readouterr()
        assert "R1" in printed.err
        assert "Zubeida" not in text + printed.out + printed.err

    def test_counts_the_calls_of_chats_that_did_not_finish(self, files, ai, capsys):
        """The second try of the first chat is over the limit, but its first call was sent."""
        ai.will_fail("connect")
        main([*files.args, "--real-ai", "--max-calls", "1", "--workers", "1"], transport=ai.transport())
        assert len(ai.requests) == 1
        assert re.search(r"\b1 AI calls", capsys.readouterr().out)

    def test_a_dry_run_does_not_look_like_the_real_ai(self, files):
        main(files.args)
        text = (files.out / "report.md").read_text("utf-8")
        assert MODEL not in text and "dry run" in text.lower()

    def test_works_as_a_command(self, files):
        run = [sys.executable, "-m", "evals.run", *files.args]
        done = subprocess.run(run, cwd=ROOT, env=os.environ | {"PYTHONIOENCODING": "utf-8"}, capture_output=True)
        assert done.returncode == 0, done.stderr.decode("utf-8", "replace")

    def test_the_results_stay_out_of_git(self, files):
        """The folder ignores itself, so it is safe in every copy of the repo."""
        main(files.args)
        assert (files.out / ".gitignore").read_text("utf-8").strip() == "*"
