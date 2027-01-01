"""The evaluation harness, with fake model clients. No test here spends money."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import modal
import numpy as np
import pytest
from sacrebleu.metrics.chrf import CHRF
from typer.testing import CliRunner

from flywheel import cli as cli_module
from flywheel.cli import app
from flywheel.evals import hosted, judge, metrics, modal_host, rating, report, translate
from flywheel.evals.config import EvalConfig, ModelSpec
from flywheel.ingest import teacher as teaching
from flywheel.schema import EvalSegment, HumanRating, JudgeVerdict, SourceText, TranslationRecord
from flywheel.storage import read_jsonl, write_jsonl
from tests.factories import make_reference, make_segment

BASELINE = Path(__file__).parent.parent / "configs" / "eval.baseline.toml"
TEACHER = "google/teacher"
BASE = "qwen/base"
runner = CliRunner()


def make_config(**overrides) -> EvalConfig:
    fields = {
        "name": "test-run",
        "eval_set": "test-set",
        "models": [{"id": TEACHER, "role": "compare"}, {"id": BASE, "role": "base"}],
        "resamples": 200,
    }
    return EvalConfig.model_validate(fields | overrides)


def make_segments(count: int = 12):
    return [
        make_segment(i, f"Source sentence number {i}.", f"Reperensya nga tudling {i} sa teksto.")
        for i in range(count)
    ]


class TestMetrics:
    def test_chrf_matches_sacrebleu(self):
        outputs = ["Asa ang merkado?", "Kumusta ka"]
        references = ["Asa ang tiyanggihan?", "Kumusta ka diha"]
        expected = CHRF(word_order=2).corpus_score(outputs, [references]).score
        assert metrics.chrf(metrics.chrf_stats(outputs, references)) == pytest.approx(expected)

    def test_empty_output_counts_as_a_miss(self):
        references = ["Asa ang tiyanggihan?", "Kumusta ka diha"]
        whole = metrics.chrf(metrics.chrf_stats(references, references))
        partial = metrics.chrf(metrics.chrf_stats([references[0], ""], references))
        assert whole == pytest.approx(100)
        assert partial < whole

    def test_interval_surrounds_the_score(self):
        segments = make_segments()
        stats = metrics.chrf_stats(
            [s.reference[:12] for s in segments], [s.reference for s in segments]
        )
        weights = metrics.resample_weights(len(segments), 200, "seed")
        interval = metrics.chrf_interval(stats, weights)
        assert interval.low <= interval.value <= interval.high
        assert interval.low < interval.high

    def test_resamples_are_repeatable_and_sum_to_the_set(self):
        first = metrics.resample_weights(10, 50, "seed")
        assert (first == metrics.resample_weights(10, 50, "seed")).all()
        assert (first != metrics.resample_weights(10, 50, "other")).any()
        assert (first.sum(axis=1) == 10).all()

    def test_a_model_against_itself_is_a_tie(self):
        segments = make_segments()
        references = [s.reference for s in segments]
        stats = metrics.chrf_stats([r[:10] for r in references], references)
        weights = metrics.resample_weights(len(segments), 200, "seed")
        interval = metrics.chrf_difference(stats, stats, weights)
        assert interval == (0, 0, 0)
        assert not interval.excludes_zero

    def test_clear_difference_excludes_zero(self):
        segments = make_segments(40)
        references = [s.reference for s in segments]
        better = metrics.chrf_stats(references, references)
        worse = metrics.chrf_stats([r[:8] for r in references], references)
        weights = metrics.resample_weights(len(segments), 200, "seed")
        assert metrics.chrf_difference(better, worse, weights).low > 0

    def test_mean_interval(self):
        values = np.array([1.0, 0.0, 1.0, 1.0])
        weights = metrics.resample_weights(4, 500, "seed")
        interval = metrics.mean_interval(values, weights)
        assert interval.value == 0.75
        assert 0 <= interval.low <= 0.75 <= interval.high <= 1

    def test_perfect_agreement(self):
        assert metrics.agreement([[1, 1], [3, 3], [5, 5]]) == 1

    def test_disagreement_scores_below_chance(self):
        assert metrics.agreement([[1, 5], [5, 1], [1, 5]]) < 0

    def test_known_alpha(self):
        # Worked by hand from the interval formula: observed 1, expected 66/30.
        assert metrics.agreement([[1, 2], [2, 3], [3, 4]]) == pytest.approx(6 / 11)

    def test_agreement_needs_two_scores(self):
        assert metrics.agreement([[3], [4]]) is None


class TestConfig:
    def test_baseline_file_is_valid(self):
        config = EvalConfig.from_toml(BASELINE)
        assert len(config.model_ids("compare")) == 3
        assert len(config.model_ids("base")) == 3

    def test_judge_cannot_share_a_family_with_a_candidate(self):
        with pytest.raises(ValueError, match="also wrote"):
            make_config(
                models=[
                    {"id": "anthropic/claude", "role": "compare"},
                    {"id": BASE, "role": "base"},
                ]
            )

    def test_both_roles_are_required(self):
        with pytest.raises(ValueError, match="at least one"):
            make_config(
                models=[{"id": TEACHER, "role": "compare"}, {"id": "x/y", "role": "compare"}]
            )

    def test_unknown_settings_fail(self):
        with pytest.raises(ValueError):
            make_config(surprise=1)


def openrouter(handler) -> translate.OpenRouter:
    return translate.OpenRouter(
        "key", {"x/thinks": "low"}, httpx.MockTransport(handler), wait=lambda _: None
    )


def success(text: str = "Hello", cost: float = 0.01) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": text}}], "usage": {"cost": cost}},
    )


class TestOpenRouter:
    def test_sends_the_apps_routing(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return success(" Kumusta \n")

        answer = openrouter(handler).complete("x/y", "prompt")
        assert answer == translate.Completion("Kumusta", 0.01)
        assert seen["provider"] == {"data_collection": "deny", "zdr": True}
        assert seen["reasoning"] == {"enabled": False}
        assert seen["max_tokens"] == translate.MAX_TOKENS

    def test_retries_rate_limits_and_server_errors(self):
        responses = [httpx.Response(429), httpx.Response(503), success()]
        assert openrouter(lambda _: responses.pop(0)).complete("x/y", "p").text == "Hello"

    def test_retries_network_errors(self):
        calls = []

        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                raise httpx.ConnectError("down")
            return success()

        assert openrouter(handler).complete("x/y", "p").text == "Hello"

    def test_gives_up_after_repeated_failures(self):
        with pytest.raises(translate.CompletionError, match="503"):
            openrouter(lambda _: httpx.Response(503)).complete("x/y", "p")

    def test_auth_failure_stops_the_run(self):
        with pytest.raises(translate.RequestRejected, match="HTTP 401"):
            openrouter(lambda _: httpx.Response(401)).complete("x/y", "p")

    def test_rejection_names_the_model_and_the_reason(self):
        body = {"error": {"message": "Reasoning is mandatory", "code": 400}}
        with pytest.raises(translate.RequestRejected, match="x/y: Reasoning is mandatory"):
            openrouter(lambda _: httpx.Response(400, json=body)).complete("x/y", "p")

    def test_reasoning_is_off_unless_a_model_needs_it(self):
        seen = []

        def handler(request):
            seen.append(json.loads(request.content))
            return success()

        client = openrouter(handler)
        client.complete("x/thinks", "p")
        client.complete("x/y", "p")
        assert seen[0]["reasoning"] == {"effort": "low"}
        assert seen[1]["reasoning"] == {"enabled": False}

    def test_missing_cost_stops_the_run(self):
        response = httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})
        with pytest.raises(KeyError):
            openrouter(lambda _: response).complete("x/y", "p")

    def test_empty_answer_is_a_failure(self):
        with pytest.raises(translate.CompletionError, match="empty"):
            openrouter(lambda _: success("  ")).complete("x/y", "p")


class FakeCompleter:
    def __init__(self, fail_on: str | None = None, cost: float = 0.01):
        self.calls: list[tuple[str, str]] = []
        self.fail_on = fail_on
        self.cost = cost

    def complete(self, model: str, prompt: str) -> translate.Completion:
        self.calls.append((model, prompt))
        if self.fail_on and self.fail_on in prompt:
            raise translate.CompletionError("broken")
        return translate.Completion(f"{model} says hi", self.cost)


class TestTranslate:
    def test_prompt_matches_the_app(self):
        segment = make_segment(0, "Hello.", "Kumusta.")
        assert translate.build_prompt(segment) == (
            "Translate the following text from English to Cebuano. Return only the translated "
            "text with no explanation or commentary.\n\nHello."
        )

    def test_records_failures_without_stopping(self, tmp_path):
        path = tmp_path / "out.jsonl"
        segments = make_segments(3)
        work = translate.missing_work(segments, [BASE], {})
        spent = translate.translate(work, FakeCompleter("number 1."), path, 5.0)
        records = translate.read_translations(path)
        assert spent == pytest.approx(0.02)
        assert records[(BASE, segments[1].id)].error == "broken"
        assert records[(BASE, segments[0].id)].output == f"{BASE} says hi"

    def test_rerun_fetches_only_what_is_missing_or_failed(self, tmp_path):
        path = tmp_path / "out.jsonl"
        segments = make_segments(3)
        translate.translate(
            translate.missing_work(segments, [BASE], {}), FakeCompleter("number 1."), path, 5.0
        )
        done = translate.read_translations(path)
        retry = translate.missing_work(segments, [BASE], done)
        assert [segment.id for _, segment in retry] == [segments[1].id]
        translate.translate(retry, FakeCompleter(), path, 5.0)
        assert translate.read_translations(path)[(BASE, segments[1].id)].output is not None

    def test_budget_stops_the_run_and_keeps_finished_work(self, tmp_path):
        path = tmp_path / "out.jsonl"
        work = translate.missing_work(make_segments(200), [BASE], {})
        completer = FakeCompleter(cost=1.0)
        with pytest.raises(translate.BudgetExceeded):
            translate.translate(work, completer, path, 2.5)
        assert len(completer.calls) <= 3 + translate.WORKERS
        assert len(translate.read_translations(path)) == len(completer.calls)

    def test_earlier_spend_counts_against_the_budget(self, tmp_path):
        work = translate.missing_work(make_segments(1), [BASE], {})
        with pytest.raises(translate.BudgetExceeded):
            translate.translate(work, FakeCompleter(cost=1.0), tmp_path / "o.jsonl", 2.5, 2.0)


def outputs_for(segments, left="left words", right="right words"):
    return {
        **{(BASE, s.id): f"{left} {i}" for i, s in enumerate(segments)},
        **{(TEACHER, s.id): f"{right} {i}" for i, s in enumerate(segments)},
    }


def verdict(segment, first, second, winner):
    return JudgeVerdict(segment_id=segment.id, first=first, second=second, winner=winner)


class TestJudge:
    def test_sample_is_stable_and_ignores_order(self):
        segments = make_segments(30)
        first = judge.choose_segments(segments, 5, "seed")
        assert first == judge.choose_segments(list(reversed(segments)), 5, "seed")
        assert first != judge.choose_segments(segments, 5, "other")

    def test_plans_both_orders(self):
        segments = make_segments(2)
        planned = judge.plan_comparisons(segments, [(BASE, TEACHER)], outputs_for(segments))
        assert len(planned) == 4
        assert {(c.first, c.second) for c in planned} == {(BASE, TEACHER), (TEACHER, BASE)}
        assert len({c.request_id for c in planned}) == 4

    def test_identical_and_failed_answers_cost_nothing(self):
        segments = make_segments(2)
        outputs = outputs_for(segments)
        outputs[(BASE, segments[0].id)] = outputs[(TEACHER, segments[0].id)]
        del outputs[(BASE, segments[1].id)]
        assert judge.plan_comparisons(segments, [(BASE, TEACHER)], outputs) == []

    def test_prompt_never_names_a_model(self):
        segments = make_segments(1)
        comparison = judge.plan_comparisons(segments, [(BASE, TEACHER)], outputs_for(segments))[0]
        prompt = judge.build_prompt(comparison)
        assert BASE not in prompt
        assert TEACHER not in prompt
        assert "left words 0" in prompt
        assert segments[0].reference not in prompt

    def test_letter_maps_to_the_model_shown_there(self):
        segments = make_segments(1)
        one, other = judge.plan_comparisons(segments, [(BASE, TEACHER)], outputs_for(segments))
        assert judge.to_verdict(one, judge.Answer("A")).winner == one.first
        assert judge.to_verdict(other, judge.Answer("A")).winner == other.first
        assert judge.to_verdict(one, judge.Answer(None)).winner is None

    def test_scores_wins_ties_and_splits(self):
        segments = make_segments(3)
        rows = [
            verdict(segments[0], BASE, TEACHER, BASE),
            verdict(segments[0], TEACHER, BASE, BASE),
            verdict(segments[1], BASE, TEACHER, BASE),
            verdict(segments[1], TEACHER, BASE, TEACHER),
            verdict(segments[2], BASE, TEACHER, TEACHER),
            verdict(segments[2], TEACHER, BASE, TEACHER),
        ]
        verdicts = {judge.judge_key(v): v for v in rows}
        scored = judge.score_pair(segments, BASE, TEACHER, outputs_for(segments), verdicts)
        assert scored.scores == [1, 0.5, 0]
        assert scored.split_orders == 1
        assert scored.unusable == 0

    def test_automatic_results_need_no_verdict(self):
        segments = make_segments(3)
        outputs = outputs_for(segments)
        outputs[(BASE, segments[0].id)] = outputs[(TEACHER, segments[0].id)]
        del outputs[(TEACHER, segments[1].id)]
        del outputs[(BASE, segments[2].id)]
        scored = judge.score_pair(segments, BASE, TEACHER, outputs, {})
        assert scored.scores == [0.5, 1, 0]

    def test_unanswered_sentences_are_counted_not_scored(self):
        segments = make_segments(1)
        rows = [
            verdict(segments[0], BASE, TEACHER, None),
            verdict(segments[0], TEACHER, BASE, BASE),
        ]
        verdicts = {judge.judge_key(v): v for v in rows}
        scored = judge.score_pair(segments, BASE, TEACHER, outputs_for(segments), verdicts)
        assert scored.scores == []
        assert scored.unusable == 1


def batch_result(request_id, text='{"better": "A"}', stop_reason="end_turn", kind="succeeded"):
    message = SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=100, output_tokens=7),
    )
    return SimpleNamespace(custom_id=request_id, result=SimpleNamespace(type=kind, message=message))


class FakeBatches:
    def __init__(self, results=None):
        self.created = []
        self.results_for = results or (lambda requests: [])
        self.polls = 0

    def create(self, requests):
        self.created.append(requests)
        return SimpleNamespace(id="batch-1")

    def retrieve(self, batch_id):
        self.polls += 1
        return SimpleNamespace(processing_status="ended" if self.polls > 1 else "in_progress")

    def results(self, batch_id):
        return self.results_for(self.created[-1] if self.created else [])


def fake_client(batches):
    return SimpleNamespace(messages=SimpleNamespace(batches=batches))


class TestBatchJudge:
    def comparisons(self):
        segments = make_segments(1)
        return judge.plan_comparisons(segments, [(BASE, TEACHER)], outputs_for(segments))

    def test_submits_polls_and_reads_answers(self, tmp_path):
        batches = FakeBatches(lambda reqs: [batch_result(r["custom_id"]) for r in reqs])
        client = judge.BatchJudge(
            fake_client(batches), "claude-opus-5-5", "low", tmp_path / "b.json", wait=lambda _: None
        )
        comparisons = self.comparisons()
        answers = client.decide(comparisons)
        request = batches.created[0][0]
        assert request["params"]["model"] == "claude-opus-5-5"
        assert request["params"]["output_config"]["effort"] == "low"
        assert len(answers) == 2
        assert answers[comparisons[0].request_id] == judge.Answer("A", 100, 7)
        assert batches.polls == 2

    def test_rerun_resumes_instead_of_paying_again(self, tmp_path):
        comparisons = self.comparisons()
        saved = tmp_path / "b.json"
        saved.write_text('{"id": "batch-old"}')
        batches = FakeBatches(lambda _: [batch_result(c.request_id) for c in comparisons])
        client = judge.BatchJudge(fake_client(batches), "m", "low", saved, wait=lambda _: None)
        assert len(client.decide(comparisons)) == 2
        assert batches.created == []

    @pytest.mark.parametrize(
        "result",
        [
            batch_result("x", stop_reason="refusal"),
            batch_result("x", stop_reason="max_tokens"),
            batch_result("x", kind="errored"),
            batch_result("x", kind="expired"),
            batch_result("x", text='{"better": "C"}'),
        ],
    )
    def test_unusable_results_give_no_letter(self, result):
        assert judge._answer_from(result).letter is None


def sheet_rows(segments, models=(BASE, TEACHER), round_name="r1", sentences=4, checks=1):
    outputs = {(m, s.id): f"output {models.index(m)} {s.id}" for m in models for s in segments}
    return rating.build_rows(segments, outputs, list(models), "seed", round_name, sentences, checks)


def write_scores(path, rows, score=lambda row: ("4", "3")):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(rating.HEADER)
        for row in rows:
            writer.writerow([row.row, row.source, row.translation, *score(row)])


def teacher_pairs(corpus: str, count: int) -> list:
    texts = [
        SourceText(id=f"{corpus}:{n}", corpus=corpus, document=None, text=f"{corpus} sentence {n}.")
        for n in range(count)
    ]
    answers = {
        (teaching.TEACHER, text.id): TranslationRecord(
            segment_id=text.id, model_id=teaching.TEACHER, output=f"{corpus} tudling {n}."
        )
        for n, text in enumerate(texts)
    }
    return teaching.to_events(texts, answers, "ceb")


class TestSampleSheet:
    def rows(self, size=6, checks=2, round_name="t1"):
        pairs = teacher_pairs("wikinews", 10) + teacher_pairs("tatoeba", 3)
        human = [make_reference(f"h{n}", text=f"Human {n}.") for n in range(4)]
        return rating.build_sample_rows(
            pairs, rating.pairs_from(human), "seed", round_name, size, checks
        )

    def test_draws_evenly_from_each_source(self):
        sampled = [row for row in self.rows() if row.check is None]
        sources = [row.segment_id.split(":")[-2] for row in sampled]
        assert sorted(sources) == ["tatoeba"] * 3 + ["wikinews"] * 3
        assert {row.model_id for row in sampled} == {teaching.TEACHER}
        assert all(" tudling " in row.translation for row in sampled)

    def test_checks_use_human_pairs_and_mismatched_answers(self):
        rows = self.rows()
        good = [row for row in rows if row.check == "good"]
        wrong = [row for row in rows if row.check == "wrong"]
        assert len(good) == len(wrong) == 2
        assert all(row.source.startswith("Human") for row in good)
        for row in wrong:
            assert row.translation != row.source.replace("sentence", "tudling")

    def test_sheet_hides_the_teacher_and_the_checks(self):
        sheet = rating.render_sheet(self.rows())
        for hidden in (teaching.TEACHER, "check:", "teacher-"):
            assert hidden not in sheet

    def test_same_pairs_but_a_new_order_each_round(self):
        first, second = self.rows(round_name="a"), self.rows(round_name="b")
        assert {r.segment_id for r in first} == {r.segment_id for r in second}
        assert [r.segment_id for r in first] != [r.segment_id for r in second]


class TestRating:
    def test_sheet_hides_who_wrote_each_row(self):
        sheet = rating.render_sheet(sheet_rows(make_segments()))
        assert sheet.startswith(",".join(rating.HEADER))
        for hidden in (BASE, TEACHER, "check:"):
            assert hidden not in sheet

    def test_row_ids_do_not_reveal_the_model(self):
        rows = sheet_rows(make_segments())
        assert all(len(row.row) == 10 and "/" not in row.row for row in rows)
        assert len({row.row for row in rows}) == len(rows)

    def test_same_sentences_but_a_new_order_each_round(self):
        segments = make_segments()
        first = sheet_rows(segments, round_name="a")
        second = sheet_rows(segments, round_name="b")
        assert {r.segment_id for r in first} == {r.segment_id for r in second}
        assert [r.segment_id for r in first] != [r.segment_id for r in second]

    def test_models_are_shuffled_together(self):
        models = [row.model_id for row in sheet_rows(make_segments(), checks=0)]
        assert models != sorted(models)

    def test_checks_are_mixed_in(self):
        rows = sheet_rows(make_segments(), checks=2)
        good = [r for r in rows if r.check == "good"]
        wrong = [r for r in rows if r.check == "wrong"]
        assert len(good) == len(wrong) == 2
        segments = {s.id: s for s in make_segments()}
        assert all(r.translation == segments[r.segment_id].reference for r in good)
        assert all(r.translation != segments[r.segment_id].reference for r in wrong)

    def test_failed_translations_are_left_out(self):
        segments = make_segments(1)
        rows = rating.build_rows(segments, {}, [BASE], "seed", "r", 1, 0)
        assert rows == []

    @pytest.mark.parametrize("text", ["=1+1", "+63 917", "-dash", "@home"])
    def test_cells_cannot_run_as_formulas(self, text):
        row = rating.SheetRow("r", text, text, "s", BASE, None)
        cells = next(csv.reader(rating.render_sheet([row]).splitlines()[1:]))
        assert cells[1] == f"'{text}"
        assert cells[2] == f"'{text}"

    def test_import_joins_scores_to_models(self, tmp_path):
        rows = sheet_rows(make_segments())
        path = tmp_path / "scored.csv"
        write_scores(path, rows)
        imported = rating.import_sheet(path, rating.key_entries(rows), "rater-1", "r1")
        assert imported.blank == 0
        assert len(imported.ratings) == len(rows)
        first = next(r for r in imported.ratings if r.check is None)
        assert first.model_id in (BASE, TEACHER)
        assert (first.adequacy, first.fluency) == (4, 3)

    def test_blank_rows_are_counted(self, tmp_path):
        rows = sheet_rows(make_segments())
        path = tmp_path / "scored.csv"
        write_scores(path, rows, lambda row: ("", "") if row == rows[0] else ("4", "4"))
        imported = rating.import_sheet(path, rating.key_entries(rows), "rater-1", "r1")
        assert imported.blank == 1

    @pytest.mark.parametrize("bad", [("6", "3"), ("0", "3"), ("4", ""), ("x", "3"), ("3.5", "3")])
    def test_bad_scores_are_rejected(self, tmp_path, bad):
        rows = sheet_rows(make_segments())
        path = tmp_path / "scored.csv"
        write_scores(path, rows, lambda row: bad)
        with pytest.raises(ValueError, match="whole number"):
            rating.import_sheet(path, rating.key_entries(rows), "r", "r1")

    def test_foreign_rows_are_rejected(self, tmp_path):
        rows = sheet_rows(make_segments())
        path = tmp_path / "scored.csv"
        write_scores(path, rows)
        key = rating.key_entries(sheet_rows(make_segments(), round_name="other"))
        with pytest.raises(ValueError, match="not in the key"):
            rating.import_sheet(path, key, "r", "r1")

    def test_missing_rows_are_rejected(self, tmp_path):
        rows = sheet_rows(make_segments())
        path = tmp_path / "scored.csv"
        write_scores(path, rows[:-1])
        with pytest.raises(ValueError, match="missing"):
            rating.import_sheet(path, rating.key_entries(rows), "r", "r1")

    def test_excel_byte_order_mark_is_accepted(self, tmp_path):
        rows = sheet_rows(make_segments())
        path = tmp_path / "scored.csv"
        write_scores(path, rows)
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
        assert rating.import_sheet(path, rating.key_entries(rows), "r", "r1").ratings

    def test_a_row_id_that_lost_its_leading_zeros_is_restored(self, tmp_path):
        rows = sheet_rows(make_segments())
        renamed = [rows[0]._replace(row="0040379485"), *rows[1:]]
        path = tmp_path / "scored.csv"
        write_scores(path, renamed)
        text = path.read_text().replace("0040379485", "40379485", 1)
        path.write_text(text)
        imported = rating.import_sheet(path, rating.key_entries(renamed), "r", "r1")
        assert len(imported.ratings) == len(renamed)

    def test_careless_rounds_are_dropped(self):
        def score(check, adequacy, rater="careful"):
            return HumanRating(
                segment_id="s",
                model_id=BASE,
                rater_id=rater,
                round="r",
                adequacy=adequacy,
                fluency=3,
                check=check,
            )

        careful = [score("good", 5), score("wrong", 1), score(None, 4)]
        careless = [
            score("good", 1, "rushed"),
            score("wrong", 5, "rushed"),
            score(None, 4, "rushed"),
        ]
        assert rating.check_pass_rate(careful) == 1
        assert rating.check_pass_rate(careless) == 0
        assert rating.trusted_ratings(careful + careless, 0.8) == careful


def make_inputs(segments, base_output, teacher_output=None, **overrides) -> report.EvalInputs:
    config = overrides.pop("config", make_config())
    teacher_output = teacher_output or (lambda s: s.reference)
    records = {}
    for model, output in ((BASE, base_output), (TEACHER, teacher_output)):
        for segment in segments:
            text = output(segment)
            records[(model, segment.id)] = TranslationRecord(
                segment_id=segment.id,
                model_id=model,
                output=text,
                error=None if text else "broken",
                cost_usd=0.001 if text else 0,
            )
    return report.EvalInputs(config, segments, records, **overrides)


class TestReport:
    def test_finds_headroom(self):
        segments = make_segments(40)
        built = report.build_report(make_inputs(segments, lambda s: s.reference[:8]))
        assert built["best_compare"] == TEACHER
        assert built["headroom"][0]["has_headroom"] is True
        assert built["recommended_base"] == BASE
        assert built["models"][0]["model"] == TEACHER
        assert built["partial"] is False

    def test_no_headroom_when_the_base_matches_the_teachers(self):
        segments = make_segments(40)
        built = report.build_report(make_inputs(segments, lambda s: s.reference))
        assert built["recommended_base"] is None
        assert "No candidate base" in report.render_html(built)

    def test_a_candidate_report_shows_its_gain_over_the_model_it_must_beat(self):
        segments = make_segments(40)
        config = make_config(purpose="candidate")
        inputs = make_inputs(
            segments, lambda s: s.reference, lambda s: s.reference[:8], config=config
        )
        built = report.build_report(inputs)
        assert built["candidate"]["model"] == BASE
        assert built["candidate"]["against"] == TEACHER
        assert built["candidate"]["chrf_gain"]["low"] > 0
        assert built["candidate"]["judge_win_rate"] is None
        page = report.render_html(built)
        assert "chrF++ gain +" in page
        assert "better." in page
        assert "The judge has not run yet." in page
        assert "Headroom" not in page
        assert "Worst sentences against the base model" in page

    def test_a_candidate_within_its_range_is_a_tie(self):
        segments = make_segments(40)
        config = make_config(purpose="candidate")
        built = report.build_report(make_inputs(segments, lambda s: s.reference, config=config))
        assert "a tie." in report.render_html(built)

    def test_a_candidate_run_meets_exactly_one_model(self):
        with pytest.raises(ValueError, match="one base model and one compare model"):
            make_config(
                purpose="candidate",
                models=[
                    {"id": TEACHER, "role": "compare"},
                    {"id": "google/other", "role": "compare"},
                    {"id": BASE, "role": "base"},
                ],
            )

    def test_failures_count_against_a_model(self):
        segments = make_segments(10)
        built = report.build_report(
            make_inputs(segments, lambda s: s.reference if "1" not in s.id[-1] else None)
        )
        row = next(m for m in built["models"] if m["model"] == BASE)
        assert row["failed"] == 1
        assert row["chrf"]["value"] < 100

    def test_a_runaway_answer_counts_as_failed(self):
        segments = make_segments(20)
        inputs = make_inputs(segments, lambda s: s.reference[:8])
        runaway = make_inputs(
            segments,
            lambda s: s.reference[:8],
            lambda s: "human " * 5000 if s == segments[0] else s.reference,
        )
        assert (TEACHER, segments[0].id) not in report.stored_outputs(runaway)
        built = report.build_report(runaway)
        row = next(m for m in built["models"] if m["model"] == TEACHER)
        assert (row["failed"], row["runaway"]) == (1, 1)
        assert row["chrf"]["value"] > 90
        assert report.build_report(inputs)["best_compare"] == TEACHER

    def test_every_model_gets_the_same_runaway_rule(self):
        segments = make_segments(4)
        long_answer = "x" * (len(segments[0].source) * 5 + 1)
        inputs = make_inputs(segments, lambda s: long_answer, lambda s: long_answer)
        assert report.stored_outputs(inputs) == {}

    def test_an_answer_at_the_limit_is_kept(self):
        segments = make_segments(1)
        at_limit = "x" * (len(segments[0].source) * 5)
        inputs = make_inputs(segments, lambda s: at_limit)
        assert (BASE, segments[0].id) in report.stored_outputs(inputs)

    def test_flags_partial_runs(self):
        segments = make_segments(10)
        inputs = make_inputs(segments[:4], lambda s: s.reference)
        partial = report.EvalInputs(inputs.config, segments, inputs.translations)
        built = report.build_report(partial)
        assert built["partial"] is True
        assert "Do not cite" in report.render_html(built)

    def test_no_translations_is_an_error(self):
        with pytest.raises(ValueError, match="no translations"):
            report.build_report(report.EvalInputs(make_config(), make_segments(2), {}))

    def test_judge_win_rate_in_report(self):
        segments = make_segments(20)
        config = make_config(judge={"sentences": 20})
        verdicts = {}
        for segment in segments:
            for first, second in ((BASE, TEACHER), (TEACHER, BASE)):
                found = verdict(segment, first, second, BASE)
                verdicts[judge.judge_key(found)] = found
        built = report.build_report(
            make_inputs(segments, lambda s: "other", config=config, verdicts=verdicts)
        )
        pair = built["judge"]["pairs"][0]
        assert pair["base_win_rate"]["value"] == 1
        assert pair["sentences"] == 20

    def test_partial_run_still_shows_the_judge(self):
        segments = make_segments(30)
        covered = segments[:3]
        verdicts = {}
        for segment in covered:
            for first, second in ((BASE, TEACHER), (TEACHER, BASE)):
                found = verdict(segment, first, second, TEACHER)
                verdicts[judge.judge_key(found)] = found
        inputs = make_inputs(covered, lambda s: "other")
        partial = report.EvalInputs(inputs.config, segments, inputs.translations, verdicts)
        pairs = report.build_report(partial)["judge"]["pairs"]
        assert pairs[0]["sentences"] == 3
        assert pairs[0]["base_win_rate"]["value"] == 0

    def test_human_section(self):
        segments = make_segments(20)
        ratings = [
            HumanRating(
                segment_id=s.id,
                model_id=model,
                rater_id=rater,
                round="r",
                adequacy=score,
                fluency=score,
            )
            for s in segments
            for model, score in ((BASE, 2), (TEACHER, 5))
            for rater in ("one", "two")
        ]
        built = report.build_report(make_inputs(segments, lambda s: "x", ratings=ratings))
        models = {row["model"]: row for row in built["human"]["models"]}
        assert models[TEACHER]["adequacy"]["value"] == 5
        assert models[BASE]["fluency"]["value"] == 2
        assert built["human"]["raters"] == ["one", "two"]
        assert built["human"]["agreement"]["adequacy_between_raters"] == 1
        assert "Human ratings" in report.render_html(built)

    def test_html_escapes_model_output(self):
        segments = make_segments(12)
        built = report.build_report(make_inputs(segments, lambda s: "<script>alert(1)</script>"))
        page = report.render_html(built)
        assert "<script>" not in page
        assert "&lt;script&gt;" in page


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    data = tmp_path / "data"
    segments = make_segments(30)
    write_jsonl(data / "eval" / "test-set.jsonl", segments)
    config = tmp_path / "eval.toml"
    config.write_text(
        'name = "test-run"\neval_set = "test-set"\nresamples = 100\n'
        f'[[models]]\nid = "{TEACHER}"\nrole = "compare"\n'
        f'[[models]]\nid = "{BASE}"\nrole = "base"\n'
        "[judge]\nsentences = 5\n[rating]\nsentences = 4\nchecks = 1\n",
        encoding="utf-8",
    )
    completer = FakeCompleter()
    monkeypatch.setattr(translate, "OpenRouter", lambda *_args: completer)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    return SimpleNamespace(data=data, config=config, completer=completer, tmp=tmp_path)


def cli(*args: object) -> str:
    result = runner.invoke(app, [str(arg) for arg in args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


class TestCommands:
    def common(self, workspace):
        return ("--config", workspace.config, "--data-dir", workspace.data)

    def test_translate_sends_nothing_without_yes(self, workspace):
        output = cli("eval", "translate", *self.common(workspace))
        assert "60 requests" in output
        assert "Nothing was sent" in output
        assert workspace.completer.calls == []

    def test_translate_needs_a_key(self, workspace, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY")
        result = runner.invoke(
            app,
            [
                "eval",
                "translate",
                "--yes",
                "--config",
                str(workspace.config),
                "--data-dir",
                str(workspace.data),
            ],
        )
        assert result.exit_code == 1
        assert "OPENROUTER_API_KEY" in result.output

    def test_limit_then_report_is_marked_partial(self, workspace):
        cli("eval", "translate", "--limit", 3, "--yes", *self.common(workspace))
        assert len(workspace.completer.calls) == 6
        output = cli("report", *self.common(workspace))
        assert "partial: 3 of 30" in output
        assert (workspace.data / "runs" / "test-run" / "report.html").exists()

    def test_budget_stop_exits_with_an_error(self, workspace):
        workspace.completer.cost = 100.0
        result = runner.invoke(
            app,
            [
                "eval",
                "translate",
                "--yes",
                "--config",
                str(workspace.config),
                "--data-dir",
                str(workspace.data),
            ],
        )
        assert result.exit_code == 1
        assert "Finished work is saved" in result.output

    def test_judge_shows_the_plan_without_yes(self, workspace):
        cli("eval", "translate", "--yes", *self.common(workspace))
        output = cli("eval", "judge", *self.common(workspace))
        assert "0 comparisons" in output or "comparisons on 5 sentences" in output
        assert "Nothing was sent" in output

    def test_rating_round_trip(self, workspace):
        cli("eval", "translate", "--yes", *self.common(workspace))
        cli("rate", "export", "--round", "m2-a", *self.common(workspace))
        directory = workspace.data / "ratings" / "m2-a"
        key = json.loads((directory / "key.json").read_text())
        rows = list(csv.DictReader((directory / "sheet.csv").open(encoding="utf-8")))
        assert len(rows) == len(key) == 10
        for row in rows:
            entry = key[row["row"]]
            bad = entry["check"] == "wrong"
            row["adequacy"], row["fluency"] = ("1", "1") if bad else ("5", "4")
        scored = workspace.tmp / "scored.csv"
        with scored.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rating.HEADER)
            writer.writeheader()
            writer.writerows(rows)
        output = cli(
            "rate",
            "import",
            scored,
            "--round",
            "m2-a",
            "--rater",
            "rater-1",
            *self.common(workspace),
        )
        assert "hidden checks passed: 100% (ok)" in output
        assert len(read_jsonl(directory / "ratings-rater-1.jsonl", HumanRating)) == 10
        cli("report", *self.common(workspace))
        built = json.loads((workspace.data / "runs" / "test-run" / "report.json").read_text())
        assert built["human"]["raters"] == ["rater-1"]

    def test_two_runs_on_the_same_sentences_share_one_sheet(self, workspace):
        cli("eval", "translate", "--yes", *self.common(workspace))
        candidate = workspace.tmp / "candidate.toml"
        candidate.write_text(
            'name = "cand-run"\npurpose = "candidate"\neval_set = "test-set"\n'
            "resamples = 100\n"
            '[[models]]\nid = "flywheel/cand"\nrole = "base"\nhost = "modal"\n'
            'weights = "run:cand"\n'
            '[[models]]\nid = "modal/base"\nrole = "compare"\nhost = "modal"\n'
            'weights = "hf:Org/Base"\n'
            "[judge]\nsentences = 5\n[rating]\nsentences = 4\nchecks = 1\n",
            encoding="utf-8",
        )
        segments = read_jsonl(workspace.data / "eval" / "test-set.jsonl", EvalSegment)
        write_jsonl(
            workspace.data / "runs" / "cand-run" / "translations.jsonl",
            [
                TranslationRecord(segment_id=s.id, model_id=model, output=f"{model} {s.id}")
                for model in ("flywheel/cand", "modal/base")
                for s in segments
            ],
        )
        both = ("--config", workspace.config, "--config", candidate)
        output = cli("rate", "export", "--round", "m2-b", *both, "--data-dir", workspace.data)
        assert "wrote 18 rows" in output
        key = json.loads((workspace.data / "ratings" / "m2-b" / "key.json").read_text())
        assert {entry["model_id"] for entry in key.values()} >= {TEACHER, BASE, "flywheel/cand"}

        other = workspace.tmp / "other.toml"
        other.write_text(candidate.read_text().replace("sentences = 4", "sentences = 5"))
        result = runner.invoke(
            app,
            [
                "rate",
                "export",
                "--round",
                "x",
                "--config",
                str(workspace.config),
                "--config",
                str(other),
                "--data-dir",
                str(workspace.data),
            ],
        )
        assert "rates different sentences" in result.output


# --- self-hosted models on Modal ---


class TestSelfHosted:
    def test_a_modal_model_needs_weights_and_only_it_takes_them(self):
        with pytest.raises(ValueError, match="needs weights"):
            ModelSpec(id="flywheel/m", role="base", host="modal")
        with pytest.raises(ValueError, match="needs weights"):
            ModelSpec(id="qwen/m", role="base", weights="hf:Qwen/Qwen3.5-9B")
        with pytest.raises(ValueError, match="OpenRouter models only"):
            ModelSpec(
                id="flywheel/m", role="base", host="modal", weights="run:x", reasoning_effort="low"
            )
        with pytest.raises(ValueError):
            ModelSpec(id="flywheel/m", role="base", host="modal", weights="s3:bucket")

    def test_weights_have_one_folder_each(self):
        base = ModelSpec(id="modal/q", role="compare", host="modal", weights="hf:Qwen/Qwen3.5-9B")
        trained = ModelSpec(id="flywheel/q", role="base", host="modal", weights="run:q-sft-1")
        assert base.weights_key == "hf--Qwen--Qwen3.5-9B"
        assert trained.weights_key == "q-sft-1"

    def test_a_call_starts_with_the_weights_source_and_every_prompt(self, monkeypatch):
        spawned = []

        class Evaluate:
            def spawn(self, *args, **kwargs):
                spawned.append((args, kwargs))
                return SimpleNamespace(object_id="fc-1")

        monkeypatch.setattr(modal_host.app, "deploy", lambda: None)
        monkeypatch.setattr(modal_host, "evaluate", Evaluate())
        trained = ModelSpec(id="flywheel/q", role="base", host="modal", weights="run:q-sft-1")
        base = ModelSpec(id="modal/q", role="compare", host="modal", weights="hf:Qwen/Qwen3.5-9B")
        assert (
            hosted.start_on_modal(trained, make_segments(2), "https://signed.example/w") == "fc-1"
        )
        hosted.start_on_modal(base, make_segments(1), None)

        (key, prompts), source = spawned[0]
        assert key == "q-sft-1"
        assert len(prompts) == 2
        assert source == {"url": "https://signed.example/w"}
        assert spawned[1][0][0] == "hf--Qwen--Qwen3.5-9B"
        assert spawned[1][1] == {"repo": "Qwen/Qwen3.5-9B"}

    def fake_call(self, monkeypatch, outcome):
        def get():
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(modal.FunctionCall, "from_id", lambda call_id: SimpleNamespace(get=get))

    def test_records_split_the_gpu_time_and_keep_empty_answers_as_failures(self, monkeypatch):
        answers = [
            modal_host.Generation("Maayong buntag.", "stop"),
            modal_host.Generation("", "stop"),
        ]
        self.fake_call(monkeypatch, (answers, 100.0))
        spec = ModelSpec(id="flywheel/q", role="base", host="modal", weights="run:q-sft-1")
        records = hosted.collect_from_modal("fc-1", spec, make_segments(2))
        assert records[0].output == "Maayong buntag."
        assert records[1].error == "empty answer"
        assert records[0].cost_usd == pytest.approx(50 * modal_host.USD_PER_SECOND)

    @pytest.mark.parametrize(
        ("error", "kind"),
        [
            (ConnectionResetError("reset"), hosted.StillRunning),
            (modal.exception.ConnectionError("lost"), hosted.StillRunning),
            (modal.exception.RemoteError("cancelled"), hosted.HostError),
            (ValueError("vLLM could not load the model"), hosted.HostError),
        ],
    )
    def test_a_lost_connection_is_told_apart_from_a_failed_call(self, monkeypatch, error, kind):
        self.fake_call(monkeypatch, error)
        spec = ModelSpec(id="modal/q", role="compare", host="modal", weights="hf:Qwen/Qwen3.5-9B")
        with pytest.raises(kind):
            hosted.collect_from_modal("fc-1", spec, make_segments(1))

    def test_a_modal_refusal_is_one_line(self, monkeypatch):
        def refuse():
            raise modal.exception.InvalidError(
                "Please add a payment method to use L4 GPU functions."
            )

        monkeypatch.setattr(modal_host.app, "deploy", refuse)
        spec = ModelSpec(id="modal/q", role="compare", host="modal", weights="hf:Qwen/Qwen3.5-9B")
        with pytest.raises(hosted.HostError, match="InvalidError: Please add a payment method"):
            hosted.start_on_modal(spec, make_segments(1), None)

    @pytest.fixture
    def hosted_workspace(self, workspace, monkeypatch):
        workspace.config.write_text(
            'name = "test-run"\neval_set = "test-set"\nresamples = 100\nmax_cost_usd = 1.0\n'
            '[[models]]\nid = "modal/base"\nrole = "compare"\nhost = "modal"\n'
            'weights = "hf:Qwen/Qwen3.5-9B"\n'
            '[[models]]\nid = "flywheel/trained"\nrole = "base"\nhost = "modal"\n'
            'weights = "run:trained-1"\n'
            "[judge]\nsentences = 5\n",
            encoding="utf-8",
        )
        state = workspace.data / "training" / "trained-1" / "state.json"
        state.parent.mkdir(parents=True)
        state.write_text(
            json.dumps(
                {
                    "name": "trained-1",
                    "run_config": "configs/runs/trained-1.toml",
                    "run_config_hash": "h",
                    "dataset": "d",
                    "training_file_sha256": "s",
                    "lines": 1,
                    "skipped": {},
                    "job_id": "ft-1",
                    "status": "completed",
                }
            )
        )
        workspace.started = []
        workspace.collected = []
        workspace.collect_error = None
        segments_of = {}

        def start_on_modal(spec, segments, url):
            call_id = f"fc-{len(workspace.started) + 1}"
            workspace.started.append((spec.id, len(segments), url))
            segments_of[call_id] = segments
            return call_id

        def collect_from_modal(call_id, spec, segments):
            workspace.collected.append((call_id, spec.id, len(segments)))
            if workspace.collect_error is not None:
                raise workspace.collect_error
            return [
                TranslationRecord(
                    segment_id=s.id, model_id=spec.id, output=f"{spec.id} {s.id}", cost_usd=0.001
                )
                for s in segments
            ]

        class FakeTogether:
            def download_url(self, job_id):
                return f"https://signed.example/{job_id}"

        monkeypatch.setattr(hosted, "start_on_modal", start_on_modal)
        monkeypatch.setattr(hosted, "collect_from_modal", collect_from_modal)
        monkeypatch.setattr(hosted, "worst_case_usd", lambda sentences=None: 0.4)
        monkeypatch.setattr(cli_module, "_together", FakeTogether)
        monkeypatch.delenv("OPENROUTER_API_KEY")
        return workspace

    def translate(self, ws, *extra):
        return runner.invoke(
            app,
            ["eval", "translate", "--yes", "--config", str(ws.config), "--data-dir", str(ws.data)]
            + [str(arg) for arg in extra],
        )

    def test_translate_runs_each_model_once_without_an_openrouter_key(self, hosted_workspace):
        ws = hosted_workspace
        common = ("--config", ws.config, "--data-dir", ws.data)
        assert "at most $0.40" in cli("eval", "translate", *common)
        assert ws.started == []
        output = cli("eval", "translate", "--yes", *common)
        assert ws.started == [
            ("modal/base", 30, None),
            ("flywheel/trained", 30, "https://signed.example/ft-1"),
        ]
        assert "$0.06 spent in total, 0 failed" in output
        cli("eval", "translate", "--yes", *common)
        assert len(ws.started) == 2
        assert ws.completer.calls == []
        assert json.loads((ws.data / "runs" / "test-run" / "modal-calls.json").read_text()) == {}

    def test_a_lost_connection_is_collected_by_the_next_run(self, hosted_workspace):
        ws = hosted_workspace
        ws.collect_error = hosted.StillRunning("ConnectionError: lost")
        result = self.translate(ws, "--limit", 3)
        assert result.exit_code == 1
        assert "carries on there as fc-1" in result.output
        assert "Traceback" not in result.output

        ws.collect_error = None
        result = self.translate(ws)
        assert result.exit_code == 0, result.output
        assert "collecting fc-1" in result.output
        assert ws.collected[1] == ("fc-1", "modal/base", 3)
        assert ws.started[1] == ("modal/base", 27, None)
        records = translate.read_translations(ws.data / "runs" / "test-run" / "translations.jsonl")
        assert len(records) == 60

    def test_a_failed_call_is_dropped_so_the_next_run_starts_again(self, hosted_workspace):
        ws = hosted_workspace
        ws.collect_error = hosted.HostError("RemoteError: cancelled")
        result = self.translate(ws)
        assert result.exit_code == 1
        assert "stopped: Modal said RemoteError: cancelled." in result.output
        ws.collect_error = None
        assert self.translate(ws).exit_code == 0
        assert [call[0] for call in ws.started] == ["modal/base", "modal/base", "flywheel/trained"]

    def test_translate_reports_a_modal_refusal(self, hosted_workspace, monkeypatch):
        def refuse(spec, segments, url):
            raise hosted.HostError("InvalidError: Please add a payment method.")

        monkeypatch.setattr(hosted, "start_on_modal", refuse)
        result = self.translate(hosted_workspace)
        assert result.exit_code == 1
        assert "stopped: Modal said InvalidError: Please add a payment method." in result.output
        assert "Traceback" not in result.output

    def test_translate_refuses_a_model_the_budget_cannot_cover(self, hosted_workspace, monkeypatch):
        monkeypatch.setattr(hosted, "worst_case_usd", lambda sentences=None: 5.0)
        result = self.translate(hosted_workspace)
        assert result.exit_code == 1
        assert "could cost up to $5.00" in result.output
        assert hosted_workspace.started == []
