import json
from pathlib import Path
import shutil
import sys

import pytest

from evidence_lab import e2e_round2 as evaluation


def test_full_page_context_and_document_scope():
    query = "What is the value?"
    calls = []
    def search(text, **options):
        calls.append((text, options))
        return [{"doc_id": "target.pdf", "page": 2, "chunk_id": "p2c0"}]

    rows = {("target.pdf", 2): "First chunk and the rest of the page."}
    row = {"doc_id": "target.pdf", "question": query, "source_row": 1}
    ranks = evaluation.rank_pages(search, row)
    assert calls == [(query, {"doc_id": "target.pdf", "top_k": 30, "method": "hybrid"})]
    messages = evaluation.answer_messages(row, ranks, rows)
    assert rows["target.pdf", 2] in messages[1]["content"]


def completion(content):
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


def test_extraction_accepts_lists_and_distinguishes_failure():
    source = completion('{"answer":["first","second"],"citations":["S1"],"abstained":false}')
    assert evaluation.read_answer(source, 1) == ("answered", ["first", "second"])
    assert evaluation.extract_prediction(completion(
        "Extracted answer: ['first', 'second']\nAnswer format: List"
    )) == "['first', 'second']"
    assert evaluation.extract_prediction(completion("Failed")) is None


def test_cited_pages_use_ranked_sources_and_deduplicate():
    response = completion('{"answer":["a","b"],"citations":["S3","S1","S1"],"abstained":false}')
    assert evaluation.cited_pages(response, [17, 1, 8]) == {17, 8}
    row = {"doc_id": "target.pdf", "pages": [17, 1, 8], "gold_pages": [1]}
    item = {"answerable": True, "status": "answered", "response": response, "any_gold": True, "score": 1}
    counts = evaluation.citation_counts({1: row}, {1: item})
    assert counts["full_credit_review"][0]["cited_pages"] == [8, 17]


@pytest.mark.parametrize("content", [
    "not JSON",
    '{"answer":"ok","citations":["S0"],"abstained":false}',
    '{"answer":"ok","citations":["S1","S3"],"abstained":false}',
    '{"answer":"ok","citations":"S1","abstained":false}',
    '{"answer":"Not answerable","citations":[],"abstained":true}',
    '{"answer":"Not answerable","citations":["S1"],"abstained":false}',
])
def test_cited_pages_exclude_invalid_answers_and_refusals(content):
    assert evaluation.cited_pages(completion(content), [17, 8]) is None


@pytest.mark.parametrize("values", [["Not answerable"], ["Not answerable", "  NOT ANSWERABLE "]])
def test_cited_list_refusal_is_invalid(values):
    response = completion(json.dumps({"answer": values, "citations": ["S1"], "abstained": False}))
    assert evaluation.read_answer(response, 1) == ("invalid", None)
    assert evaluation.cited_pages(response, [17]) is None


def test_citation_report_rejects_changed_rankings(tmp_path):
    saved = shutil.copytree(evaluation.REPORT, tmp_path / "saved")
    path = saved / "baseline-retrieval.jsonl"
    rankings = evaluation.metrics.row_index(path)
    pages = rankings[130]["pages"]
    pages[0], pages[3] = pages[3], pages[0]
    with path.open("w", encoding="utf-8") as stream:
        for row in rankings.values():
            evaluation.v1.append_row(stream, row)
    with pytest.raises(ValueError):
        evaluation.citation_report(saved)


def test_saved_citation_report_includes_reused_contexts(tmp_path, monkeypatch, capsys):
    shutil.copytree(evaluation.REPORT, tmp_path / "saved")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["e2e_round2", "citations", "--run", "saved"])
    monkeypatch.setattr(evaluation, "run_live", lambda *args, **kwargs: pytest.fail("live run"))

    def snapshot():
        return {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}

    before = snapshot()
    evaluation.main()
    assert snapshot() == before
    report = json.loads(capsys.readouterr().out)
    fields = ("answered", "retrieved_any", "cited_any", "cited_all", "missed_available",
              "full_credit_missed_available")
    assert {phase: tuple(data[field] for field in fields) for phase, data in report.items()} == {
        "baseline": (526, 453, 400, 282, 53, 12),
        "vision": (366, 296, 271, 183, 25, 7),
        "decomposed": (190, 170, 149, 32, 21, 3),
    }
    review_ids = {
        "baseline": [66, 130, 200, 353, 373, 518, 543, 679, 815, 919, 968, 1054],
        "vision": [167, 438, 543, 756, 866, 926, 927],
        "decomposed": [433, 582, 760],
    }
    for phase, data in report.items():
        missed = data["missed_source_rows"]
        assert missed == sorted(set(missed))
        assert len(missed) == data["missed_available"]
        review = data["full_credit_review"]
        assert len(review) == data["full_credit_missed_available"]
        assert [entry["source_row"] for entry in review] == review_ids[phase]
        for entry in review:
            assert set(entry) == {
                "source_row", "doc_id", "gold_pages", "retrieved_gold_pages", "cited_pages",
            }
            assert entry["source_row"] in missed
            assert len(entry["cited_pages"]) == len(set(entry["cited_pages"]))
    assert {
        "source_row": 679, "doc_id": "ISEP_student_handbook_2020.pdf",
        "gold_pages": [3, 4, 5], "retrieved_gold_pages": [5, 4], "cited_pages": [22],
    } in report["baseline"]["full_credit_review"]
    assert {
        "source_row": 968, "doc_id": "2312.04350v3.pdf",
        "gold_pages": [2], "retrieved_gold_pages": [2], "cited_pages": [7, 6],
    } in report["baseline"]["full_credit_review"]
    assert {
        "source_row": 760, "doc_id": "2210.02442v1.pdf",
        "gold_pages": [2, 16, 20], "retrieved_gold_pages": [20], "cited_pages": [4, 21],
    } in report["decomposed"]["full_credit_review"]
    assert report["decomposed"]["missed_source_rows"] == [
        105, 108, 136, 167, 188, 190, 199, 250, 309, 433, 451, 582, 631, 652, 656, 674,
        716, 723, 760, 818, 966,
    ]


def test_preflight_budget_refuses_overspend():
    with pytest.raises(ValueError, match="budget"):
        evaluation.check_budget(1, 2, 2.5)


def test_page_reassembly_does_not_duplicate_overlap():
    rows = [
        {"doc_id": "d", "page": 1, "text": "a b c"},
        {"doc_id": "d", "page": 1, "text": "c d e"},
        {"doc_id": "d", "page": 2, "text": "f g"},
    ]
    assert evaluation.page_texts(rows, 1) == {("d", 1): "a b c d e", ("d", 2): "f g"}


def test_sample_stable_under_input_reordering():
    rows = [{"source_row": i} for i in range(20)]
    assert evaluation.sample_ids(rows, 4, "review") == evaluation.sample_ids(rows[::-1], 4, "review")
    assert len(set(evaluation.sample_ids(rows, 4, "review"))) == 4
    assert evaluation.sample_ids(rows, 4, "review") != evaluation.sample_ids(rows, 4, "another seed")


def test_cost_estimate_includes_image_tokens_and_completion_cap():
    prices = {"prompt": .075, "completion": .20}
    messages = [{"role": "user", "content": "\u00fc"}]
    text_bytes = len(json.dumps(messages, ensure_ascii=False).encode("utf-8"))
    expected = ((text_bytes + 512 + 10_000) * .075 + 256 * .20) / 1e6
    assert evaluation.estimate_cost(messages, prices, images=1) == expected


def test_verify_rejects_tampered_metrics(tmp_path, monkeypatch):
    fresh = {"benchmark_score": .5}
    monkeypatch.setattr(evaluation, "replay", lambda folder: fresh)
    path = tmp_path / "metrics.json"
    path.write_text('{"benchmark_score": 0.5}', encoding="utf-8")
    assert evaluation.verify(tmp_path) == fresh
    path.write_text('{"benchmark_score": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        evaluation.verify(tmp_path)


def test_historical_run_still_verifies():
    v1 = evaluation.v1
    manifest = Path(v1.SAMPLE)
    metrics = v1.verify(manifest.parent, manifest)
    assert metrics["requests"] == 59


def test_saved_stage_rejects_missing_outputs(tmp_path):
    (tmp_path / "baseline-answers.jsonl").touch()
    (tmp_path / "baseline-answers.stage.json").write_text(
        '{"status":"completed","planned_requests":1}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Saved outputs"):
        evaluation.metrics.phase_inputs(tmp_path, "baseline", {1})


def test_subquery_ranks_use_rrf_and_deduplicate_the_original_query():
    ranks = {"whole": [7, 8, 2], "part": [2, 3, 8]}

    def search(query, **options):
        return [{"doc_id": "target", "page": page} for page in ranks[query]]

    row = {"doc_id": "target", "question": "whole"}
    assert evaluation.rank_pages(search, row, ["WHOLE", "part"]) == [2, 8, 7, 3]


def test_f1_uses_fractional_credit_and_all_non_refusal_predictions():
    items = [
        {"score": .75, "answerable": True, "prediction": "x", "status": "answered",
         "any_gold": True, "all_gold": True},
        {"score": 0, "answerable": True, "prediction": "Not answerable", "status": "abstained",
         "any_gold": True, "all_gold": False},
        {"score": 0, "answerable": False, "prediction": "y", "status": "answered",
         "any_gold": False, "all_gold": False},
    ]
    sums = tuple(map(sum, zip(*(evaluation.metrics.vector(item) for item in items))))
    assert evaluation.metrics.rates(sums)["benchmark_f1"] == .375


def test_rejects_over_budget_rankings():
    rows = {10: {"source_row": 10, "pages": [1, 2, 3, 4, 5, 6]}}
    with pytest.raises(ValueError, match="page budget"):
        evaluation.validate_rankings(rows)


@pytest.mark.parametrize("gold_pages", [[True], [1.5], ["1"], [1, 1], None, 1, {}, [[1]]])
def test_rejects_malformed_gold_pages(gold_pages):
    with pytest.raises(ValueError):
        evaluation.validate_rankings({10: {"source_row": 10, "pages": [1], "gold_pages": gold_pages}})


def test_accepts_empty_gold_pages():
    evaluation.validate_rankings({10: {"source_row": 10, "pages": [1], "gold_pages": []}})


def test_stage_tracks_uncertain_requests_against_budget(tmp_path, monkeypatch):
    stage = tmp_path / "prior.stage.json"
    stage.write_text('{"unconfirmed_cost_upper_bound_usd": 2.90}', encoding="utf-8")
    monkeypatch.setattr(evaluation, "spend", lambda folder: 0)
    jobs = [(10, [{"role": "user", "content": "query"}], 0, None)]
    with pytest.raises(ValueError, match="budget"):
        evaluation.run_stage(tmp_path, "next", jobs, None, {"prompt": .1, "completion": .2})
    assert not (tmp_path / "next.jsonl").exists()


def test_manual_support_is_bound_to_the_reviewed_evidence():
    report = evaluation.citation_report(evaluation.REPORT)
    baseline = report["baseline"]
    assert baseline["manual_support"] == {
        "supported": [66, 130, 353, 815, 919, 968, 1054],
        "partial": [373, 518, 543],
        "unsupported": [200, 679],
    }
    assert "manual_support" not in report["vision"]
    hashes = evaluation.input_hashes(evaluation.REPORT)
    for name in evaluation.REVIEW_INPUTS:
        assert evaluation.manual_support(baseline, {**hashes, name: "changed"}) is None
    assert evaluation.manual_support({**baseline, "full_credit_review": []}, hashes) is None
