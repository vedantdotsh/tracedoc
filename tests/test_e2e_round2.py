import json
from pathlib import Path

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


def test_extraction_accepts_lists_and_distinguishes_failure():
    def completion(content):
        return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}

    source = completion('{"answer":["first","second"],"citations":["S1"],"abstained":false}')
    assert evaluation.read_answer(source, 1) == ("answered", ["first", "second"])
    assert evaluation.extract_prediction(completion(
        "Extracted answer: ['first', 'second']\nAnswer format: List"
    )) == "['first', 'second']"
    assert evaluation.extract_prediction(completion("Failed")) is None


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


def test_stage_tracks_uncertain_requests_against_budget(tmp_path, monkeypatch):
    stage = tmp_path / "prior.stage.json"
    stage.write_text('{"unconfirmed_cost_upper_bound_usd": 2.90}', encoding="utf-8")
    monkeypatch.setattr(evaluation, "spend", lambda folder: 0)
    jobs = [(10, [{"role": "user", "content": "query"}], 0, None)]
    with pytest.raises(ValueError, match="budget"):
        evaluation.run_stage(tmp_path, "next", jobs, None, {"prompt": .1, "completion": .2})
    assert not (tmp_path / "next.jsonl").exists()
