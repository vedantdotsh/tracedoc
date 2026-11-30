import json

import pytest

from evidence_lab import e2e_eval
from evidence_lab.mmlongbench_score import score


@pytest.mark.parametrize("gold,prediction,kind,expected", [
    ("42", "42.0", "Int", 1),
    ("9.2", "0.092", "Float", 1),
    ("Cart", "card", "Str", 0.75),
    ("2020-01-10", "2020-01-11", "Str", 0),
    ("['x', 'y']", '["y", "x"]', "List", 1),
    ("['x', 'y']", "[str(1)]", "List", 0),
])
def test_benchmark_answer_rules(gold, prediction, kind, expected):
    assert score(gold, prediction, kind) == expected


def test_retrieval_uses_question_only_and_keeps_distinct_physical_pages():
    question = "What size is the main pump and what pressure does it need?"
    left, right = e2e_eval.subqueries(question)
    calls = []

    def hit(doc, page):
        return {"doc_id": doc, "page": page, "chunk_id": f"{doc}#{page}"}

    def search(text, **kwargs):
        assert kwargs == {"top_k": 30, "method": "hybrid"}
        calls.append(text)
        return {
            question: [hit("doc", 1), hit("doc", 2), hit("doc", 3)],
            left: [hit("doc", 1), hit("doc", 4)],
            right: [hit("other", 1), hit("doc", 5)],
        }[text]

    record, hits = e2e_eval.retrieve(search, question)
    assert calls == [question, left, right]
    assert [r["page"] for r in hits["baseline"]] == [1, 2, 3]
    assert [(r["doc_id"], r["page"]) for r in record["decomposed"]["chunks"]] == [
        ("doc", 1), ("other", 1), ("doc", 2), ("doc", 4), ("doc", 5)
    ]


def test_saved_answers_distinguish_abstention_from_failures():
    chunks = [{"doc_id": "doc", "page": 1, "chunk_id": "doc#1"}]
    response = {"choices": [{"finish_reason": "stop", "message": {
        "content": json.dumps({"answer": "Not answerable", "citations": [], "abstained": True})
    }}]}
    assert e2e_eval.interpret(response, chunks) == ("abstained", "Not answerable")
    invalid = {"choices": [{"finish_reason": "length", "message": {"content": "unfinished"}}]}
    assert e2e_eval.interpret(invalid, chunks) == ("invalid", "")
    wrong_cite = {"choices": [{"finish_reason": "stop", "message": {
        "content": '{"answer": "10", "citations": ["S2"], "abstained": false}'
    }}]}
    assert e2e_eval.interpret(wrong_cite, chunks) == ("invalid", "")


def test_paired_retrieval_counts_gains_losses_and_wrong_documents():
    def row(gold, old, new):
        def ranked(doc_page_pairs):
            return {"chunks": [{"doc_id": doc, "page": page} for doc, page in doc_page_pairs]}

        return {"doc_id": "target", "gold_pages": gold, "subqueries": ["left", "right"],
                "baseline": ranked(old), "decomposed": ranked(new)}

    all_pages = [("target", 1), ("target", 2)]
    wrong_doc = [("target", 1), ("other", 2)]
    measured = e2e_eval.retrieval_summary([
        row([1, 2], all_pages, wrong_doc),
        row([1, 2], wrong_doc, all_pages),
        row([1, 2, 3, 4, 5, 6], all_pages, all_pages),
    ])
    assert measured["all_pages_at_5"] == {"baseline": 1, "decomposed": 1, "gained": 1, "lost": 1}
    assert measured["any_page_at_5"] == {"baseline": 3, "decomposed": 3, "gained": 0, "lost": 0}


def test_replay_cannot_count_bad_model_response_as_abstention():
    row = {"gold_pages": [], "baseline": {"chunks": [], "retrieval_ms": 10}}
    output = {"response": {"choices": []}, "generation_ms": 20}
    assert e2e_eval.measured_answer(output, row, "baseline") == {
        "status": "invalid", "score": 0, "latency_ms": 30
    }
