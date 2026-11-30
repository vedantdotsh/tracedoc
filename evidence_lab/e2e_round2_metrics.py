"""Aggregate saved benchmark responses and document-cluster confidence intervals."""
from collections import Counter, defaultdict
import json
from random import Random

from . import e2e_eval as v1, mmlongbench_score

BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261129
EVIDENCE_TYPES = ("Pure-text (Plain-text)", "Table", "Chart", "Figure", "Generalized-text (Layout)")


def measure(row, answer, extraction, parse_answer, parse_extraction, setup_ms=0):
    status, _ = parse_answer(answer["response"], len(row["pages"]))
    prediction = parse_extraction(extraction["response"])
    score = (
        mmlongbench_score.score(row["reference"], prediction, row["answer_format"])
        if prediction is not None else 0.0
    )
    gold = set(row["gold_pages"])
    pages = set(row["pages"])
    return {
        "doc_id": row["doc_id"], "status": status, "prediction": prediction,
        "answerable": bool(gold), "score": score,
        "any_gold": bool(gold & pages), "all_gold": bool(gold) and gold <= pages,
        "latency_ms": row["retrieval_ms"] + setup_ms + answer.get("prepare_ms", 0)
        + answer["ms"] + extraction["ms"],
    }


def vector(item):
    score, answerable = item["score"], item["answerable"]
    return (
        1, score, int(answerable), score if answerable else 0,
        int(item["prediction"] != "Not answerable"),
        int(item["status"] == "abstained"), int(not answerable and item["status"] == "abstained"),
        int(item["any_gold"]), int(item["all_gold"]), int(score == 1 and answerable),
    )


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def rates(sums):
    total, score, answerable, answer_score, extracted_nonrefusal, refused, negative_refused, any_hit, all_hit, exact = sums
    return {
        "benchmark_score": ratio(score, total),
        "benchmark_f1": ratio(2 * answer_score, answerable + extracted_nonrefusal) if answerable else 0.0,
        "answerable_score": ratio(answer_score, answerable),
        "answerable_full_credit": ratio(exact, answerable),
        "refusal_rate": ratio(refused, total),
        "unanswerable_abstention": ratio(negative_refused, total - answerable),
        "always_abstain_score": ratio(total - answerable, total),
        "any_page_at_5": ratio(any_hit, answerable),
        "all_pages_at_5": ratio(all_hit, answerable),
    }


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    offset = (len(values) - 1) * q
    left = int(offset)
    return values[left] + (offset - left) * (values[min(left + 1, len(values) - 1)] - values[left])


def bootstrap(items, paired=None):
    """Resample PDF clusters, using the same clusters in paired comparisons."""
    grouped = defaultdict(list)
    for index, item in enumerate(items):
        grouped[item["doc_id"]].append(vector(item) + (vector(paired[index]) if paired else ()))
    clusters = [tuple(map(sum, zip(*grouped[doc]))) for doc in sorted(grouped)]
    width = len(vector(items[0]))

    def summarize(sums):
        left = rates(sums[:width])
        if paired is None:
            return left
        right = rates(sums[width:])
        return {key: None if left[key] is None or right[key] is None else right[key] - left[key] for key in left}

    observed = summarize(tuple(map(sum, zip(*clusters))))
    draws = {key: [] for key, value in observed.items() if value is not None}
    rng = Random(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = summarize(tuple(map(sum, zip(*rng.choices(clusters, k=len(clusters))))))
        for key, data in draws.items():
            if sample[key] is not None:
                data.append(sample[key])
    return {
        key: {"rate": value, "ci95": [quantile(draws[key], .025), quantile(draws[key], .975)]
              if key in draws else None}
        for key, value in observed.items()
    }


def summary(items):
    if not items:
        return {"questions": 0}
    statuses = Counter(item["status"] for item in items)
    latencies = [item["latency_ms"] for item in items]
    return {
        "questions": len(items), "documents": len({item["doc_id"] for item in items}),
        "answerable": sum(item["answerable"] for item in items),
        "answerable_full_credit": sum(item["answerable"] and item["score"] == 1 for item in items),
        "status_counts": dict(statuses),
        "unanswerable_refused": sum(not item["answerable"] and item["status"] == "abstained" for item in items),
        "failed_extractions": sum(item["prediction"] in (None, "Fail to answer", "Failed") for item in items),
        "extracted_refusals": sum(item["prediction"] == "Not answerable" for item in items),
        "any_page_count": sum(item["any_gold"] for item in items),
        "all_pages_count": sum(item["all_gold"] for item in items),
        "rates": bootstrap(items),
        "latency_ms": {"p50": quantile(latencies, .5), "p95": quantile(latencies, .95)},
    }


def breakdown(rows, items):
    groups = defaultdict(list)
    for row, item in zip(rows, items, strict=True):
        count = len(row["gold_pages"])
        if not count:
            groups["unanswerable"].append(item)
            continue
        if count == 1:
            groups["single"].append(item)
        else:
            groups["multi"].append(item)
            groups["multi_2_to_5" if count <= 5 else "multi_over_5"].append(item)
        coverage = "all" if item["all_gold"] else "partial" if item["any_gold"] else "none"
        groups[f"gold_pages/{coverage}"].append(item)
        for typ in EVIDENCE_TYPES:
            if typ in row["evidence_sources"]:
                groups[typ].append(item)
    return {name: summary(values) for name, values in groups.items()}


def paired(rows, original, experiment):
    before = [original[row["source_row"]] for row in rows]
    after = [experiment[row["source_row"]] for row in rows]
    out = {
        "baseline": summary(before), "changed": summary(after),
        "by_evidence_type": {
            label: bootstrap(
                [a for row, a in zip(rows, before, strict=True) if label in row["evidence_sources"]],
                [b for row, b in zip(rows, after, strict=True) if label in row["evidence_sources"]],
            )
            for label in EVIDENCE_TYPES if any(label in row["evidence_sources"] for row in rows)
        },
        "paired_change": bootstrap(before, after),
    }
    for key in ("score", "any_gold", "all_gold"):
        changes = [right[key] - left[key] for left, right in zip(before, after, strict=True)]
        out[key + "_gained"] = sum(change > 0 for change in changes)
        out[key + "_lost"] = sum(change < 0 for change in changes)
    return out


def row_index(path):
    rows = v1.read_rows(path)
    indexed = {row["source_row"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate row IDs in {path.name}")
    return indexed


def phase_inputs(folder, phase, expected_ids, *, reused=()):
    results = {}
    stages = ("answers", "extractions", "subqueries") if phase == "decomposed" else ("answers", "extractions")
    for kind in stages:
        path = folder / f"{phase}-{kind}"
        indexed = row_index(path.with_suffix(".jsonl"))
        state = json.loads(v1.read_json(path.with_suffix(".stage.json")))
        ids = expected_ids if kind == "subqueries" else expected_ids - set(reused)
        if (indexed.keys() != ids or len(indexed) != state["planned_requests"]
                or state["status"] != "completed" or state.get("in_flight")):
            raise ValueError(f"Saved outputs do not match the completed {phase} {kind} stage")
        results[kind] = indexed
    return results
