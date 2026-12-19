# TraceDoc answer evaluation

TraceDoc's text baseline scored **30.8%** on all 1,052 eligible MMLongBench-Doc questions. It received full credit on 210 of 837 answerable questions and declined 93 of 215 unanswerable questions. [Replay metrics](../reports/e2e-answer-v2/metrics.json)

## Setup

MMLongBench-Doc has 1,082 questions over 135 PDFs. This evaluation leaves out 30 whose page annotations are broken or contradict themselves, which leaves 1,052 questions and all 135 PDFs. [Eligible questions](../reports/baseline-eligible.json)

BM25 and local BGE-small-en-v1.5 hybrid search rank 30 chunks inside the question's named PDF. Each answer receives the full indexed text of the five highest-ranked distinct physical pages. The harness reconstructs each page from its chunks and removes their word overlap. It uses OCR text where that index recovered a previously empty page. The answerer receives the question, PDF name and sources. Evaluation uses the reference, answer format and annotated pages after the answer is generated. [Ranked pages](../reports/e2e-answer-v2/baseline-retrieval.jsonl) [Run settings](../reports/e2e-answer-v2/baseline.run.json)

Mistral Small 3.2 24B Instruct (2506) runs through the pinned Venice FP8 endpoint on OpenRouter with temperature zero and a 256-token output cap. The prompt asks it to calculate or infer supported answers, decline if the evidence is insufficient, and return a string or list with page citations. A second Mistral call uses MMLongBench-Doc's released extraction prompt. It receives the question and raw answer without reference labels. The released extractor defaults to GPT-4o. This run uses Mistral for the extraction stage and sends the question and analysis in one user message. Scoring uses the pinned benchmark rules, including partial string credit and the benchmark F1. Refusal rates count explicit, valid declines in the first response. Invalid first-stage JSON is counted separately and can still yield a scorable extraction. [Answer prompt](../evidence_lab/e2e_round2.py) [Extraction prompt](third-party/MMLongBench-Doc-extraction.md) [Upstream scorer](https://github.com/mayubo2333/MMLongBench-Doc/blob/d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384/eval/eval_score.py) The extraction prompt and benchmark metadata come from MMLongBench-Doc under the [Apache-2.0 licence](third-party/MMLongBench-Doc-LICENSE.txt).

## Text baseline

The brackets give 95% percentile intervals from 2,000 bootstrap resamples of PDFs. The rates describe this fixed eligible cohort. The intervals reflect sensitivity to which documents are represented.

| Measure | Count or denominator | Rate [95% CI] |
| --- | ---: | ---: |
| Overall benchmark score | 1052 | 30.8% [27.6%, 33.9%] |
| Benchmark F1 | 1052 | 29.3% [26.0%, 32.8%] |
| Answerable score (partial credit) | 837 | 27.5% [24.2%, 30.7%] |
| Answerable full credit | 210/837 | 25.1% [21.8%, 28.4%] |
| Unanswerable questions declined | 93/215 | 43.3% [35.2%, 51.5%] |
| Unanswerable benchmark score | 215 | 43.6% [35.7%, 51.5%] |
| All questions declined | 321/1052 | 30.5% [27.1%, 34.1%] |
| Always-abstain overall score | 215/1052 | 20.4% [18.0%, 22.8%] |
| Any annotated page at five | 639/837 | 76.3% [72.2%, 80.1%] |
| Every annotated page at five | 460/837 | 55.0% [50.5%, 59.5%] |

An always-abstain answer has zero benchmark F1 and a 100% refusal rate. The text run produced 94 outputs that failed the first-stage schema. In 84 of them the answer was a bare JSON number instead of a string, which the extraction stage still reads.

Abstention is the weak point. The model gave an answer to 111 of the 215 unanswerable questions (51.6%), declined 93, and returned 11 schema-invalid outputs. It also declined 228 of the 837 answerable questions (27.2%). The unanswerable benchmark score (43.6%) is slightly above the decline rate (43.3%) because one schema-invalid output, `["Not answerable"]`, earned partial string credit. [Replay metrics](../reports/e2e-answer-v2/metrics.json) [Raw answers](../reports/e2e-answer-v2/baseline-answers.jsonl) [Extractions](../reports/e2e-answer-v2/baseline-extractions.jsonl)

| Answerable group | Questions | Mean score | Any page at five | Every page at five |
| --- | ---: | ---: | ---: | ---: |
| Single page | 483 | 35.2% [30.3%, 39.9%] | 73.1% [68.0%, 78.1%] | 73.1% [68.0%, 78.1%] |
| Multiple pages | 354 | 16.8% [12.9%, 20.8%] | 80.8% [75.6%, 85.8%] | 30.2% [23.9%, 36.8%] |
| Two to five pages | 319 | 17.7% [13.6%, 22.4%] | 81.5% [76.2%, 86.6%] | 33.5% [27.0%, 40.7%] |
| More than five pages | 35 | 8.6% [0.0%, 20.0%] | 74.3% [57.1%, 90.9%] | 0.0% [0.0%, 0.0%] |
| Plain text | 293 | 30.9% [25.0%, 37.2%] | 76.8% [70.2%, 83.0%] | 52.9% [46.5%, 59.8%] |
| Table | 212 | 33.3% [27.1%, 39.7%] | 82.5% [74.1%, 91.1%] | 54.2% [45.6%, 63.6%] |
| Chart | 176 | 24.0% [17.2%, 31.0%] | 83.5% [74.7%, 90.8%] | 64.2% [54.4%, 73.6%] |
| Figure | 288 | 16.4% [11.8%, 21.3%] | 69.8% [64.1%, 75.3%] | 49.7% [42.4%, 56.7%] |
| Layout | 116 | 26.6% [17.9%, 35.7%] | 77.6% [69.4%, 85.0%] | 49.1% [39.2%, 58.6%] |

Evidence labels can overlap. 18 answerable questions have no evidence-type label. Mean answer score was 41.6% [36.3%, 46.4%] with all annotated pages (460), 11.0% [6.5%, 15.7%] with some annotated pages (179), 9.5% [5.4%, 14.0%] with zero annotated pages (198). Annotated-page coverage describes the evidence window. A question with every annotated page can still require an image or a table's layout. [Ranked pages](../reports/e2e-answer-v2/baseline-retrieval.jsonl) [Replay metrics](../reports/e2e-answer-v2/metrics.json)

## Adding page images

The image condition uses the same Mistral endpoint, ranked pages and text on all 459 questions tagged Chart or Figure. It adds a JPEG of each page, rendered with a 1,440-pixel longest edge. The mean answer score rose, and the paired interval was above zero.

| Measure | Text baseline | Comparison | Paired change, 95% CI |
| --- | ---: | ---: | ---: |
| Mean score | 19.5% [15.2%, 23.7%] | 32.5% [27.6%, 37.4%] | +13.1 pp [+9.2, +17.0] |
| Benchmark F1 | 23.7% [18.8%, 28.4%] | 34.5% [29.6%, 39.4%] | +10.8 pp [+6.8, +15.1] |

The image condition produced a higher per-question score on 72 rows and a lower score on 11. Chart and Figure rows can overlap. The separate changes were +9.3 pp [+3.9, +14.6] for Chart and +15.5 pp [+10.5, +20.7] for Figure. Retrieval coverage stays fixed because both conditions use the same pages. [Image run](../reports/e2e-answer-v2/vision.run.json) [Image answers](../reports/e2e-answer-v2/vision-answers.jsonl) [Replay metrics](../reports/e2e-answer-v2/metrics.json)

## Model-generated subqueries

Mistral proposes up to three self-contained search queries. Reciprocal rank fusion combines the distinct page rankings from those searches and the original question, with constant 60. Both conditions share the five-page budget and answering pipeline. The comparison covers all 354 multi-page questions, including those with more than five annotated pages. For 20 questions, the ranked pages matched and replay used the baseline answer. The mean answer score fell slightly. The paired interval includes zero.

| Measure | Text baseline | Comparison | Paired change, 95% CI |
| --- | ---: | ---: | ---: |
| Mean score | 16.8% [12.9%, 20.8%] | 16.3% [12.2%, 20.7%] | -0.5 pp [-3.4, +2.6] |
| Benchmark F1 | 19.9% [15.5%, 24.5%] | 19.7% [14.9%, 24.6%] | -0.3 pp [-3.9, +3.5] |
| Any annotated page at five | 80.8% [75.6%, 85.8%] | 77.1% [72.3%, 81.7%] | -3.7 pp [-7.6, +0.3] |
| Every annotated page at five | 30.2% [23.9%, 36.8%] | 27.1% [21.7%, 32.7%] | -3.1 pp [-6.9, +0.8] |

Full coverage was gained on 16 questions and lost on 27. The answer score was higher on 14 questions and lower on 16. The counts and intervals describe this single decomposition prompt, ranking formula and model. The prompt has a flaw that weakens the test: it gave the model the PDF's file name, and 321 of the 349 valid subquery sets repeat that file name inside a query, which shifts the BM25 ranking. A fair retest would leave the file name out. [Subqueries](../reports/e2e-answer-v2/decomposed-subqueries.jsonl) [Ranked pages](../reports/e2e-answer-v2/decomposed-retrieval.jsonl) [Replay metrics](../reports/e2e-answer-v2/metrics.json)

## Which pages did the model cite?

Run `python -m evidence_lab.e2e_round2 citations` to print the counts and `missed_source_rows` as JSON without model calls or changes to `metrics.json`. The diagnostic uses valid, non-abstaining first-stage responses on questions with annotated evidence. In the baseline, 837 answerable questions minus 228 refusals and 83 invalid responses leave 526 answers. Of these, 73 had no annotated page available and 453 had at least one.

| Saved run | Valid answers | Retrieved any annotated page | Cited any | Cited all | Retrieved some but cited none | Of those, full credit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text baseline | 526 | 453 | 400 | 282 | 53 | 12 |
| Images, chart or figure questions | 366 | 296 | 271 | 183 | 25 | 7 |
| Subqueries, multi-page questions | 190 | 170 | 149 | 32 | 21 | 3 |

Source IDs refer to rank, not physical page number. For example, on baseline `source_row` 130, the [retrieved pages](../reports/e2e-answer-v2/baseline-retrieval.jsonl) were 8, 15, 9, 7 and 14. The annotated page was 7 (`S4`). The [answer](../reports/e2e-answer-v2/baseline-answers.jsonl) cited `S1` (page 8), but its extracted answer earned full credit.

Repeated citations count once. “Cited all” requires every annotated page, even if some were never retrieved. The subquery run reuses baseline responses for identical ranked contexts. These runs cover different question sets; do not compare the counts as a treatment effect. Page overlap alone cannot establish that the text supports an answer or that an unannotated page is wrong.

### Review of the 12 baseline cases

Each run's `full_credit_review` lists `source_row`, `doc_id`, `gold_pages`, `retrieved_gold_pages` and `cited_pages` for answers that earned full credit but cited none of the available annotated pages. The command reconstructs these page pairs from the saved run. It does not grade the citations.

A separate check of the original PDFs covered all 12 such text-baseline cases. **Seven** cited pages or page sets supported the reference result, **three** gave partial evidence and **two** did not establish the answer. Page numbers below count physical PDF pages starting at 1. Support refers to the reference result; a question itself can still contain an error.

| Source row | Annotated | Cited | Support | What the cited page establishes |
| ---: | --- | --- | --- | --- |
| 66 | 12, 13 | 3 | Yes | The overview devotes more words to Evolutionary Question Generation than to the first two steps combined. Only annotated page 12 was retrieved. |
| 130 | 7 | 8 | Yes | The table records the last severe shock on April 5, 1884 at 10:45 a.m. Page 7 introduces the table; the image on page 8 retains the a.m. ditto marks. |
| 200 | 33 | 72 | No | The index points to page 33 but gives no diagram count. Page 33 shows one scrolling diagram and two for pinching. |
| 353 | 19 | 21 | Yes | The chart confirms 19% expected increased EU influence. The respondents were US adults, not EU residents as the question suggests. |
| 373 | 20 | 19 | Partial | Proposed dividends for 2002 and 2003 differ by 155.98. The question asks about 2002 and 2001; neither this nor page 20's paid dividends establishes that comparison. |
| 518 | 17 | 18 | Partial | The text places the count on the right, but not the percentage. The image on page 17 shows both. |
| 543 | 131 | 129 | Partial | Figure 99 identifies the pictured person as Ukrainian. It cannot alone tie the photograph to the requested Figure 101 thumbnail. |
| 679 | 3–5 | 22 | No | Four compulsory modules are not the four requirement areas. The matching count is coincidental. Page 3 was not retrieved. |
| 815 | 13 | 12 | Yes | The text says 31% of supporters cite effectiveness, independently of the chart on page 13. |
| 919 | 6 | 10 | Yes | The two rates are 78% and 82%, a difference of four percentage points. |
| 968 | 2 | 7, 6 | Yes | Each cited page independently identifies six steps or sequential subskills. |
| 1054 | 52 | 71 | Yes | Consolidated 2017 depreciation of $8,831 million agrees with the rounded $8.8 billion on page 52. |

The offline `citations` command groups the reviewed row IDs under `baseline.manual_support`. Start with rows 200 and 679 for examples where a correct number hides a citation problem. The report omits these labels if the answer, extraction or retrieval inputs change, or if the selected rows differ. No other run inherits them.

These judgments apply only to this selected subset and do not change the benchmark scores. The saved records contain message hashes rather than prompt payloads, so inspecting the PDF cannot establish which text, OCR or images reached the model. Rechecking the judgments requires the original PDFs, which are not included here.

## Cost and latency

The ledger contains 4,044 recorded requests and reports 11,519,053 input tokens, 132,233 output tokens and **$0.890375575** in charges. One interrupted vision request has no saved response or billing receipt. It was retried and the run reserved $0.03 for possible billing of the interrupted request.

The baseline and decomposition invocations took 469.13 s and 357.69 s. The resumed vision invocation took 122.55 s. The earlier vision checkpoints spanned 514.00 s, so the two vision attempts have at least 636.55 s of recorded elapsed time. Per-question p50 / p95 were 2.46 s / 4.41 s for the full text baseline, 2.35 s / 3.92 s for the paired visual subset with text and 8.97 s / 16.52 s with images. For decomposition, p50 / p95 were 2.53 s / 4.32 s for matched text and 5.44 s / 8.35 s with subqueries. These latencies add retrieval and model requests, plus rendering or subquery generation where applicable. For an identical page order, the decomposition condition reuses the baseline answer and extraction timings. [Request ledger and timing](../reports/e2e-answer-v2/metrics.json)

## Error review

A fixed-seed random sample selected 60 text-baseline questions with less than full credit. An analyst assigned one primary category per question. [Reviewed items](../reports/e2e-answer-v2/error-review.jsonl)

| Primary category | Questions |
| --- | ---: |
| Retrieval miss | 26 |
| Needs visual evidence | 12 |
| Answered an unanswerable question | 11 |
| Reasoning or arithmetic | 5 |
| Extraction or formatting | 4 |
| Wrong refusal | 2 |

- **Row 62, retrieval miss.** Physical page 1 contains the annotated diagram and was absent. The model declined.
- **Row 333, needs visual evidence.** Physical page 16 was supplied as text. The question asks about the standing posture of a person in its photo.
- **Row 302, reasoning or arithmetic.** Page 4 gives 1,225 claims and $0.37 per claim. The product is $453.25. The answer gives $43,439.38.
- **Row 718, wrong refusal.** Physical page 14 records no significant change to the risk plan and gives N/A for the description. The model declined.

A separate fixed sample contains 40 raw answers and model extractions for manual review. Its hand-label fields are blank. [Extraction review sheet](../reports/e2e-answer-v2/extraction-hand-labels.jsonl)

## First run

The 48-question first run used whole-library retrieval, one chunk per page, direct scoring of the answer JSON, and a conjunction-based split. Ten of the 21 refusals on answerable questions received zero chunks from the target PDF. Another ten lacked at least one annotated page, and the remaining refusal depended on a chart. Row 927 missed the annotated page and cited another year's PDF. Row 35 received zero chunks from the target PDF and the annotated set exceeded five pages. Row 515 received both annotated pages, but sending only one chunk per page omitted part of a list the question asked the model to count. The harness and cohort both changed between rounds, so the two overall scores cannot isolate the effect of any single change. [First-run rankings](../reports/e2e-answer-v1/retrieval.jsonl) [First-run outputs](../reports/e2e-answer-v1/outputs.jsonl)

On the same 354 multi-page questions, the previous whole-library BGE hybrid found every annotated page for 78. Whole-library BM25 found 81. A separate whole-library hybrid audit using OpenAI text-embedding-3-small found 101. Those counts compare retrieval configurations and use the same physical-page matching rule. The 101 comes from the OpenAI audit record, `reports/corpus-audit-openai-v1/cases.jsonl`. The replay commands below do not recompute it. [BGE and BM25 audit](../reports/corpus-audit-ocr-v1/cases.jsonl)

## What this does not show

This measures answering for a known PDF in a public benchmark and a five-page evidence window. The scores do not measure whole-library answering, citation entailment, performance on unseen document collections, production latency, or human agreement with the extraction stage. The vision comparison covers chart and figure questions. The multi-page label selects the decomposition evaluation cohort and does not route live questions.

## Reproduce

Replay both runs offline with the committed results.

```powershell
python -m pip install -e ".[dev,retrieval]"
python -m pytest -q
python -m evidence_lab.e2e_eval verify
python -m evidence_lab.e2e_round2 verify
python -m evidence_lab.e2e_round2 citations
```

Build a fresh OCR index and record the local BGE weights on a new checkout.

```powershell
python -m pip install -e ".[dev,retrieval]" "rapidocr==3.10.0" "opencv-python-headless==4.14.0.94"
python -m evidence_lab download
python -m evidence_lab index
python -m evidence_lab audit
python scripts/run_ocr_corpus.py
python -m evidence_lab.ocr_index
python -m evidence_lab.model_audit
```

From a populated checkout, use one new output folder for the three phases. The live commands require configured OpenRouter access. Each paid stage prints a preflight estimate and checks remaining spend against a $2.90 ceiling. The harness reuses saved completions within that output folder. If a run stops with requests in flight, reconcile the outstanding request charges before resuming.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python -m evidence_lab.e2e_round2 run baseline --output data/e2e-reproduction --allow-paid
python -m evidence_lab.e2e_round2 run vision --output data/e2e-reproduction --allow-paid
python -m evidence_lab.e2e_round2 run decomposed --output data/e2e-reproduction --allow-paid
python -m evidence_lab.e2e_round2 summarize --run data/e2e-reproduction
python -m evidence_lab.e2e_round2 verify --run data/e2e-reproduction
```
