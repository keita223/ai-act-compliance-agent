# Evaluation report

This report evaluates the four-node pipeline (classifier, researcher, auditor, writer) on 28 annotated cases. The model was pinned to `gemini-3.5-flash-lite` (Google AI Studio, free tier) and the runs were made on 30 December 2026 and 1 January 2027. On the 20 held-out test cases, the risk level is right **95% of the time on average over 3 runs**. **No high-risk or prohibited system was ever classified as less risky**, and **none of the 3,929 cited references was invented**.

> **Disclaimer:** This tool helps analyze compliance with the EU AI Act ([Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)). It does not replace legal advice. The expected answers in the test set are the author's reading of the Act, not a lawyer's.

## At a glance

Test split (20 cases), 3 full runs of the same code:

| Metric | Result |
|---|---|
| Risk level accuracy | **95%** mean (90% / 100% / 95%) |
| Under-classified (a risky system rated as less risky) | **0** out of 60 classifications |
| Cited references that do not exist in the Act | **0** out of 3,929 |
| Classifier quotes found word for word in the cited provision | **98.9%** (368 / 372) |
| Expected obligations found by the researcher | **96%** (49 / 51) |
| Gap reported as met (the tool says you comply when you don't) | **0** out of 24 checks (dev + test) |
| Latency per audit (LLM time) | p50 **22.5 s**, p95 **54.6 s** |
| Estimated cost per audit at the paid-tier price | p50 **$0.019** (actual cost: $0, free tier) |

Every number can be recomputed from the files in [`data/eval/`](../data/eval/) with the commands in [Reproduce](#reproduce). None of those commands calls an LLM.

## Method

### Annotated cases

[`data/eval/pipeline_cases.json`](../data/eval/pipeline_cases.json) holds 28 short descriptions of AI systems, as a user would write them. Half of them are in English and half in French. Each case gives:

- the **role** of the user (provider or deployer), and optionally the **measures** already in place;
- the **expected risk level** and whether transparency obligations (Article 50) apply;
- the references that **must be found** (for example "Article 26") and those that **must not apply** (for example "Article 27" for a private employer);
- for some cases, the **expected status** of a provision ("met" or "gap") given the measures described;
- a one-line **justification** that points to the article of the Act.

The cases are split into **dev (8)** and **test (20)**:

| Split | Prohibited | High risk | Limited risk | Minimal risk | Out of scope | Needs more information |
|---|---|---|---|---|---|---|
| dev | 2 | 4 | 1 | 0 | 1 | 0 |
| test | 3 | 7 | 2 | 4 | 2 | 2 |

"Needs more information" cases are deliberately vague: the right answer is to ask a question, not to guess. **The test split was never used to change the system.** Prompts and rules were tuned on dev only, so the test numbers are not inflated by data leakage.

### Protocol

- **Pinned model.** The evaluation runs on a single provider, without the usual Gemini → Groq → OpenRouter fallback, so that one number always comes from one model.
- **Resumable runs.** Results are saved after each case, so a provider error (503, 429) only requires rerunning the failed cases.
- **One change at a time.** The "reasoning-first" fix (see below) was compared against the baseline on the same cases. Its success criteria were written down **before** the run: higher test accuracy, no new under-classification, and no fixed case broken.
- **Variance.** The final code was run **3 times** on all 28 cases. Before counting the first run as one of the three, a diff confirmed that the classifier, researcher, auditor, LLM layer and search had not changed since it.

### Metrics

| Metric | Why it matters |
|---|---|
| Strict accuracy of the risk level | The main question a user asks |
| Under-classification (for example high risk predicted as minimal) | The **serious** error: the user would skip mandatory obligations. Over-classification only costs extra work |
| Abstention ("needs more information") | Honest when facts are missing, but it is not an answer |
| Wilson 95% confidence interval | With 20 cases, one error moves accuracy by 5 points. The interval shows that uncertainty |
| Reference **existence** | Does "Article 26(11)" exist in the Act? (anchor and sub-point found in the official text) |
| Quote **faithfulness** | Is the quoted sentence really in the cited provision, word for word? Ellipses are allowed |
| Researcher recall (`must_find`) | Did the pipeline retrieve the obligations that apply? |
| Wrong applicability (`must_not_apply`) | Did it apply an article that does not apply? |
| Status errors, ranked by severity | Gap reported as met (worst: false reassurance) > met reported as gap (false alarm) > unknown (prudence) > not assessed |

## Results

### Risk classification

**The reasoning-first fix.** A language model writes a JSON answer from left to right. In the classifier's checklist, the field `applies` came before `reasoning`, so the model answered first and justified afterwards. Moving `applies` to the end of the schema was the only change, and it made the model reason before deciding:

| Test split, 20 cases | Baseline | Reasoning-first (run 1) |
|---|---|---|
| Accuracy | 80% (CI 58–92%) | **90%** (CI 70–97%) |
| High-risk recall | 4 / 7 | 6 / 7 |
| Abstentions | 2 | 1 |
| Under-classified | 0 | 0 |

The fix repaired 3 cases and broke none. Two were high-risk systems the baseline had abstained on (a credit pre-sorting tool and facial recognition in a shopping centre). The third was a dev case (emotion recognition on workers) that the baseline had under-classified. All pre-registered criteria were met, at the same cost.

**Variance over 3 runs of the same code:**

| Run | Accuracy | 95% CI | High-risk recall | Under-classified | Abstentions |
|---|---|---|---|---|---|
| 1 | 90% | 70–97% | 6 / 7 | 0 | 1 |
| 2 | 100% | 84–100% | 7 / 7 | 0 | 0 |
| 3 | 95% | 76–99% | 7 / 7 | 0 | 0 |
| **Mean** | **95%** (min 90%, max 100%) | | | **0 / 60** | |

- The dev split scores 8/8 in every run.
- 17 of the 20 test cases got the same level in all three runs. The 3 unstable cases:
  - a product recommender and a CV spell-checker (expected minimal risk) were rated "limited risk" in one run. This is over-classification, on the safe side;
  - an unemployment-benefits system (expected high risk) got one abstention.
- **The gap between two runs of the same code (10 points) is as large as the gain of the fix.** A single run is not enough to claim a result. This is why the mean, the minimum and the maximum are reported.

### Citations

Every reference and quote produced in the 3 runs was checked against the official consolidated text:

| | Run 1 | Run 2 | Run 3 | Total |
|---|---|---|---|---|
| References in structured fields that exist | 785 / 785 | 868 / 868 | 880 / 880 | **100%** |
| References in free text (summary, actions) that exist | 444 / 444 | 504 / 504 | 448 / 448 | **100%** |
| Classifier quotes found in the cited provision | 97.7% | 99.3% | 99.3% | **98.9%** |
| Auditor quotes found in the cited provision | 84.0% | 83.8% | 82.6% | **83.4%** |
| … or in another paragraph of the same article | 10.5% | 11.9% | 10.2% | 10.8% |
| Auditor quotes not found anywhere (paraphrased) | 3.7% | 3.6% | 3.5% | 3.6% |

- **"Another paragraph of the same article" is mostly benign.** The auditor assesses each paragraph separately, and it often quotes the opening condition of the article ("Providers of high-risk AI systems shall…") for the later paragraphs too.
- **Paraphrased quotes** (3.6%) are condensed rewrites, for example "Deployers shall monitor operation… inform providers…". They do not reach the report: the writer only shows a condition quote if it was verified.
- **The same checker runs online.** If the writer's summary or an action cites a reference that does not exist, it is replaced by a generic sentence before the report is shown.

### Audit

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Expected obligations found (test) | 15 / 17 | 17 / 17 | 17 / 17 |
| Expected obligations found (dev) | 9 / 10 | 8 / 10 | 8 / 10 |
| Article applied where it does not apply (dev + test, 7 checks) | 0 | 1 | 2 |
| Correct expected statuses (dev + test, 8 checks) | 7 / 8 | 7 / 8 | 7 / 8 |
| **Gap reported as met** | **0** | **0** | **0** |

In run 1, the unemployment-benefits case was an abstention, so it skipped research and audit: Articles 26 and 27 are missing for that reason. Every other audit error involves **Article 27** (fundamental rights impact assessment). Article 27(1) applies to deployers that are "bodies governed by public law, or are private entities providing public services", and to deployers of the credit-scoring and insurance systems in points 5(b) and (c) of Annex III. The pipeline:

- sometimes **misses** it for public bodies;
- sometimes **applies** it to a private employer that scores its employees (Annex III, point 4), which is outside that scope.

### Cost and latency

84 case runs (3 runs × 28 cases):

| Node | LLM calls | Input tokens | Output tokens | p50 latency | p95 latency |
|---|---|---|---|---|---|
| Classifier | 124 | 1,380,367 | 125,545 | 5.6 s | 10.7 s |
| Researcher | 71 | 20,080 | 2,230 | 2.5 s | 7.8 s |
| Auditor | 215 | 605,360 | 356,632 | 13.5 s | 55.1 s |
| Writer | 16 | 8,257 | 2,967 | 0.0 s | 4.1 s |
| **Total** | 426 | 2,014,064 | 487,374 | **22.5 s** | **54.6 s** |

- **Cost.** The estimate uses the paid-tier price of `gemini-3.5-flash-lite`: $0.30 per 1M input tokens and $2.50 per 1M output tokens, read on the [official pricing page](https://ai.google.dev/gemini-api/docs/pricing) on 2027-01-01. One audit costs $0.019 at p50 and $0.058 at p95; the 84 runs cost $1.82 in total. The actual cost was $0 (free tier). This estimate is a **floor**: thinking tokens are billed as output and may not all be reported by the OpenAI-compatible endpoint.
- **The classifier needs a second call in 48% of the runs** (40 / 84): its first answer fails validation and the corrective retry fixes it. That retry explains why the classifier uses 69% of all input tokens. It is the main cost to optimize.
- **The auditor dominates latency.** It handles several batches per case and generates long word-for-word quotes, and output tokens are the slow part.
- **Percentiles do not add up.** The auditor's p95 is higher than the total p95 because the total also includes fast cases that skip the audit (prohibited, out of scope, unclear).

## Known errors and limitations

- **Small sample.** With 20 test cases, the confidence interval of a single run is about 20 points wide. The numbers show the trend; they are not a guarantee.
- **One annotator.** The expected answers are the author's reading of the Act, checked against the official text but not reviewed by a lawyer.
- **One model.** All numbers come from `gemini-3.5-flash-lite`. The fallback providers (Groq, OpenRouter) were not evaluated.
- **LLM time only.** Latency counts LLM calls, retries included. It leaves out vector search, embeddings and the pause between cases.
- **Article 27 scope** is the main audit weakness (see [Audit](#audit)).
- **Classifier retries** (48% of the runs) double the cost of the largest prompt.
- **Transparency false positive.** A CV spell-checker is sometimes given transparency obligations it does not have.
- **A checker bug found while writing this report.** The citation checker marked "Article 3(49)(c)" and "Annex I, Section A" as unknown, although both exist: Article 3 has numbered points, not paragraphs, and only the points of a section are indexed. It was fixed, with tests, before the numbers above were computed. A checker needs testing too.

## Reproduce

Setup: see [Getting started](../README.md#getting-started).

These commands read saved results and **do not call an LLM** (a few seconds each):

```bash
# Classification: accuracy, confidence intervals, confusion matrix
uv run python -m ai_act_agent.eval_pipeline --score-only --results data/eval/pipeline_results_reasoning_first.json
# Baseline vs reasoning-first
uv run python -m ai_act_agent.eval_pipeline --compare data/eval/pipeline_results.json data/eval/pipeline_results_reasoning_first.json
# Citations: existence and faithfulness (one run)
uv run python -m ai_act_agent.eval_citations data/eval/pipeline_results_reasoning_first.json
# Audit quality and variance over the 3 runs
uv run python -m ai_act_agent.eval_audit data/eval/pipeline_results_reasoning_first.json data/eval/pipeline_results_reasoning_first_run2.json data/eval/pipeline_results_reasoning_first_run3.json
# Cost and latency
uv run python -m ai_act_agent.eval_cost data/eval/pipeline_results_reasoning_first.json data/eval/pipeline_results_reasoning_first_run2.json data/eval/pipeline_results_reasoning_first_run3.json
```

This command **calls the LLM**. It needs a `GEMINI_API_KEY` and a `GEMINI_MODEL` in `.env`, and takes about 15 minutes on the free tier. Rerun it to resume after provider errors:

```bash
uv run python -m ai_act_agent.eval_pipeline --results data/eval/my_run.json
```
