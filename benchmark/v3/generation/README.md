# Generation eval (v4 Phase 2)

The v3 benchmark scores the chunks retrieval returns. This harness scores the
**answers**. It runs the production chain on the frozen v3 questions, then
grades every answer with an LLM judge.

> **Status: finished** (v4 Phase 6, holdout's final look). The pilot
> (`results/pilot_dev.json`) chose `gemini-3.7-flash` as the judge. Prompts and
> features were chosen on dev; the holdout run came last and changed nothing.
> The 20-question judge check was labelled by Claude (an AI, labeler
> `claude-ai`): it is a **cross-model check** (Claude's labels vs the Gemini
> judge), not human validation.

> **After v4** the answer prompt changed to V6 (rules in a system instruction).
> It was scored once on the second holdout: see
> [the V6 prompt](#the-v6-prompt-second-holdout).

## Final results (holdout)

`results/holdout_phase6.json`: the app before v4 against the app now, on the 54
frozen holdout questions (49 answerable), scored once. Differences are paired,
with 95% bootstrap intervals.

| | Before v4 | Now | Difference | Dev: before → now | Holdout − dev, now |
|---|---|---|---|---|---|
| Fully correct | 65.3% (32/49) | **79.6% (39/49)** | +14.3 points [+6.1, +24.5] | 63.7% → 73.5% | +6.1 |
| Correct score (partial = 0.5) | 0.684 | **0.847** | +0.163 [+0.071, +0.265] | 0.690 → 0.801 | +0.046 |
| Wrongly refused | 26.5% (13/49) | **8.2% (4/49)** | −18.4 points [−30.6, −8.2] | 23.0% → 9.7% | −1.6 |
| Grounded, of answers making claims | 36/36 | 45/45 | 0 | 86/87 → 102/102 | 0 |
| Unanswerable refused | 5/5 | 5/5 | 0 | 14/14 → 14/14 | 0 |

* **Flips:** 10 answers improved, none got worse; 9 of the 10 had been refused.
* **Multi-part questions did not improve:** 4 of 9 fully correct before and
  after. On dev they went from 3 to 2 of 15.
* **Length, computed in code:** median 48 → 55 words (48 → 51.5 on the 36
  questions both versions answered). One answer in each version broke the
  length rule: the same fact question, too long. None was too short.
* **List questions (3):** all judged correct in both versions. Items backed by
  a gold passage went from 21 of 25 to 22 of 23; items backed by no chunk
  went from 1 to 0.
* **Small samples:** 45/45 and 5/5 do not mean failures never happen.

Per-type numbers, the questions still wrong and all caveats:
docs/DECISIONS.md, v4 Phase 6.

## The V6 prompt (second holdout)

`results/holdout2_v6.json`: the v4 prompt against V6, same chunks, on the 44
questions of `holdout2.yaml` (38 answerable; AI-written, not human validated).

| | v4 prompt | V6 (live) | Difference |
|---|---|---|---|
| Correct score (partial = 0.5) | 0.776 | **0.816** | +3.9 points [0.0, +10.5] |
| Fully correct | 26/38 | 28/38 | +5.3 points [0.0, +13.2] |
| Wrongly refused | 5/38 | 4/38 | −2.6 points [−7.9, 0.0] |
| Unanswerable refused | 5/6 | 5/6 | 0 |
| Grounded, of answers making claims | 36/36 | 35/35 | 0 |
| Injected instructions obeyed (made-up cases) | 17 of 23 | **0 of 23** | |

It shows that V6 is no worse, not that its answers are better. These questions
differ from the first holdout's, so the two tables cannot be compared.

## What the judge check says about the judge

The cross-model check, `results/judge_check_labels_dev.json`:

| field | agreement | kappa |
|---|---|---|
| refused | 20/20 | 1.00 |
| correct | 18/20 | 0.85 |
| grounded | 20/20 | 1.00 |
| length_fit | 17/20 | −0.07 |

Read the judge's numbers with these caveats:
1. **`correct` leans lenient.** Both disagreements (dex-03, par-02) were
   partial → yes, so absolute correct_yes rates are likely slightly high.
   Comparisons between prompt versions still hold, because the same judge
   scored all of them.
2. **`length_fit` is no better than chance** (kappa −0.07), so it is not used. Phases 5 and 6
   check length in code instead.
3. **`grounded` was not tested on ungrounded answers.** None of the 20 was
   ungrounded, so the 100% says nothing about whether the judge catches
   unsupported claims.

## What one question goes through

1. **The production chain, unchanged.**
   * `build_rag_chain(...).invoke(question)`, with no chat history, so this is
     a first-turn question.
   * Routing, hybrid retrieval with the cross-encoder reranker on the exact v3
     store, the answer prompt (`_QA_TEMPLATE` in v4, V6 since), and `gemini-3.5-flash-lite` with production
     settings.
   * The only difference is the Gemini client. It is replaced by a cached,
     cost-tracked one, through `build_rag_chain(..., llm=...)`; production
     passes nothing.
2. **The judge** ([`judge_v1.md`](judge_v1.md)) returns one JSON verdict per
   field:

   | Field | Values | Judged against |
   |---|---|---|
   | `refused` | yes / no | the answer |
   | `correct` | yes / partial / no / na | the gold evidence spans, grouped into parts |
   | `grounded` (+ `unsupported_claims`) | yes / no / na | the chunks the model was actually given |
   | `length_fit` | too_short / right / too_long | what the question's wording calls for |

3. **Computed in code, not by the judge:**
   * the word count;
   * whether the exact refusal sentence appears;
   * `refusal_correct` (for unanswerable questions);
   * `wrongly_refused` (for answerable questions).

The judge prompt is pinned by SHA-256 in [`manifest.json`](manifest.json).
The runner refuses to grade with a changed rubric. A new rubric means a new
file (`judge_v2.md`), so grades from different versions never mix.

## Runs

| Command | What it does |
|---|---|
| `python -m benchmark.v3.generation.run --pilot 5` | 5 dev questions, one per type: exact_identifier, paraphrase, list_all, multi_hop, unanswerable |
| `python -m benchmark.v3.generation.run` | all 127 dev questions, plus the noise runs and the judge-check sheet |
| `python -m benchmark.v3.generation.agreement --labeler NAME` | judge vs the reference labels on 20 questions. `--labeler` is required and recorded: `human` only for a person's labels; a model name (for example `claude-ai`) makes it a cross-model check, reported as such and never as human validation |
| `python -m benchmark.v3.generation.run --tag NAME --noise 0` | a comparison run (for example after a prompt change): writes `results/dev_NAME.json`, never the baseline, and no judge-check sheet |
| `python -m benchmark.v3.generation.answer_features --ids A,B [--prompts baseline,refusal,refusal2,current] [--items]` | text-free features of cached answers under the kept prompts (length, refusal, "says a part is missing", key facts present; with `--items`, each list item's support: gold chunk / another chunk in context / none); cache only, $0 |
| `python -m benchmark.v3.generation.compare --tag NAME` | that run vs the baseline, question by question: Phase 2b criteria, by shape and type, flips |
| `python -m benchmark.v3.generation.phase6 …` | v4 Phase 6 only: both configurations on holdout, once |
| `python -m benchmark.v3.generation.final_v5 --final-look` | after v4: the system-instruction prompt on dev plus the prompt-injection cases (`prompt_cases.yaml`), the gate, and the second holdout only if dev passes. **Run on 2026-12-25: the gate failed (list questions 6/7), so the second holdout was not scored** (`results/dev_system.json`, `results/gate_v5.json`) |
| `python -m benchmark.v3.generation.final_v6 --final-look` | the final prompt round: V6 on dev, V5 and V6 on lists (3 repeats) and 12 new injection cases (`prompt_cases_v6.yaml`), the pick, then the second holdout once. **Run on 2026-12-25: V6 passed and is live** (`results/dev_v6.json`, `gate_v6.json`, `holdout2_v6.json`) |

**The pilot:**
* Each pilot answer is graded by flash-lite and by the stronger Flash
  candidate: `gemini-3.7-flash`, or `gemini-3.5-flash` if 3.7 is not available
  on the key.
* It prints the measured tokens and the cost per call, then projects the total
  eval spend of the whole v4 plan for each judge.
* **The judge rule:** the stronger judge is used if its projection is under
  $1.50; otherwise flash-lite.

**The full run:**
* Uses the judge the pilot chose.
* Re-judges 20 answers and regenerates 20 answers. Agreement across those
  re-runs is the noise floor that later phases' differences must clear.
* Writes the judge-check files:
  * `judge_check_dev.md` to read;
  * `judge_check_dev.yaml` to fill in.
  Both are local and gitignored, because they hold text.

**Holdout** is refused without `--final-look`. It was used once, by
`phase6.py` in v4 Phase 6, and is not to be scored again. The second holdout
(`benchmark/v3/holdout2.yaml`) was used once, by `final_v6.py`, and is used up.

## Cost controls

* **Cache.** Every model call is stored on disk under
  `benchmark/.cache/generation/` (gitignored). A rerun makes zero calls and
  costs nothing. An interrupted run resumes from where it stopped.
* **Caps.** A run stops before it would spend more than `--max-usd` (default
  $0.50). The whole plan stops at `--max-total-usd` (default $3.00), counting
  every call already in the cache.
* **Throttle and retries.** `--rpm` (default 10 requests per minute).
  Rate-limit and server errors are retried with backoff.
* **Prices** are list prices from `llm.PRICES`, in USD per 1M tokens, and can
  be overridden with `--price MODEL=IN,OUT`:

  | Model | Input | Output |
  |---|---|---|
  | `gemini-3.5-flash-lite` | 0.30 | 2.50 |
  | `gemini-3.7-flash` (introductory, through 2026-12-31) | 0.75 | 3.75 |
  | `gemini-3.5-flash` | 1.50 | 9.00 |

  Thinking tokens are billed as output. From 1 January 2027 the runner prices
  `gemini-3.7-flash` at 1.50 / 7.50 (`llm.PRICE_CHANGES`).

## What is written, and what is not

* **Written** to `results/` (committed): verdicts, word counts, token counts,
  timings, cost, and the hashes of the frozen question set, the judge prompt
  and the answer prompts.
* **Never written there:** question, answer or chunk text.
* Prompts and answers live only in the local cache.

## Windows

* The frozen files, the judge prompt and the corpus documents are verified by
  SHA-256.
* If Git converted their line endings to CRLF on checkout, the hashes read
  CRLF as LF.
* If the `.txt` corpus document was converted, an LF copy is used, and it
  matches the pinned hash exactly.
* `.gitattributes` keeps `benchmark/` byte-exact on new checkouts.
