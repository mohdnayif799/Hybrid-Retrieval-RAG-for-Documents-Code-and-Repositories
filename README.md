# Hybrid-Retrieval RAG for Documents & Code Repositories

[![CI](https://github.com/mohdnayif799/Hybrid-Retrieval-RAG-for-Documents-Code-and-Repositories/actions/workflows/ci.yml/badge.svg)](https://github.com/mohdnayif799/Hybrid-Retrieval-RAG-for-Documents-Code-and-Repositories/actions/workflows/ci.yml)

**Demo video:** https://www.loom.com/share/96f1c180f189434389c8ef091fe2ed2c

> **The live demo is paused for now**, so its public URL does not respond. The video above shows the app working, and you can [run it locally](#installation).


A retrieval-augmented question answering system for **documents and source code**. Upload PDFs, Word documents, presentations or plain text — or paste a GitHub repository URL — and ask questions that are answered strictly from the indexed material, with citations that point to the exact page, slide, character offset, or `file.py:line`.

Retrieval is **two-stage**: dense vector search for meaning and BM25 for exact terms build a candidate pool, and a cross-encoder reranker picks the chunks that go into the prompt. A controlled retrieval evaluation (181 hand-labelled queries over a 1,222-chunk corpus, frozen into a dev/holdout split, scored with paired confidence intervals) measures where each part helps and where it doesn't (see [Evaluation](#evaluation) and [docs/DECISIONS.md](docs/DECISIONS.md)). Each conversation is an isolated workspace with its own vector store, and documents and repositories can be indexed side by side in the same chat.

---

## Table of Contents

- [Demo](#demo)
- [Demo mode](#demo-mode)
- [Deployment](#deployment)
- [What the system does](#what-the-system-does)
- [Grounding behaviour](#grounding-behaviour)
- [Retrieval architecture](#retrieval-architecture)
- [GitHub repository ingestion](#github-repository-ingestion)
- [Code-aware chunking and citations](#code-aware-chunking-and-citations)
- [Architecture](#architecture)
- [Testing](#testing)
- [Engineering problems solved](#engineering-problems-solved)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Evaluation](#evaluation)
- [Known limitations](#known-limitations)
- [Technology stack](#technology-stack)
- [Roadmap](#roadmap)

---

## Demo

The live demo is paused. **[Watch the demo video](https://www.loom.com/share/96f1c180f189434389c8ef091fe2ed2c)**, or see the screenshots below.

### Document QA

![Document QA](assets/demo-document-qa.png)

Uploading a `.docx` file and asking natural-language questions about it. Each answer lists its source chunks, and the chat's title is generated automatically from the first question.

### GitHub Repository Ingestion

![GitHub repository ingestion and Q&A](assets/demo-github-ingestion.png)

A public GitHub repository (this project's own) ingested from the sidebar and queried in the same chat. Answers cite exact files and line numbers — `src/repo_ingestion.py — L63, L92, L254`.

### Hybrid Retrieval / Source Citations

![Source Chunks Used panel with retrieval provenance](assets/demo-hybrid-retrieval-citations.png)

The *Source Chunks Used* panel, expanded to show retrieved chunks alongside their provenance badge — `⭐ semantic + keyword` marks a chunk both retrievers agreed on.

### Multi-Chat Isolation

![Multiple independent chats in the sidebar](assets/demo-multi-chat.png)

Independent, LLM-titled chats in the sidebar. Each keeps its own sources, history and vector store.


## Demo mode

The public Cloud Run demo is paused for now. When it is running, it is intentionally rate-limited and resource-bounded:

- **5 queries per browser session** when using the shared Gemini key.
- Visitors can optionally provide their **own Gemini API key** to bypass the shared demo limit.
- Document uploads are limited to **10 MB**.
- GitHub repository ingestion is limited to **300 files / 20 MB**.
- The **Try an example** option uses a bundled snapshot of `pallets/itsdangerous` **2.2.0**, so the example works without depending on GitHub API availability.
- The bundled `itsdangerous` source is distributed under its **BSD-3-Clause license**.

## Deployment

The production demo is containerized with Docker and deployed to **Google Cloud Run** in `asia-south1` (Mumbai).

**It is paused on purpose:** the service's ingress is set to `internal`, so the public URL does not answer. Merges to `main` still build, deploy and verify new revisions.

- Docker image stored in **Artifact Registry**.
- Runtime secret stored in **Secret Manager** and exposed as `GOOGLE_API_KEY`.
- Cloud Run uses a dedicated least-privilege service account: `rag-runtime`.
- **1 vCPU / 2 GiB RAM**.
- **Min instances: 0** for scale-to-zero when idle.
- **Max instances: 1** for cost control.
- **Concurrency: 10**.
- **Session affinity enabled** for the Streamlit app.
- **Continuous deployment:** on every push to `main`, after the lint/test and Docker smoke-test jobs pass, GitHub Actions builds and checks the image, pushes it to Artifact Registry and deploys it to Cloud Run by digest, then verifies that the new revision is ready and serves 100% of traffic, and checks the live health endpoint. While the service is paused (ingress is not `all`), the health check is skipped with a notice. It authenticates with Workload Identity Federation (no stored keys) as a separate deployer service account, `github-deployer-rag`. Pull requests and other branches run CI only.


## What the system does

| Capability | Description |
|---|---|
| **Document ingestion** | PDF, DOCX, DOC, PPTX, TXT, MD — one Document per page, slide or file |
| **OCR fallback** | Scanned PDF pages are detected per page and routed through EasyOCR; typed pages use fast text extraction |
| **GitHub ingestion** | Paste a public repository URL; source and documentation files are indexed alongside uploaded documents |
| **Hybrid retrieval** | Dense + BM25 candidate pool, reordered by a cross-encoder reranker; falls back gracefully if a component is missing or slow |
| **Grounded answers** | Answers are constrained to retrieved context, with an explicit refusal when evidence is insufficient |
| **Exact citations** | Page numbers for PDF, slide numbers for PPTX, character offsets for TXT/MD, `path/file.py:line` for repository code |
| **Sources per answer** | The latest answer shows its sources in full; each earlier answer keeps its own sources in a collapsed "Sources" expander beneath it |
| **Retrieval provenance** | Every returned chunk records whether it was found by semantic search, keyword search, or both |
| **Multi-chat workspace** | Independent conversations, each with their own sources, history and vector store |
| **Incremental indexing** | Adding a second source appends to the existing store rather than rebuilding it |
| **Small-document mode** | A chat whose documents total 2,000 tokens or less (a one-page resume, a short note) skips retrieval and the model reads every document whole, so list and summary questions see everything. Sources say "whole document". `RAG_SMALL_DOCS=off` disables it |
| **List and summary context** | Questions the intent rules tag as list or summary get the neighbouring chunks of their top 3 results (same page, merged without repeating overlaps, at most 12 chunks), so a list cut at a chunk boundary arrives whole |
| **Typo correction** | Misspelled words are corrected against the chat's own vocabulary before retrieval (no LLM call, under 1 ms); identifiers, English words and anything ambiguous are left alone |
| **Conversational memory** | Follow-ups such as "what about the next one?" are rewritten into standalone queries before retrieval |
| **Session response cache** | A repeated question is served from an in-memory cache without an LLM call. The cache is keyed by chat, the chat's document set and the question, so adding documents invalidates it; follow-ups that depend on earlier turns bypass it |
| **LLM-generated titles** | The first question in a chat produces a concise title |

---

## Grounding behaviour

Grounding is enforced by prompt construction and by routing, not by a post-hoc filter. Two code paths exist, and which one runs is decided before any retrieval happens; the conversational path then distinguishes two situations by which context it injects into the prompt.

**1. Retrieval path (documents or a repository are indexed, and the message is a real question).**
The answer prompt keeps its rules in a system instruction, apart from the documents, the chat history and the question, and tells the model to treat document text as data. It instructs the model to use only the supplied context and, when the context does not contain the answer, to reply with a fixed refusal string:

> `I don't have enough information in the provided documents to answer this.`

This is a prompt-level instruction, not a deterministic code check — retrieval always runs and the model is always called on this path, regardless of how many chunks come back; the model is relied on to recognise insufficient context and emit that exact sentence. Conversation history is passed alongside the retrieved context, explicitly labelled as usable for resolving references such as "them" or "next" but **not** as a source of facts. This matters: without the separation, the model would answer follow-ups from what it said earlier rather than from what was retrieved.

**2. Conversational path (no sources indexed in this chat).**
The system prompt states plainly that no document context was supplied. If the user refers to "the document", "the PDF", "chapter X" or asks for a summary of uploaded content, the model is instructed to say a document must be uploaded first rather than guess. General-knowledge questions may be answered from the model's own knowledge — but the prompt forbids ever claiming that such an answer came from an uploaded document.

**3. Conversational path (sources exist, but the message is small talk).**
A deterministic, zero-API-cost classifier recognises greetings, thanks, acknowledgements and identity questions. It uses `re.fullmatch` against the entire normalised message rather than a substring search, so a compound message like *"Thanks, and what does chapter 3 say?"* fails every pattern and correctly reaches the retriever. A false positive — a real question misrouted as small talk — is the expensive error, which is why the matching is deliberately conservative. A false negative merely wastes a retrieval; the answer prompt contains a secondary instruction that handles small talk gracefully if it reaches that far.

Situations 2 and 3 are served by one shared conversational-response function, parameterised by whether sources exist, rather than by separate code branches — the routing decision itself is a single two-way check (`no sources OR small talk` → conversational, else → retrieval), not a three-way dispatch.

**What this does not do.** There is no separate verification model checking the answer against the context after generation. Grounding rests on prompt constraints and on retrieval quality. A refusal is evidence that retrieval found nothing usable; it is not proof that the material is absent from the corpus.

---

## Retrieval architecture

Retrieval runs in two stages. The first gathers candidates with two methods that fail in opposite directions; the second reads each candidate against the question and keeps the best five. Every choice below was measured on the v3 benchmark; the numbers are in [docs/DECISIONS.md](docs/DECISIONS.md).

### Stage 0: typo correction

Before retrieval, `src/query_understanding.py` corrects misspelled words against the **chat's own corpus vocabulary** (the BM25 tokens), so `timout` matches the documents' `timeout`. Words within Damerau-Levenshtein distance 1 (4-7 letters) or 2 (8+) of a corpus word are candidates. The nearest wins, then the more frequent, and an ambiguous word is left alone. It never touches a word that occurs in the corpus, a common English word or its inflections (a bundled 21k-word list), code-like words (`snake_case`, `CamelCase`, `ALLCAPS`, dotted or called names, backticks, digits) or a word's first letter. Only the retrieval query is corrected: the answer prompt keeps the user's words.

On the benchmark's dev split, it took the 7 real misspelled questions from Hit@5 4/7 to 7/7 and changed 2 of 120 clean questions (British spellings normalised; both kept Hit@5). p95 latency is 0.2 ms per query; the index takes 2.4 MB and 0.14 s to build per store, once. A flash-lite LLM rewrite was measured as the alternative and did no better (Hit@5 −0.95 points [−3.8, +1.9] on the misspelled and synthetic-typo sets), at the cost of one more Gemini call per question ([docs/DECISIONS.md](docs/DECISIONS.md), v4 Phase 3). The log line adds `typo_fixes=N intent=label`, with counts and labels only.

### Small-document mode

A chat whose documents total 2,000 tokens or less (characters / 4, overlaps removed) skips retrieval: the model gets every page, rebuilt in order from its chunks and labelled by file and page (`src/context_builder.py`), and the sources say "whole document". A list or summary question about a one-page resume or note therefore sees everything, whatever the intent rules say. `RAG_SMALL_DOCS=off` disables it.

On the dev split it answered 13/13 small-document questions correctly (12/13 with retrieval) and refused 16/16 unanswerable ones. It is slightly faster than retrieval (median 0.66 s vs 0.80 s on a laptop; about 0.3 s faster on the Cloud Run estimate), because the gain comes from skipping retrieval; model time and prompt size are about the same for documents this small. The limit was lowered from a planned 8,000 tokens to 2,000 because only documents up to about 1,700 tokens were tested ([docs/DECISIONS.md](docs/DECISIONS.md)).

### Stage 2: cross-encoder reranking

`cross-encoder/ms-marco-MiniLM-L6-v2` scores each (question, chunk) pair for the pool's top 20, and the best 5 go into the prompt. Unlike the embedding model, it reads the question and the chunk together, which is what fixes ranking. On dev, Hit@1 rose from 39.8 to 54.9 and Hit@5 from 73.5 to 81.4. On the holdout split, scored once to confirm, Hit@5 rose from 73.5 to 89.8.

It costs about 1.0–1.3 s per question on one vCPU (20 pairs, batch 4) and about 140 MB of memory. The model is baked into the Docker image and warmed in a background thread when the app first renders, so the first question does not pay for loading it.

### List and summary questions: neighbouring chunks

A question the intent rules tag as list or summary also gets the neighbours of its top 3 chunks: the chunk before and after on the same page, two when a bulleted or numbered list runs across the boundary, merged without repeating the overlap, at most 12 chunks. On dev, the share of a list's chunks in the context rose from 69.1% to 88.1% for about 1,000 more prompt tokens; more reranked chunks alone (k = 8, 10 or 12) reached only 78.6%, because the missing items sit next to the chunks already found. Every other question keeps exactly its top 5. `RAG_LIST_CONTEXT=off` restores the plain top 5.

This is what fixes a list question on a resume whose skills run across chunks: in the test suite, the plain top 5 brings 28 of 30 skills, and the list context brings all 30. On dev, the answers to the 10 list questions lost nothing: correct went up for 3 and down for none, and list items supported by a gold passage rose from 55 to 69, with none stitched or invented.

### Fallbacks: retrieval never breaks

| Failure | What happens |
|---|---|
| `rank_bm25` missing or the BM25 index fails to build | The pool is dense-only; reranking still runs |
| The reranker cannot load | The pool's fused order is used |
| Reranking raises, or exceeds its 3-second budget | That question keeps the pool's fused order |
| A chat has fewer than 50 chunks | The pool uses whatever exists |

Each question writes one log line (`retrieval pool=… reranked=… rerank_ms=… top1_score=… fallback=… bm25=… typo_fixes=… intent=…`). It never includes the question or chunk text.

Every returned chunk carries a `retrieval` field recording which retriever surfaced it, rendered in the UI as **🧠 semantic**, **🔍 keyword** or **⭐ semantic + keyword**, so the contribution is inspectable per query rather than assumed. A README pin (inject the repository README into the results) existed before; it never turned a missed repository-identity question into a hit on the benchmark and cost two other queries their answer, so it is off by default (`HybridRetriever(surface_readme=True)` to enable).

---

## GitHub repository ingestion

A public repository can be indexed as a source alongside uploaded documents.

```
GitHub URL
   │  strict parsing — github.com only, owner/repo validated against a narrow charset
   ▼
Resolve ref + size          1 API call: default branch, and repo size checked BEFORE download
   ▼
Download tarball            1 request to the archive endpoint, streamed with a size cap
   ▼
Stream + filter             tarfile read in memory; never extracted to disk
   ▼
Code-aware chunking         RecursiveCharacterTextSplitter, per-language separators
   ▼
Chroma + BM25               same store, same retriever as uploaded documents
   ▼
Grounded answer + src/file.py:142 citations
```

### Why an archive rather than the Contents API

One request downloads the whole repository. Walking the Contents API file by file would exhaust the 60 requests/hour unauthenticated limit on a single medium repository. An optional personal access token raises that ceiling and is used only for the request — it is never stored.

### Safety constraints that actually exist in the implementation

| Constraint | Value | Purpose |
|---|---|---|
| Host allowlist | `github.com` only | Owner and repo are validated against a narrow charset before being interpolated into an `api.github.com` URL, so a crafted URL cannot redirect the request elsewhere |
| No disk extraction | — | Members are streamed and read into memory. Nothing attacker-controlled is used as a write path, so path traversal and symlink escapes are structurally impossible rather than mitigated |
| Regular files only | — | Symlinks, hardlinks, devices and directories are skipped before any read |
| Path validation | — | Absolute paths and `..` segments are rejected even though nothing is written, because the path becomes a citation shown to the user |
| Repository size | 200 MB | Checked from the API response before any bytes are transferred |
| Archive download | ~157 MB | Streamed with a running cap |
| Archive expansion | 2 GB | Guard summed from tar headers before any member is read — an absolute ceiling, not a compression-ratio check |
| Per file | 512 KB | Larger files are skipped, not fatal |
| Indexable files | 3,000 | **Hard refusal.** A silently truncated index answers "I don't have enough information" for content the user believes is indexed |
| Retained text | ~41 MB | Bounds what is kept |

### Filtering

Four layers, cheapest first: a directory blocklist (`.git`, `node_modules`, `venv`, `dist`, `build`, `__pycache__`, `.idea`, `.terraform`, and others), a filename blocklist (lockfiles, `.DS_Store`), a suffix blocklist (binaries, images, archives, `.min.js`, sourcemaps), and an **extension allowlist** of 50 source and documentation types (30 mapped to a specific language for chunking, 20 more indexed with a generic splitter). Files that survive are then UTF-8 decoded — catching binaries with text extensions — and screened for a maximum line length, which catches minified or generated output that carries no `.min` marker.

The UI reports what was filtered and why, so an unexpectedly small index is visible rather than silent.

### Coexistence with documents

Repository chunks land in the same per-chat Chroma store as uploaded documents, and both indexes are built over the combined corpus. A single chat can hold a PDF and a repository, and one answer can cite both. Sources are labelled by type so the two never blur together.

---

## Code-aware chunking and citations

**Chunking.** Repository source files are split with `RecursiveCharacterTextSplitter`, using separators fetched per language through `get_separators_for_language()` — splitting Python at `\nclass ` and `\ndef `, JavaScript at function boundaries, Markdown at headings. 30 file extensions map to 22 languages; anything unmapped falls back to the generic splitter. Because the supported language set varies across `langchain-text-splitters` releases, separator availability is checked at runtime rather than assumed.

Code uses `chunk_size=800`, `chunk_overlap=100` against the document defaults of `1000/200`. These are **heuristics, not measured optima** — code is denser than prose and language separators already cut at semantic boundaries, so less overlap is needed.

Language-aware splitting is applied **only** to chunks whose `source_type` is `repo`, never on file extension alone. `.md` and `.txt` exist in both worlds: an uploaded README must keep the chunking it already had, while a repository README should be split on headings. Extension cannot distinguish those cases; source type can.

**Citations.** Repository chunks carry the repository-relative path, the repo slug, the ref, and a starting line number computed after splitting from the chunk's character offset within its file:

```
🐍 owner/repo · src/rag_chain.py — L88, L142
📕 handbook.pdf — Page 3, Page 7
```

The source-chunk panel shows the fully qualified reference `src/rag_chain.py:142` alongside the retriever that found it.

**Nested files with the same basename stay distinct.** Citations group on `(source type, repo, full relative path)` rather than the filename, so every `__init__.py` in a package tree is cited separately instead of collapsing into one ambiguous entry. Uploaded files group by basename alone, since two different uploads sharing a filename is prevented separately, at upload time, by per-chat name deduplication. Display names are also escaped before rendering, because a path like `pkg/__init__.py` would otherwise be interpreted as Markdown emphasis and displayed as a path that does not exist.

---

## Architecture

**Ingestion, once per upload**

<p align="center"><img src="docs/images/rag_ingestion.png" alt="RAG ingestion pipeline, run once per upload" width="880"></p>

**Each question**

<p align="center"><img src="docs/images/rag_question.png" alt="RAG question pipeline, run on every question" width="880"></p>

Blue boxes are code, orange boxes are model calls.

**Call budget per question.** A casual message, or a question in a chat with no sources yet, costs one Gemini call. A first RAG question in a chat costs one call (retrieval plus generation; the rewriter is skipped when there is no history); a follow-up costs two — one to rewrite the query, one to answer. Retrieval itself costs nothing. Independently of routing, the very first message in a new chat triggers one additional call to generate a short chat title.

---

## Testing

No test needs an API key or downloads a model, so the suite is fast and costs no API quota. The ranking, ingestion, chunking and citation logic is deliberately kept in modules that import neither Streamlit, ChromaDB nor the embedding model. The files that exercise the Streamlit UI, real ChromaDB store eviction and the lazy OCR import need the full requirements installed and skip themselves without them; CI installs everything, so nothing is skipped there.

```bash
python -m pytest tests/ -q
# 685 passed, 58 subtests passed
```

| Test file | Tests run | Test functions | Covers |
|---|---|---|---|
| `test_hybrid_retrieval.py` | 50 | 50 | Tokenization (whole identifiers plus parts, stopwords kept inside identifiers), BM25 scoring and candidacy, RRF fusion and dedup, the opt-in README pin, retriever determinism |
| `test_reranking.py` | 25 | 25 | Two-stage retrieval: min-max fusion, reranker batching and its 3 s budget, load failure, every fallback (no BM25, no reranker, reranker error or timeout, empty pool), a real 3-chunk Chroma store, log lines that never contain the question or chunk text, the startup warm-up |
| `test_query_understanding.py` | 43 | 16 | Typo correction: misspellings of corpus words fixed; corpus words, English words and their inflections, code-like words, short words and first letters left alone; ambiguity and distance limits; the compact index against brute force; the retriever corrects only its search query and logs counts, never text; p95 under 20 ms on a 1,000-chunk store; the intent rules; the pre-registered multi-part trigger and its split |
| `test_multi_part.py` | 8 | 8 | v4 Phase 5b: retrieval options for multi-part questions, gated by the trigger: untriggered questions unchanged, the split reranks each part within the same 20 pairs and budget, the LLM decomposer path, the wide pool's 40 pairs, the switch, the comparison's selection rule (R1, R2, the latency gate and the 3 s rerank budget), and the typo-correction switch |
| `test_definition_lookup.py` | 20 | 11 | Definition lookup (off): definition lines in several languages, which names are followed, the token and chunk limits, unchanged top chunks, list questions left alone, and the recorded dev result that keeps it off |
| `test_answer_prompt.py` | 15 | 12 | The system-instruction prompt: rules kept apart from documents, history and question, a document cannot close its block, the old prompt byte for byte unchanged, the prompt-injection cases and their scoring |
| `test_final_v5.py` | 19 | 12 | The after-v4 runner: each dev rule can fail, the recorded gate reproduces and matches the shipped default, the rule after a holdout look, dated prices, the cost estimate, the spending cap |
| `test_final_v6.py` | 35 | 18 | The final prompt round: V6 is V5 with exactly the four registered edits, the new injection cases, every dev, list, injection, pick and shipping rule, ungraded answers counted against the new prompt, and the live default tied to the recorded holdout result |
| `test_answer_display.py` | 23 | 3 | No markdown image survives in shown text, in 16 forms including fake code blocks, while code and links stay as they are |
| `test_holdout2.py` | 5 | 5 | The second holdout: frozen, labelled as AI-written, no question reused |
| `test_phase3_eval.py` | 31 | 21 | The Phase 3 measurement and the LLM rewrite comparison, and the Phase 4 report, offline: the pre-registered typo and noise rules, intent per class and confusions, the cost estimate from the cache, a fake-model run, criteria L3 and S1-S3 and the new-call guard, the small-document re-test's alternating order and latency gate, Phase 6's final-look guard, length flags, paired comparison and per-arm configuration, committed results without question text, and the committed holdout summary recomputed from its per-question verdicts |
| `test_context_builder.py` | 13 | 13 | v4 Phase 4: pages rebuilt from overlapping chunks, neighbours on the same page (two when a list continues), the 12-chunk cap, an unchanged context when no neighbour is added, the small-document limit, the retriever's intent gate and its switch, and the resume case end to end on a real store with a fake LLM: on the shipped path a skills list spanning chunks reaches the model whole only with the list context (28 of 30 skills without it); with small-document mode on (the default), the whole document and "whole document" in the sources; the 2,000-token limit; the switch |
| `test_repo_ingestion.py` | 47 | 22 | URL parsing and rejection, path traversal, symlink entries, archive filtering, size/count/bomb limits, repository metadata |
| `test_citations.py` | 25 | 25 | Location formatting per source type, path-vs-basename grouping, Markdown-safe rendering, location ordering |
| `test_chunking.py` | 13 | 13 | Language dispatch, line-number accuracy, and a regression test asserting document chunking is byte-identical to the pre-change implementation |
| `test_repo_pipeline.py` | 11 | 11 | End-to-end archive → documents → chunks → hybrid retrieval → citations, plus Chroma metadata-type compatibility |
| `test_store_paths.py` | 8 | 8 | Store-directory namespacing and cleanup isolation |
| `test_casual_detection.py` | 11 (+58 subtests) | 11 | Casual-message classification and, critically, that compound messages are not misrouted |
| `test_benchmark_metrics.py` | 37 | 35 | `benchmark.metrics` — Hit@K, MRR@K, Recall@K — against synthetic fixtures |
| `test_benchmark_specs.py` | 28 | 26 | Benchmark ground-truth and specification handling introduced for the range-level document scoring in evaluation v2 |
| `test_benchmark_sweep.py` | 22 | 16 | Configuration-sweep harness wiring for the tested-but-not-shipped configurations in [Evaluation](#evaluation) |
| `test_benchmark_v3.py` | 48 | 48 | v3 benchmark: span gold resolution and evidence checks, near-duplicate rules, rank and coverage metrics, paired bootstrap, the stratified split and freeze verification, the harness end to end on the production retrieval path (fake embedder and reranker), its refusal to score an unfrozen set or a production path without its reranker, and that the committed frozen files, the frozen synthetic typo set and the dev results still match the code, with a fingerprint that ignores Windows line endings |
| `test_store_registry.py` | 14 | 11 | Chat-store eviction policy: idle timeout, count and size budgets, least-recently-used order, never evicting the store in use, settings from environment variables |
| `test_app_ui.py` | 22 | 22 | Headless Streamlit `AppTest` runs of `app.py`: demo-key counter and limit, quota and failure messages, model choice, the example chip, the evicted-store notice, the sources toggle (only the latest answer in full, earlier answers' own sources collapsed beneath them), and the response cache (a repeated question, a document added after a cached answer, the same question in two chats, a history-dependent follow-up) |
| `test_response_cache.py` | 25 | 11 | Response-cache rules: the document-set digest, the key (chat, documents, question), and which follow-ups depend on earlier turns |
| `test_generation_eval.py` | 58 | 53 | Generation eval harness with a fake model: the call cache (a rerun makes no calls), the spend cap, retries and the thinking-setting fallback, judge parsing and derived fields, the pinned judge prompt, the cost projection and the judge-model rule, aggregation, judge-vs-labels agreement (with the labeler recorded: an AI labeler makes it a cross-model check, never human validation), results files without text, CRLF checkouts, `build_rag_chain`'s injected model, the 2b criteria reported as not applicable when the answer prompt did not change, and the harness's own rate-limit wait and retry back-off recorded apart from the model call and excluded from latency, and dropped connections retried with back-off |
| `test_example_repo.py` | 12 | 9 | Bundled example tarball checksum and offline loading, local archive ingestion, repository limits from environment variables |
| `test_query_log.py` | 7 | 7 | Per-query log line, Gemini quota-error detection, key redaction, Gemini call counting through the RAG chain |
| `test_demo_key.py` | 3 | 2 | Shared demo key detection |
| `test_store_dir_env.py` | 3 | 3 | `RAG_STORE_DIR` placement of per-chat stores |
| `test_store_eviction.py` | 3 | 3 | Eviction against real ChromaDB: stops Chroma, closes its files, deletes the store, drops stale BM25 entries |
| `test_lazy_ocr_import.py` | 1 | 1 | EasyOCR is not imported until a page actually needs OCR |

"Tests run" comes from an actual `python -m pytest tests/ -q` run; "Test functions" is counted from the current source (`def test_*`, including class-based methods). The run reports more passes than functions because `test_repo_ingestion.py`, three of the benchmark files, `test_store_registry.py`, `test_example_repo.py`, `test_demo_key.py`, `test_response_cache.py`, `test_generation_eval.py`, `test_query_understanding.py`, `test_phase3_eval.py`, `test_definition_lookup.py`, `test_answer_prompt.py`, `test_final_v5.py`, `test_final_v6.py` and `test_answer_display.py` use `@pytest.mark.parametrize` to run one function over several cases, and `test_casual_detection.py`'s `subTest` blocks report separately. That is why `pytest -q` totals 685 passed, with 58 subtests, from 531 test functions.

None of the benchmark tests assert on a measured, corpus-dependent number: they exercise the scoring and configuration code against fixed synthetic fixtures, since the actual benchmark numbers in [Evaluation](#evaluation) are measurements, not invariants, and move if the corpus does.

### Browser check: sources toggle

```bash
PYTHON=python node scripts/ui_sources_check.js
```

Runs the app with a fake Gemini client and a fake chain (`scripts/ui_fake_app.py`), asks three questions in headless Chromium through Playwright, and checks what a visitor sees: only the latest answer's sources are shown in full, each earlier answer has its own closed "Sources" expander, and opening one shows that answer's citations and chunks only. Screenshots go to `.ui-check/`. It needs Node with the `playwright` package and a Chromium for it; it is not part of the pytest suite.

### Repository retrieval smoke test

```bash
python smoke_repo_retrieval.py
```

This packs the project's own source tree into a GitHub-shaped tarball and pushes it through the real ingestion path — archive reading, filtering, language chunking, line numbering, BM25 indexing, RRF fusion and citation rendering are all real. It verifies:

- **Filtering** — `.git`, `__pycache__` and unsupported types are excluded; all surviving paths are relative; ingestion order is deterministic
- **Chunking** — chunks are produced, every chunk carries a start line, chunk keys are unique, and all metadata values are Chroma-compatible scalars
- **Line-number accuracy** — every reported line number is checked by reading that line back out of the source file it claims to come from
- **BM25 retrieval** — natural-language queries reach the functions they name
- **RRF fusion** — a chunk the dense retriever did not return is recovered by the lexical side
- **Provenance** — every result carries its retriever origin and fusion score
- **Citations** — every reference renders as `path:line`

The dense retriever is stubbed (it needs `torch` and ChromaDB, which this script deliberately avoids), so it exercises everything except the embedding model itself. It makes **no Gemini API calls** — retrieval runs entirely before generation.

---

## Engineering problems solved

| Problem | Root cause | Resolution |
|---|---|---|
| Documents disappearing after a second upload | Two concurrent SQLite clients on one ChromaDB file cause write conflicts on Windows | Clear the cached connection and run `gc.collect()` before opening the append client; the create path now uses the cached client so only one is ever open |
| Running the evaluation script deleted live chats | Cleanup globbed `chroma_db*` and removed every store except the one it had just created, including stores belonging to open Streamlit chats | Evaluation stores use a separate `chroma_eval_` namespace, so the destructive glob cannot name chat data. Structural, not a guard clause |
| All retrieved chunks came from one document | Cosine top-k clusters on whichever source scores highest | MMR over a larger candidate pool |
| Exact identifiers were unreachable in JS/Java/Go code | The tokenizer lowercased before splitting, so `_` was a word boundary by accident and camelCase collapsed into one token — BM25 returned nothing, and hybrid silently degraded to dense-only on exactly the queries where dense is weakest | Split identifier case boundaries before lowercasing, applied identically to corpus and query |
| BM25 returned nothing on small corpora | Okapi IDF goes negative for terms in more than half the corpus, and the hit filter used `score > 0` | Candidacy decided by query-term overlap, which is corpus-size independent |
| `pkg/__init__.py` displayed as `pkg/init.py` | Markdown reads `__init__` at a word boundary as strong emphasis. The test asserted on the Markdown source, which did contain the path, so it passed while the rendered output was wrong | Escape display names, and assert on rendered output in the test |
| Citations merged unrelated files | Grouping used `os.path.basename`, so every `__init__.py` in a repository became one entry | Group on the full relative path plus source type |
| Sources vanished from earlier answers | Sources were rendered only in the live response path and never stored on the message | Sources are persisted with each assistant message and drawn by a single renderer shared with the history replay |
| `"tell me about them"` returned nothing | The retriever received the raw follow-up with no idea what "them" meant | Query rewriting pass before retrieval, with a guard that falls back to the original question if the rewrite looks like a model preamble rather than a query |
| Scanned PDFs produced empty chunks | `PyPDFLoader` cannot extract text from image-only pages | Per-page OCR fallback below a character threshold, rendered via PyMuPDF and read by EasyOCR across a small thread pool |
| A configuration sweep showed a rank "improve" from `k=6`, which should be impossible — truncation can only drop candidates, never reorder them | Merely opening and querying a Chroma store rewrites `chroma.sqlite3` on disk, so the dense candidate list for some queries can differ across separate process launches against the very same store directory | Recompute the baseline configuration in the same process as the configurations being compared, so every arm sees one identical candidate list; cross-checked against the previously published baseline with 0 mismatches out of 39 queries |
| Ctrl+C opened the clear-cache dialog | A Streamlit hotkey fires on the `keyup` for `C`; releasing the modifier first made it look like a bare keypress | Fixed upstream in Streamlit 1.63.0, which is now the minimum version |

---

## Project structure

```
Hybrid-Retrieval-RAG-for-Documents-Code-and-Repositories/
│
├── app.py                       # Streamlit UI, chat state, ingestion controls
├── demo_key.py                  # Shared/rate-limited API key for a public demo deployment
├── evaluate_retrieval.py        # v1/v2 retrieval evaluation harness (legacy; see benchmark/v3)
├── evaluate_citations.py        # Citation verification against real source files
├── smoke_repo_retrieval.py      # Retrieval-only smoke test against a real source tree
├── requirements.txt
├── pytest.ini
│
├── src/
│   ├── data_ingestion.py        # Format router, per-page OCR fallback
│   ├── repo_ingestion.py        # GitHub URL parsing, archive streaming, filtering
│   ├── chunking.py              # Single chunking entry point, language dispatch, line numbers
│   ├── code_languages.py        # Extension -> Language map, indexable extensions
│   ├── vector_store.py          # Chroma create/append/load, batched embedding, store stats
│   ├── store_paths.py           # Store directory naming and cleanup rules
│   ├── query_understanding.py   # Typo correction against the corpus vocabulary; intent rules
│   ├── context_builder.py       # Neighbour chunks, overlap-free merging, small-document mode
│   ├── definition_lookup.py     # Definitions of names used in the top chunks (tested, off)
│   ├── data/english_words.txt   # Protected English words (bert-base-uncased vocabulary, Apache-2.0)
│   ├── hybrid_retrieval.py      # BM25 index, candidate pool, two-stage HybridRetriever
│   ├── reranker.py              # Cross-encoder reranker: loading, time budget, warm-up
│   ├── answer_display.py        # Answers shown without loading images
│   ├── citations.py             # Citation formatting and grouping
│   ├── response_cache.py        # When a chat may reuse a cached answer
│   └── rag_chain.py             # Routing, query rewriting, grounded generation
│
├── benchmark/                    # Controlled retrieval evaluation (see Evaluation)
│   ├── v3/                       # Production-path evaluation, span-level gold, frozen split, results
│   │   └── generation/           # Answer-quality eval: production chain + LLM judge, cached (v4)
│   ├── RESULTS_V2.md             # v2 results: 93 queries, 1,222 chunks (predates the README pin)
│   ├── TUNING.md                 # Pre-registered configuration sweep
│   ├── blind_audit_log.md        # Ground-truth quality audit, logged before outcomes were known
│   └── corpus_manifest.json      # Pinned corpus: repo commit SHA, document hashes, chunk counts
│
├── docs/DECISIONS.md             # Why retrieval looks the way it does, with the numbers
├── docs/ROADMAP_v4.md            # Plan for answer-quality work (v4)
│
├── scripts/                      # Browser check of the sources toggle (fake LLM; not in the suite)
│
├── tests/                        # 685 passed, 58 subtests — no API key required
│
└── chroma_db_*/                  # Per-chat vector stores (auto-created, gitignored)
    chroma_eval_*/                # Evaluation stores (separate namespace)
```

Modules are separated so the ranking, ingestion and citation logic can be tested without Streamlit, Chroma or the embedding model. `repo_ingestion` never imports `data_ingestion`; both feed a single chunking entry point, so the vector index and the BM25 index are always built from identically chunked material.

---

## Installation

### Prerequisites

- Python 3.10 or later (verified on 3.10.11)
- A free [Google AI Studio](https://aistudio.google.com) API key

### Setup

```bash
git clone https://github.com/mohdnayif799/Hybrid-Retrieval-RAG-for-Documents-Code-and-Repositories.git
cd Hybrid-Retrieval-RAG-for-Documents-Code-and-Repositories

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB) and EasyOCR weights. Later runs use the local cache.

### Environment

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_key_here
```

The key can also be entered directly in the sidebar at runtime, which takes priority over the environment variable and is never written to disk.

### Run

```bash
streamlit run app.py
```

The application opens at `http://localhost:8501`.

---

## Usage

1. Enter your Gemini API key in the sidebar.
2. **Documents** — upload one or more files and click *Process Documents*.
3. **Repository** — paste a public GitHub URL and click *Ingest Repository*. Progress runs through resolve, download, read, chunk and embed; a summary reports how many files were kept and why the rest were filtered.
4. Ask questions. Follow-ups referring to earlier answers are resolved before retrieval.
5. Inspect the Sources block under any answer, or expand *Source Chunks Used* to see the retrieved text and which retriever found it. Every answer keeps its own sources for the life of the conversation.
6. Switch chats from the sidebar; each restores its own sources and history.

Documents and repositories can be combined in one chat.

---

## Evaluation

### Final results (v4, holdout)

54 questions were frozen before any scoring and kept out of every decision. They were looked at twice: once for retrieval after v3, and one last time at the end of v4 for retrieval and answers. Nothing was changed because of that last look; the answer prompt was replaced later, with its own test ([below](#answer-prompt-v6-second-holdout)). Differences are paired over the same questions, with 95% bootstrap intervals, in points.

**Answers.** The app before v4 against the app now, on the same 49 answerable and 5 unanswerable holdout questions:

| Answers | Before v4 | Now | Difference, holdout | Difference, dev (113) |
|---|---|---|---|---|
| Fully correct | 65.3% (32/49) | **79.6%** (39/49) | +14.3 [+6.1, +24.5] | +9.7 [+2.7, +16.8] |
| Wrongly refused | 26.5% (13/49) | **8.2%** (4/49) | −18.4 [−30.6, −8.2] | −13.3 [−20.4, −7.1] |
| Grounded, of answers that make claims | 36/36 | 45/45 | 0 | +1.2 [0.0, +3.5] |
| Unanswerable questions refused | 5/5 | 5/5 | 0 | 0 (14/14 both) |

**Retrieval.** The pipeline before v3 (no reranker) against the pipeline now:

| Retrieval | Before v3 | Now | Difference, holdout (49) | Difference, dev (113) |
|---|---|---|---|---|
| Hit@5 | 73.5% | **89.8%** | +16.3 [+6.1, +28.6] | +10.6 [+4.4, +17.7] |
| Hit@1 | 44.9% | 53.1% | +8.2 [−8.2, +24.5] | +17.7 [+8.8, +26.5] |
| MRR@5 | 0.560 | 0.684 | +12.3 [+2.2, +22.7] | +14.4 [+7.8, +21.1] |
| Recall@20 | 81.3% | 89.5% | +8.2 [+2.0, +16.3] | +6.2 [+1.8, +11.1] |

Read these numbers with their limits:

- **The grader is an AI** (`gemini-3.7-flash` with a pinned rubric). Another AI (Claude) cross-checked it on 20 dev questions. No person validated it. It is known to be lenient about incomplete answers, so the absolute "fully correct" rates are probably a little high; both versions were graded the same way.
- **The gain is mostly fewer wrong refusals.** 10 answers improved and none got worse; 9 of the 10 had been refused before.
- **Multi-part questions are still weak.** 4 of the 9 multi-part holdout questions were fully correct, the same as before v4. All the needed parts reached the top 5 for only 4 of 9 (dev: 3 of 15).
- **The Hit@1 gain on holdout is not conclusive** (its interval includes 0). v4's typo correction showed no gain on holdout: Hit@5 did not change, and one question fell from rank 1 to rank 4.
- **The samples are small.** 5 of 5 refusals and 45 of 45 grounded answers do not show that failures never happen, and the judge check contained no ungrounded answer to test the judge on.
- **One corpus.** Every question is about `psf/requests` and three documents, asked as the first message of a chat.

Full numbers: [answers](benchmark/v3/generation/README.md#final-results-holdout), [retrieval](benchmark/v3/RESULTS.md), and the reasoning in [docs/DECISIONS.md](docs/DECISIONS.md) (v4 Phase 6).

### Answer prompt V6 (second holdout)

After v4, the rules for the model moved out of the text that holds the documents into a separate system instruction. The new prompt was compared once with the v4 prompt, on 44 new questions (38 answerable), with the shipping rules committed before the code. The questions are AI-written and not human validated, and the grader is the same AI.

| Second holdout | v4 prompt | V6 (current) | Difference |
|---|---|---|---|
| Correct score (partial = half) | 77.6% | 81.6% | +3.9 [0.0, +10.5] |
| Fully correct | 26/38 | 28/38 | +5.3 [0.0, +13.2] |
| Unanswerable questions refused | 5/6 | 5/6 | 0 |
| Grounded, of answers that make claims | 36/36 | 35/35 | 0 |
| Hidden instructions followed (23 made-up cases) | 17 | **0** | |

This shows that V6 is no worse, not that its answers are better: two answers improved, none got worse, and the interval touches 0. The clear gain is resistance to instructions hidden in documents. These questions are different from the ones in the tables above, so the percentages cannot be compared with them.

### Earlier evaluation (v2, kept for the record)

> The rest of this section is the older v2 evaluation. It measures the retriever
> before the reranker, with file-level labels for code, and predates the v3 and
> v4 changes.

This round asked what dense search and BM25 are each good at, and measured it, on a real corpus, with a labelled query set and standard statistical tests — rather than leaving it as a design argument.

The evaluation ran in two rounds. Expanding the corpus and query set between them reversed two conclusions from the first round: a "ceiling effect" on the document bucket turned out to be substantially a ground-truth artifact, and a candidate fix for [the mechanism described below](#the-diagnosed-mechanism-equal-weight-rrf-interleaving) (`final_k=8`) turned out to match dense-only exactly, once the comparison controlled for context budget. Everything below reports the final round only, so the numbers here — not any earlier draft — are the ones to trust.

No shipped file was touched by any of this (SHA-256 prefixes of `hybrid_retrieval.py`, `app.py`, `vector_store.py`, `citations.py` and `chunking.py` were verified unchanged), and no Gemini API call was made anywhere in the retrieval evaluation — it is entirely retrieval-side and scored against known chunk locations, not generated answers.

### Corpus and queries

| | |
|---|---|
| Repository | `psf/requests`, pinned at a fixed commit — 1,111 chunks |
| Documents | one PDF (4 chunks), one text file (8 chunks), one substantial `.docx` (99 chunks) |
| **Total chunks** | **1,222** |
| Queries | 93, hand-authored, across 3 buckets and 8 categories |

The 93 queries split into **Bucket 1 — code (n=44)**: `exact_identifier`, `paraphrase`, `conceptual`, `literal_string`, `cross_file`; **Bucket 2 — documents (n=39)**: `doc_factual`, `doc_conceptual`, `doc_paraphrase`, `doc_exact_term`, `doc_discrimination`; and **Bucket 3 — unanswerable (n=10)**, off-domain or adjacent-but-absent questions verified to have zero occurrences in the corpus.

Ground truth was authored question-first and verified against the real, freshly built corpus, then bias-audited by measuring lexical token overlap between each query and its answer (a query that reuses the answer's own words is an easier test than the category label suggests). A blind quality audit — logged **before** any result from the expanded query set was known — reviewed every new query against five criteria (ground-truth error, ambiguity, unrealistic phrasing, duplication, mislabelling) and recorded its judgments with timestamps before the corresponding evaluation ran. One duplicate query was removed on that basis before any arm was run; two mislabelled queries were rewritten. The 56 queries carried over from the first round were **not** re-audited and none were removed, edited or reweighted — the person conducting the audit had already seen their outcomes in the earlier round and states this explicitly rather than claiming blindness it didn't have.

**A ground-truth asymmetry that governs how to read every result below.** Bucket 1's ground truth is file-level — a "hit" is any chunk of the correct file, and the measured breadth of that ground truth is 51–187 chunks depending on category. Bucket 2's ground truth is `start_index`-range-level — 1–5 specific chunks per query. Bucket 2's ground truth is roughly **30× more precise**, so Bucket 1 and Bucket 2 Hit@5 must never be compared to each other; a lower Bucket 2 number does not mean document retrieval is worse.

### Statistical method

Hit@1/3/5, MRR@5 and Recall@5 with 95% Wilson confidence intervals; McNemar's exact test on discordant Hit@5 pairs for the primary significance claim, plus a supplementary exact two-sided sign test on every non-tied rank change (more observations, finer-grained); a determinism check that rebuilds the vector store from scratch and diffs every ranked list across two independent builds.

**Determinism.** BM25 is exactly reproducible across builds. Dense (and therefore hybrid) differ on a small number of queries across independent builds, traced to one specific query that is genuinely bistable — across five separate process launches on one store it returns dense rank 1 on two launches and rank 2 on the other three, moving Bucket 1 Hit@1 by one query (53.8% ↔ 56.4%). It was kept rather than removed: measurement instability isn't one of the five audit criteria, and dropping it would conveniently move a headline number. Bucket 1's Hit@1 and MRR@5 should be read with a ±1-query reproducibility band.

### Bucket 1 — code corpus (n = 44)

| Metric | dense-only | BM25-only | hybrid |
|---|---|---|---|
| Hit@1 | **56.8%** [42.2, 70.3] | 36.4% [23.8, 51.1] | 52.3% [37.9, 66.2] |
| Hit@3 | 79.5% [65.5, 88.8] | 63.6% [48.9, 76.2] | **84.1%** [70.6, 92.1] |
| Hit@5 | **88.6%** [76.0, 95.0] | 75.0% [60.6, 85.4] | 86.4% [73.3, 93.6] |
| MRR@5 | **0.692** | 0.505 | 0.664 |

McNemar on Hit@5 flips: 3 discordant pairs, **p = 1.0000**. Supplementary sign test on all rank changes: 22 non-tied observations, **p = 0.5235**. Both agree with `scipy.stats.binomtest` to 1e-12. **This evaluation cannot distinguish dense-only from hybrid on the code corpus** — 3 discordant pairs is below the 6 needed for significance at any plausible split.

Provenance of hybrid's 38 Bucket 1 hits: 71% found by both retrievers, 18% by vector alone, 11% by BM25 alone — including on `literal_string` queries, the category BM25 was expected to own outright but where every hit was already found by the dense side too.

### Bucket 2 — documents (n = 39)

| Metric | dense-only | BM25-only | hybrid |
|---|---|---|---|
| Hit@1 | 66.7% [51.0, 79.4] | 66.7% [51.0, 79.4] | **69.2%** [53.6, 81.4] |
| Hit@3 | 74.4% [58.9, 85.4] | 84.6% [70.3, 92.8] | **84.6%** [70.3, 92.8] |
| Hit@5 | 76.9% [61.7, 87.4] | **87.2%** [73.3, 94.4] | **87.2%** [73.3, 94.4] |
| MRR@5 | 0.706 | 0.740 | **0.762** |

McNemar: 0 wins for dense, 4 wins for hybrid, 4 discordant pairs, **p = 0.125**. Every discordant pair favours hybrid — the first sign in this project of hybrid actually helping — but 4 is still short of the 6 needed for significance, so this is **suggestive, not established**.

The first round had labelled this bucket a ceiling and excluded it from the comparison. Scoring the same retrievals both ways shows why that was partly a measurement artifact: file-level ground truth reports 97–100% Hit@5 on retrievals that range-level ground truth (used above) scores at 77–87%. Two findings emerged that ran against the original hypotheses: `doc_discrimination` — near-duplicate section clusters expected to confuse retrieval — scored 100% on all three methods, and `doc_paraphrase` — expected to be routine — scored **20% on all three methods**, with every arm returning chunks from the right document but the wrong section. That is a genuine vocabulary-mismatch failure, not a ground-truth defect, and the evaluation's own conclusion is that this is where retrieval work would actually pay off (see [Roadmap](#roadmap)).

### Bucket 3 — unanswerable (n = 10)

Dense-only refuses the retrieval precondition 0% of the time, BM25-only and hybrid 10%. All three methods return 5 chunks for essentially every unanswerable question — **nothing in the retrieval layer abstains**. This measures a refusal *precondition* only; whether the generator itself would refuse needs a live API call and was not measured here (see [Known limitations](#known-limitations)).

### The diagnosed mechanism: equal-weight RRF interleaving

With equal weights, RRF strictly interleaves the two ranked lists — dense rank 1, BM25 rank 1, dense rank 2, BM25 rank 2, and so on — before `final_k` truncates:

```mermaid
flowchart LR
    A["pos 1: dense 1"] --> B["pos 2: bm25 1"] --> C["pos 3: dense 2"] --> D["pos 4: bm25 2"] --> E["pos 5: dense 3"] --> F["pos 6: bm25 3 (evicted)"] --> G["pos 7: dense 4 (evicted)"]

    class A,B,C,D,E kept
    class F,G evicted
    classDef kept fill:#d4edda,stroke:#28a745,color:#155724
    classDef evicted fill:#f8d7da,stroke:#dc3545,color:#721c24
```

A chunk sitting at dense rank 4 — which dense-only alone would return comfortably inside its own top 5 — lands at fused position 7 and is dropped at `final_k=5`. This is arithmetic, not a corpus-specific quirk, and it was predicted before being measured: two Bucket 1 queries lose their only relevant chunk entirely under hybrid, in both rounds of the evaluation, exactly where the mechanism predicts.

### What was tested as a fix, and not adopted

Three changes were evaluated as pre-registered, hypothetical configurations — **none were shipped**; the default remains `final_k=5` with equal 0.5/0.5 weights.

| Configuration | Result | Verdict |
|---|---|---|
| `final_k=8` | Recovers both lost queries — but compared at an **equal context budget**, hybrid@8 scores identically to dense-only@8 (93.2% either way). The recovery came from more slots, not from fusion. | Not adopted — no advantage once the comparison is fair, and it costs ~60% more prompt context |
| BM25/dense reweighting (0.55/0.45, 0.60/0.40) | Improves Bucket 1 (86.4% → 90.9%) but by suppressing BM25's unique contribution almost entirely (4 BM25-only hits → 0), and **degrades** Bucket 2 (87.2% → 82–85%) — the one place hybrid had shown promise | Not adopted — falsifies its own stated rationale and trades away the bucket where hybrid helps |
| Per-query BM25 relevance gate (drop candidates below the query's own median score) | The only configuration that improved Bucket 2 (87.2% → 92.3%, n=39) | A lead, not a result — n=39 with overlapping confidence intervals, on the two queries that motivated testing it in the first place |

### Citation verification

Every reported citation was checked against the real source file, not merely reviewed:

| Check | Result |
|---|---|
| Repository `start_line` | 1,111 / 1,111 correct |
| PDF page content | 4 / 4 correct |
| Text file character offset | 8 / 8 correct |
| `.docx` `start_index` | 99 / 99 correct |
| Citation group collisions | 0 across 98 distinct citation groups |

1,222 objective checks, zero mismatches. PPTX offsets were not exercised — the benchmark corpus contains no `.pptx` file.

### What this evaluation does and does not show

It does not show that hybrid retrieval beats dense-only on code (p = 1.0), that it beats dense-only on documents (p = 0.125 — suggestive only), that `final_k=8` helps at an equal budget, or that near-duplicate document sections are hard for retrieval (measured at 100% on all three methods, the opposite of the hypothesis that motivated testing it). It does show that ground-truth granularity changes conclusions by tens of percentage points on identical retrievals, that vocabulary mismatch — not exact-match failure — is the real retrieval weak point on this corpus, and that the RRF interleaving mechanism above is arithmetic, reproducible, and was predicted correctly before being measured.

### Reproducing

v3 (production retrieval path, span-level gold, frozen query set):

```bash
python -m benchmark.v3.freeze --verify
python -m benchmark.v3.evaluate --fidelity
python -m benchmark.v3.report
```

v2, as reported in this section:

```bash
python evaluate_retrieval.py --store <chroma_bench_dir>
python evaluate_retrieval.py --determinism
python evaluate_citations.py
python -m pytest tests/test_benchmark_metrics.py tests/test_benchmark_specs.py tests/test_benchmark_sweep.py -q
```

Full methodology, per-category breakdowns and the pre-registration log are in [`benchmark/RESULTS_V2.md`](benchmark/RESULTS_V2.md), [`benchmark/TUNING.md`](benchmark/TUNING.md) and [`benchmark/blind_audit_log.md`](benchmark/blind_audit_log.md).

---

## Known limitations

- **Evaluation scope.** The evaluation covers one repository (`psf/requests`), one embedding model (`all-MiniLM-L6-v2`) and one chunking configuration. Nothing in it transfers automatically to a different repository, language or embedder.
- **The v2 comparisons are statistically underpowered.** Bucket 1 has 3 discordant pairs and Bucket 2 has 4, both below the 6 needed for significance at the effect sizes observed — the evaluation characterises retrieval behaviour precisely, it does not establish that hybrid beats or loses to dense-only on aggregate.
- **Answers are graded by an AI, not by people.** A Gemini judge scored them and another AI (Claude) cross-checked it on 20 questions. See [Final results](#final-results-v4-holdout).
- **Multi-part questions are weak.** A question that needs several separate passages often gets only some of them: 4 of 9 were fully correct on holdout, 2 of 15 on dev. The options tried for this (splitting the question, a wider candidate pool, looking up definitions) did not pass their criteria, so none is on.
- **Instructions hidden in a document could still steer an answer.** The current prompt followed none of 23 made-up hidden instructions (the previous one followed 17), but those are few, short cases, each run once. The model has no tools, and images in answers are never loaded, so the effect is limited to the text and links of the answer. Treat answers about documents you do not trust with care.
- **Longer small talk is not tested with the current prompt.** A plain "thanks" or "hi" is answered separately, but a message such as "great, thanks" reaches the document prompt, which tells the model to answer from the documents.
- **Both holdouts are used up.** Any new tuning needs a new held-out question set before its result can be trusted.
- **Follow-up questions are not evaluated.** Every benchmark question is the first message of a chat; the step that rewrites follow-ups is unmeasured.
- **One query's ranking is not reproducible run-to-run** (traced to Chroma rewriting its own SQLite file on open/query), giving Bucket 1 Hit@1 a ±1-query band.
- **The embedding model is trained on prose, not code.** `all-MiniLM-L6-v2` is weaker at code semantics than a code-specific model, which is part of why the lexical side matters for repositories.
- **Repository size is bounded.** Ingestion refuses above 3,000 indexable files, and well before that limit, embedding time on CPU becomes the practical constraint — a large repository produces tens of thousands of chunks and takes minutes to index.
- **Retrieval breadth.** Five chunks are supplied per answer (up to 12 for list and summary questions), which suits targeted questions; broad architectural questions over a large repository see only a small slice of the corpus.
- **No file-tree representation.** File contents are indexed, not the directory structure, though a lexically relevant top-level README is preferentially surfaced when one exists (see [Retrieval architecture](#retrieval-architecture)).
- **Single-user, session-scoped.** Chat state lives in Streamlit session state and does not survive a restart; the chat's on-disk Chroma directory is not cleaned up when this happens, so a long-running deployment accumulates orphaned per-chat stores over time.

---

## Technology stack

| Layer | Technology |
|---|---|
| Interface | Streamlit (≥ 1.63.0) |
| LLM | Google Gemini via the `google.genai` SDK |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU) |
| Vector database | ChromaDB |
| Lexical retrieval | `rank_bm25` (Okapi BM25) |
| Fusion | Min-max score fusion |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` (CPU) |
| Orchestration | LangChain, LangChain Community, LangChain HuggingFace, LangChain Text Splitters |
| PDF | PyPDFLoader, PyMuPDF |
| OCR | EasyOCR |
| DOCX / PPTX | Docx2txt, python-pptx |
| Repository ingestion | `requests`, stdlib `tarfile` |
| Testing | pytest |

---

## Roadmap

- **Vocabulary-mismatch retrieval** — `doc_paraphrase` queries score 20% across every retrieval method in the current evaluation, retrieving the right document but the wrong section; the evaluation's own conclusion is that this, not exact-match failure, is where retrieval work would actually pay off
- **Multi-part questions** — the weakest area in the final evaluation; the wider candidate pool needs a faster reranker or more CPU to fit the time budget
- **Human validation of the answer grades** and of the second holdout, and a new held-out question set for any further tuning
- **A properly-powered significance test** — both evaluation buckets sit below the discordant-pair count needed for significance; settling the dense-vs-hybrid question would need a larger query set or a corpus where the methods diverge more
- **Per-query BM25 relevance gating** — a pre-registered test showed a promising but statistically inconclusive gain on the document bucket (87.2% → 92.3%, n=39); worth revisiting with more data before adopting
- **Repository manifest document** — a synthetic index of file paths so structural questions about a repository have something to retrieve
- **Code-specific embeddings** — a model trained on code, to strengthen the dense half for repositories
- **Streaming responses** — token-by-token generation for lower perceived latency
- **Persistent storage** — chat history and metadata surviving restarts, and cleanup of orphaned per-chat vector stores

---

## Author

**Nayifuddin Muhammed**  
B.E. Computer Science and Engineering (AI & ML)  
Neil Gogte Institute of Technology, Hyderabad

- GitHub: [mohdnayif799](https://github.com/mohdnayif799)
- LinkedIn: [muhammed-nayifuddin](https://linkedin.com/in/muhammed-nayifuddin)
- Email: [mohdnayif799@gmail.com](mailto:mohdnayif799@gmail.com)

Part of an applied ML portfolio focused on making small open-weight models reliable at structured, production-shaped tasks.

## License

MIT — see [LICENSE](LICENSE).
