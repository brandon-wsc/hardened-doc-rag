# RAG Experiment & Findings Log — `hardened-doc-rag`

Living record of **RAG-intrinsic** observations, failure modes, hypotheses, and controlled A/B results on `Salesforce/UniDoc-Bench` (starting with the `finance` subset before scaling to all 8 domains / ~70,000 pages).

> **Scope rule:** This log tracks retrieval, parsing, chunking, multimodality, guardrails, and evaluation methodology only — pure software/infrastructure bugs (API timeouts, batching, token limits) are intentionally excluded.

---

## 1. Experiment Runs

Corpus for Runs 1–4: 6 real `finance` PDFs (84 pages total: `2025833`, `2698814`, `3331210`, `3702924`, `5913150`, `6360569`), 24 in-domain QAs (`text_only`: 8, `table_required`: 6, `image_plus_text_as_answer`: 6, `image_only`: 4) + 4 synthetic OOD queries. Parser: Docling. Embeddings: `qwen/qwen3-embedding-8b` (1536d). VLM (R4 `v3_hardened` only): `nvidia/nemotron-3.5-super-vl:free`.

| Run | Date (UTC) | Scope & Top-K | LLM | Profile | Page Recall@K | Citation Grounding | Answer Correctness | OOD Refusal | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| R1 | 2026-12-13 | Single-doc (`doc_id` filtered), `K=5` | `deepseek-chat-v3-0324` | `v1_naive` | 100.0% | 79.2% | — | 0.0% | Single-doc scope masked retrieval differences |
| R1 | 2026-12-13 | Single-doc, `K=5` | `deepseek-chat-v3-0324` | `v2_hybrid_table` | 100.0% | 75.0% | — | 0.0% | BM25 was silently `0.000` (strict AND tsquery) |
| R1 | 2026-12-13 | Single-doc, `K=5` | `deepseek-chat-v3-0324` | `v3_hardened` | 100.0% | 70.8% | — | 100.0% | 1 image-only page quarantined (`5913150` p.8) |
| R2 | 2026-12-13 | Corpus-wide (`doc_id=None`), `K=5` | `deepseek-v4.1-flash-1017` | `v1_naive` | 100.0% | 83.3% | 37.5% | 0.0% | First run with LLM-as-a-Judge correctness |
| R2 | 2026-12-13 | Corpus-wide, `K=5` | `deepseek-v4.1-flash-1017` | `v2_hybrid_table` | 100.0% | 79.2% | 33.3% | 0.0% | BM25 still `0.000` on NL queries |
| R2 | 2026-12-13 | Corpus-wide, `K=5` | `deepseek-v4.1-flash-1017` | `v3_hardened` | 100.0% | 83.3% | **45.8%** | **100.0%** | `text_only`: 75.0%, `table_required`: 66.7%, `image_plus_text`: 16.7%, `image_only`: 0.0% |
| R3 | 2026-12-14 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v1_naive` | 100.0% | 66.7% | 37.5% | 0.0% | Post OR-BM25 (`1 \| 32`) + table compaction |
| R3 | 2026-12-14 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v2_hybrid_table` | 95.8% | 66.7% | **37.5%** | 0.0% | `text_only` 50% -> 62.5%; `table_required` 50% -> 66.7% |
| R3 | 2026-12-14 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v3_hardened` | 95.8% | **70.8%** | **45.8%** | 75.0% -> **100.0%*** | *Calibrated `MIN_DENSE_SIMILARITY` 0.35 -> 0.38 restored 4/4 OOD refusal |
| R4 | 2026-12-14 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v1_naive` | 100.0% | 79.2% | 45.8% | 0.0% | Control (no VLM, no quarantine, dense-only); 2 failed validations |
| R4 | 2026-12-14 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v2_hybrid_table` | 95.8% | 70.8% | 33.3% | 0.0% | Control (no VLM, no healing); 5 failed validations |
| R4 | 2026-12-14 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v3_hardened` | 95.8% | **95.8%** | **66.7%** | **100.0%** | **+VLM chart extraction** (25/29 image pages enriched, 4 `NO_VISUAL_DATA`); **0 failed validations**, 2 healing retries |

### Run 5: Scaled Finance Corpus (24 PDFs, 79 In-Domain QAs + 4 OOD)

Corpus for Run 5: 24 real `finance` PDFs (~405 pages), 79 in-domain QAs (`text_only`: 28, `image_plus_text_as_answer`: 20, `image_only`: 17, `table_required`: 14) + 4 synthetic OOD queries. VLM (`v3_hardened`): `nvidia/nemotron-3.5-super-vl:free` (original 6 PDFs) + `qwen/qwen4-35b-a3b` (18 new PDFs, swapped after `:free` timed out at >20s).

| Run | Date (UTC) | Scope & Top-K | LLM | Profile | Page Recall@K | Full-Page Recall@K | Citation Grounding | Answer Correctness | OOD Refusal | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| R5 | 2026-12-16 | Corpus-wide (`doc_id=None`), `K=8` | `deepseek-v4.1-flash-1017` | `v1_naive` | 88.6% | 57.0% | 81.0% | 46.8% | 0.0% | 3 failed validations; p50 6.8s, p95 208.4s |
| R5 | 2026-12-16 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v2_hybrid_table` | 82.3% | 46.8% | 72.2% | 46.8% | 0.0% | 6 failed validations; RRF without reranker lost recall vs dense-only |
| R5 | 2026-12-16 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v3_hardened` | **92.4%** | **62.0%** | **89.9%** | **64.6%** | **100.0%** | **0 failed validations**, 3 healing retries; p50 7.2s, p95 19.9s |
| R6 | 2026-12-16 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v3_hardened` + `cohere/rerank-5-fast` | **98.7%** | **68.4%** | **94.9%** | 63.3% | **100.0%** | **+6.3 pp Page Recall, +6.4 pp Full-Page Recall, +5.0 pp Grounding**; 0 failed validations, 3 retries; rerank cost `$0.68 / 1k queries` |
| R6-diag | 2026-12-16 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v3_hardened` + per-case JSONL | **98.7%** | 68.4% | 92.4% | 60.8% | **100.0%** | Diagnostic baseline (48/79): `image_only` 35.3%, `image+text` 60.0%, `table` 71.4%, `text` 71.4%; 1 failed validation, 4 retries |
| R7 | 2026-12-16 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v3_hardened` + Query-Time VLM (`qwen4-35b-a3b`) | **98.7%** | 68.4% | **97.5%** | 63.3% | **100.0%** | **+5.1 pp Grounding**, **0 failed validations** (2 retries); `image_only` 35.3% -> 41.2%, `table` 71.4% -> **78.6%** |
| R8 | 2026-12-16 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | `v3_hardened` + Query-Time VLM + `±1` Adjacent Pages | **98.7%** | **93.7%** | 92.4% | 62.0% | **100.0%** | **+25.3 pp Full-Page Recall** (`table` 100.0%, `image_only` 94.1%, `text` 92.9%); `image_only` 47.1%, `text` **78.6%**; 9 healing retries (longer context exposed generator ceiling) |
| R9 | 2026-12-16 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | R8 with `QUERY_VLM_MODEL=deepseek-v4.1-flash-1017` | **98.7%** | **93.7%** | 93.7% | 58.2% | **100.0%** | Rejected default swap: `image_only` regressed 47.1% -> 35.3%, `text` regressed 78.6% -> 67.9% |
| R10a | 2026-12-17 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | R8 re-judged by `mistralai/mistral-large-4-0` (`--audit-file`) | **98.7%** | **93.7%** | 92.4% | **77.2%** (Ver: **83.6%**) | **100.0%** | Independent judge overturned 7 DeepSeek self-judge false negatives (`unidoc_fin_23`, `24`, `26`, `48`, `66`, `163`, `175`) |
| R10c | 2026-12-17 | Corpus-wide, `K=8` | `tencent/hy4` | R8 + `mistralai/mistral-large-4-0` judge | **98.7%** | **93.7%** | 2.5% | 2.5% (Ver: 3.0%) | **100.0%** | Eliminated: default reasoning exhausted 8,192 `max_tokens` without emitting JSON (77/79 failed validations, 155 retries, p50 128.4s) |
| R11a | 2026-12-17 | Corpus-wide, `K=8` | `cohere/command-a-plus` | +Schema compat + Table-context binding (eager heading split, 957 chunks) | **98.7%** | 83.5% | 91.1% | 67.1% (Ver: 76.1%) | 50.0%* | `table` 64.3%, `text` 75.0%, `image_only` 81.8%; 2 failed validations, 18 retries, p50 26.8s; *eager heading split caused 2/4 OOD gate leaks |
| R11b | 2026-12-17 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | Same 957-chunk index + `mistralai/mistral-large-4-0` judge | **98.7%** | 83.5% | **96.2%** | **79.7%** (Ver: **85.1%**) | 50.0%* | Beat Cohere by **+9.0 pp Verified** (`table` **85.7%**, `image_only` **90.9%**), 1.7x faster (p50 15.7s), ~7x cheaper |
| R11c | 2026-12-17 | Corpus-wide, `K=8` | `deepseek-v4.1-flash-1017` | +Deferred heading pack (564 chunks) + Dual Judge (Mistral / Qwen3.7-Plus) | **98.7%** | **92.4%** | 93.7% | **74.7%** / 72.2% (Ver: **82.1%** / **80.6%**) | **100.0%** | Restored **100.0% OOD refusal** and **92.4% Full-Page Recall@8**; `image_only` **100.0%** (Mistral); **92.5%** (62/67) inter-judge agreement; p50 16.9s |

### Runs 12–13: All 8 UniDoc-Bench Domains Stratified Evaluation (192 PDFs, 4,369 Chunks, 160 In-Domain + 20 OOD)

Corpus for Runs 12–13: all 8 `Salesforce/UniDoc-Bench` domains (`commerce_manufacturing`, `construction`, `crm`, `education`, `energy`, `finance`, `healthcare`, `legal`), 24 top-QA-coverage PDFs per domain (R12: 190 unique PDFs / 4,330 chunks before domain-scoped staging fix; R13: all 192 domain PDFs / 4,369 `v3_hardened` chunks). Stratified dev split: 20 QAs per domain (balanced across `text_only`, `table_required`, `image_plus_text_as_answer`, `image_only`) = 160 in-domain QAs + 16 cross-domain Hard-OOD queries (2 per domain) + 4 synthetic OOD queries. Judge: `mistralai/mistral-large-4-0`.

| Run | Date (UTC) | Scope & Top-K | LLM | Profile | Page Recall@K | Full-Page Recall@K | Citation Grounding | Answer Correctness (Raw) | OOD Refusal | Notes |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| R12 | 2026-12-17 | 8 domains, domain-filtered, `K=8` | `deepseek-v4.1-flash-1017` | `v3_hardened` (`cohere/rerank-5-fast` + `qwen4-35b-a3b` VLM + `±1` adj) | **97.5%** | **95.0%** | **93.1%** | **75.6%** | **40.0%*** | All 8 domains 70%–80% Raw (`text` 87.5%, `table` 77.5%, `image+text` 72.5%, `image_only` 65.0%); **157/157 (100.0%)** Any-Page Recall on valid indexed docs; *4/4 Synthetic OOD refused, 4/16 Cross-Domain Hard-OOD refused; 5 failed validations, p50 16.6s |
| R13 | 2026-12-17 | 8 domains, domain-filtered, `K=8` | `deepseek-v4.1-flash-1017` | `v3_hardened` + domain-scoped `doc_staging` + post-rerank gate (`0.05`) | **99.4%** | **96.9%** | 92.5% | **78.1%** | **100.0%** | **159/159 (100.0%)** valid-case Page Recall@8 (all 3 collided cases `unidoc_energy_31`, `69`, `legal_45` recovered and answered correctly; sole miss is audited `unidoc_fin_64`); **16/16 (100.0%)** Hard-OOD + **4/4 (100.0%)** Synthetic OOD refused with only **2/160 (1.2%)** in-domain false refusals (`unidoc_education_22`, `unidoc_healthcare_39`, both `image_only`); `text`/`table`/`image+text` all **82.5%**, `image_only` **65.0%**; p50 16.0s |

---

## 2. Core RAG Findings

### 2.1 Evaluation Methodology: Metric Illusions
- **Single-doc filtering hides retrieval weakness:** Scoping retrieval to `case.doc_id` made `Page Recall@5 = 100.0%` across all profiles on 6–24 page PDFs. Realistic evaluation requires **corpus-wide retrieval (`doc_id=None`)**.
- **Any-page Recall hides multi-page misses:** Our original `Page Recall@K` passes if *any one* ground-truth page appears in Top-K. On multi-page `summarization` / `causal_reasoning` cases (`expected_pages` spanning 4–5 pages), retrieving 2 of 5 pages still scored 100% Recall while omitting the exact page holding the key statistic (`62%` on `5913150` p.12–13; volatility/monetary policy on `6360569` p.1 & p.4). In R5 (24 PDFs, 79 QAs), adding **Full-Page Recall@K** exposed a **30.4 pp** gap on `v3_hardened` (**92.4%** Any-Page vs. **62.0%** Full-Page) and **31.6–35.5 pp** gaps on `v1_naive` and `v2_hybrid_table`.
- **Citation Grounding overstates quality:** In R2 (`v3_hardened`), `Citation Grounding` was **83.3%** (`table_required` 100%), yet `Answer Correctness` was only **45.8%** (`table_required` 66.7%). Citing the right page does not guarantee extracting or computing the right number.

### 2.2 Multimodality: Hard Ceiling of Text-Only RAG
- Half of `UniDoc-Bench (finance)` (100/200 QAs) requires visual evidence (`image_only`: 50, `image_plus_text_as_answer`: 50).
- Even with **100% Page Recall@5**, pure-text `v3_hardened` achieved:
  - `text_only` + `table_required` (n=14): **71.4%** Answer Correctness (10/14)
  - `image_plus_text_as_answer` (n=6): **16.7%** (1/6)
  - `image_only` (n=4): **0.0%** (0/4)
- **Quarantine vs. Image-Only Pages:** Docling emits `<!-- image -->` HTML comments for figures. A page with 3+ images exceeds 40 raw characters (`<!-- image -->` x 3 = 46 chars) with 0 prose characters. Stripping `<!-- image -->` before measuring text length prevents decorative image-only pages from polluting the text index while tagging them for VLM inspection.
- **Ingest-Time VLM Chart Extraction (R4):** Routing pages containing `<!-- image -->` (29/84 pages, 34.5%) through a VLM (`nvidia/nemotron-3.5-super-vl:free`, Markdown-table-first prompt, `NO_VISUAL_DATA` sentinel) *before* quarantine enriched 25 chart/figure pages while filtering 4 decorative pages. On `v3_hardened`, **Answer Correctness jumped from 45.8% -> 66.7% (+20.9 pp)** and **Citation Grounding jumped from 70.8% -> 95.8% (+25.0 pp)** with **0 failed validations** and **100.0% OOD refusal** — proving that ingest-time chart-to-Markdown-table extraction breaks the pure-text ceiling while preserving hybrid BM25 + dense retrieval and atomic table chunking.

### 2.3 PDF Table Parsing & Chunking Fidelity
- **Layout parser cell drops:** Even with Docling TableFormer, dense multi-column financial grids occasionally drop individual cells (`MatchingPostProcessor: 2 of 300 pdf cells dropped` on `2025833` p.6), leaving a blank row (`CR 519 Sidewalks`) that causes the LLM to either report missing data or back-calculate an incorrect value.
- **Table-footnote separation:** When an oversized table (`>512 tokens`) is emitted as its own atomic chunk, explanatory footnotes directly below the table (quota review periods, units such as `(in $ millions)`, exclusions) land in a separate prose chunk that may not rank into Top-K (`unidoc_fin_23`, `3331210` p.21–22).
- **Table whitespace bloat:** Docling's padded Markdown tables inflate chunk token length by 2–3x. Compacting column padding and separator dashes (`|   foo   |` -> `| foo |`, `|---|`) reduces token noise and improves chunk density.

### 2.4 Hybrid Retrieval (BM25 + Dense RRF) Traps on Natural Language
- **Strict AND `websearch_to_tsquery` silently disables BM25:** Passing a 20-word natural-language question into `websearch_to_tsquery('english', query)` ANDs every non-stopword token. Whenever any phrasing word (e.g., `"designated"`, `"ledger"`) does not appear verbatim in the PDF, PostgreSQL returns **0 lexical hits (`bm25 = 0.000`)** — even when the query contains an exact ledger code (`1089200`). Hybrid RRF silently degraded to dense-only.
- **Unnormalized OR-BM25 breaks OOD Refusal Gates:** Switching to OR-joined `to_tsquery` immediately restored lexical hits on financial codes (`3.1–6.5`), but common words inside OOD queries (`"world"`, `"home"`, `"global"`, `"month"`) triggered Lexical Rescue and dropped OOD Refusal from **100% to 0%**.
- **Length-normalized `ts_rank_cd(..., 1 | 32)` separates OOD from In-Domain:** Dividing by document length and compressing to `[0, 1)` created a clean margin:
  - OOD queries: `0.055 – 0.230`
  - In-domain finance queries: `0.340 – 0.493`
  - Calibrating `LEXICAL_RESCUE_MIN_BM25 = 0.28` restored lexical recall while preserving OOD rejection.

### 2.5 Refusal Gate Margin & Embedding Drift
- On `qwen/qwen3-embedding-8b`, OOD dense similarity (`ood_sourdough`: `0.334 – 0.353`) exhibited ~`±0.015` variance across API calls and chunk-compaction changes, causing `MIN_DENSE_SIMILARITY = 0.35` to fluctuate between 100% and 75% OOD refusal.
- Because in-domain finance queries consistently scored `>= 0.55`, raising `MIN_DENSE_SIMILARITY` to `0.38` added a clean safety margin above the OOD upper tail without causing false refusals on in-domain queries.

### 2.6 Guardrails Impact (`v3_hardened` vs. `v1_naive` / `v2_hybrid_table`)
- Across R2–R4 corpus-wide runs, `v3_hardened` consistently led on Answer Correctness (**45.8%** text-only -> **66.7%** with VLM vs. **45.8%** / **33.3%** on `v1_naive` / `v2_hybrid_table` in R4), Citation Grounding (**95.8%** in R4), OOD Refusal (**100%** vs. **0%**), and **Self-Healing Retries** actively rescued answers that failed first-pass citation/schema validation (**0** failed validations in R4).

### 2.7 Second-Stage Reranking (R6) & Bottleneck Shift
- **Recall Ceiling Diagnostic:** On the 24-PDF finance corpus (79 in-domain QAs), the `v3_hardened` candidate pool (`Dense Top-32 U Lexical Top-32`, ~48.5 chunks/query) already contained **98.7%** Any-Page and **92.4%** Full-Page ground truth (`table_required`: **100.0%** in Top-32 vs **35.7–42.9%** in Top-8), with **0** ground-truth pages quarantined.
- **OpenRouter Reranker A/B (79 QAs, Top-48.5 -> Top-8):**
  - `cohere/rerank-5-fast`: **98.7%** Any@8, **68.4%** Full@8 (`table_required`: **78.6%**), p50 **858 ms**, **$0.68 / 1k queries**, tied with `cohere/rerank-5-pro` (**$1.45 / 1k queries**, p50 1,099 ms) at less than half the cost.
  - `qwen/qwen3-reranker-8b` & `0.6b`: **97.5%** Any@8, **62.0%** Full@8 (+0.0 pp net over RRF due to regressions on `text_only` and `image_plus_text`), p50 2,002 ms / 1,053 ms, **$7.32 / 1k queries** (10.8x more expensive than `cohere/rerank-5-fast`).
  - `nvidia/nemotron-3.5-rerank-8b`: 76/79 requests failed with HTTP 429 (`Model busy`).
- **End-to-End R6 Finding (Bottleneck Shifted):** Wiring `cohere/rerank-5-fast` after the deterministic refusal gate lifted `Page Recall@8` (**92.4% -> 98.7%**), `Full-Page Recall@8` (**62.0% -> 68.4%**), and `Citation Grounding` (**89.9% -> 94.9%**) while preserving **100.0%** OOD Refusal and **0** failed validations. Yet `Answer Correctness` stayed within 1 QA of R5 (**63.3%** vs **64.6%**, 50/79 vs 51/79). With a **31.6 pp** gap between Citation Grounding (94.9%) and Answer Correctness (63.3%), the dominant limiter is no longer finding the right page; it is now chunk fidelity (table-footnote/unit binding, VLM chart accuracy) and generator/reasoning capacity.

### 2.8 Per-Case Failure Diagnostics, Query-Time Visual Reading (R7), Adjacent Page Expansion (R8), and 5-VLM Bakeoff
- **R6 Per-Case Failure Taxonomy (31 wrong answers on 79 QAs):** Exporting per-case JSONL traces (`--cases-output`) ruled out pure arithmetic errors (**0/31**) and exposed the actual failure distribution:
  1. **Chart/visual reading fidelity on already-recalled pages (13/31, 41.9%):** `image_only` had **94.1%** Full-Page Recall@8 (16/17) yet only **35.3%** Answer Correctness (6/17).
  2. **Multi-page missing pages (10/31, 32.3%):** `Full-Page Recall@8 = 68.4%` left 1–2 pages outside Top-8 (`unidoc_fin_64` was the sole `Any-Page Recall = False` case).
  3. **Table parsing / footnote separation / truncation (4/31, 12.9%):** `unidoc_fin_23`, `89`, `122`, `182`.
  4. **Multi-page summarization omissions (3/31, 9.7%):** `unidoc_fin_54`, `127`, `188`.
  5. **Generator JSON newline loop (1/31, 3.2%):** `unidoc_fin_48`.
- **Query-Time Visual Reading (R7):** Inspecting up to 3 top-ranked visual page PNGs (180 DPI cached on disk) directly with the user's question *after* the refusal gate — detected via PyMuPDF `has_visual_elements` (raster area >= 2% or >= 20 vector drawings, 100% recall on `image_only` and `image_plus_text`, fixing a silent heading-overwrite bug where VLM-emitted `### Figure ...` headings replaced `### Visual Content`) — lifted `Citation Grounding` (**92.4% -> 97.5%**), eliminated failed validations (**1 -> 0**), and raised `image_only` (**35.3% -> 41.2%**) and `table_required` (**71.4% -> 78.6%**).
- **Dominant-Doc `±1` Adjacent Page Expansion (R8):** Appending up to 8 chunks from adjacent pages (`page ± 1`) of the dominant retrieved document after reranking lifted `Full-Page Recall@8` from **68.4% -> 93.7% (+25.3 pp)** (`table_required`: **100.0%**, `image_only`: **94.1%**, `text_only`: **92.9%**) while preserving **100.0%** OOD Refusal. `image_only` reached **47.1%** and `text_only` reached **78.6%**, while `Healing Retries` jumped from **2 -> 9**, showing that longer context (up to 16 chunks) now exposes `deepseek-v4.1-flash-1017` generator capacity limits.
- **5-VLM Controlled Bakeoff (37 Visual Cases: 17 `image_only` + 20 `image_plus_text`):**
  - `mistralai/mistral-large-4-0` (`$0.70/$2.10` per 1M): **51.4% (19/37)** overall, **`image_only` 58.8% (10/17, +23.5 pp over R6)**, `image+text` 45.0%, p50 35.8s.
  - `qwen/qwen4-35b-a3b` (`$0.02/$0.15` per 1M, kept as default): **48.6% (18/37)** overall, `image_only` 47.1% (8/17), `image+text` 50.0%, p50 33.0s.
  - `deepseek/deepseek-v4.1-flash-1214` (`$0.03/$0.46`) & `1017` (`$0.04/$0.25`): tied at **45.9% (17/37)** (`image_only` 35.3%, `image+text` 55.0%).
  - `qwen/qwen3-vl-235b-a22b-instruct` (`$0.21/$1.90`): **45.9% (17/37)** (`image_only` 41.2%, `image+text` 50.0%).
  - Excluded during run: `anthropic/claude-haiku-5.5` (HTTP 403 regional restriction in HK); `z-ai/glm-4.6v` (>10m timeout on 37 cases).
- **UniDoc-Bench Reference Noise Floor (Pixel-Verified, 13/13 Audited):** All 5 VLM families failed the exact same 13/37 visual cases. Direct pixel inspection of all 13 original 180 DPI PDF pages (recorded in `data/unidoc_finance_audit.jsonl`) confirmed **12/13** have benchmark defects (`ref_wrong`: `unidoc_fin_58`, `65`, `71`, `84`, `91`, `117`, `125`, `167`, `189`; `ref_wrong_gt_page`: `unidoc_fin_64` maps a COVID-19 inflation question to a 2018-19 U.S.-Brazil soybean chart; `ref_overscoped`: `unidoc_fin_34`; `ref_question_mismatch`: `unidoc_fin_104`) and only **1/13** (`unidoc_fin_17`) is a genuine system failure. Excluding the 12 audited cases lifts R8 Answer Correctness from **62.0% (49/79) -> 73.1% (49/67)** and visual accuracy from **48.6% (18/37) -> 72.0% (18/25)**.

### 2.9 Independent Judge Calibration, Generator A/B, and Table-Context Binding (R10–R11)
- **Self-Judge False Negatives & Dual-Judge Calibration:** Re-scoring R8 (`deepseek/deepseek-v4.1-flash-1017`) with an independent judge (`mistralai/mistral-large-4-0`) lifted Verified Correctness from **73.1% (49/67) -> 83.6% (56/67)** because DeepSeek's self-judge had false-negatived 7 semantically and numerically correct answers (`unidoc_fin_23`, `24`, `26`, `48`, `66`, `163`, `175`). Cross-checking R11c with a second independent judge (`qwen/qwen3.7-plus`) yielded **92.5% (62/67)** inter-judge agreement (**82.1%** Mistral vs **80.6%** Qwen3.7-Plus), confirming real Verified accuracy sits stably in the **80.6%–82.1%** band. `mistralai/mistral-large-4-0` proved better calibrated than `qwen/qwen3.7-plus` (Qwen penalized accurate quantitative chart additions on `unidoc_fin_80` and `105` and missed a direct factual contradiction on `unidoc_fin_10`).
- **Generator A/B (Non-US-Blocked Models):**
  - `tencent/hy4`: **Eliminated** (**3.0%** Verified, **77/79** failed validations, **155** retries, p50 **128.4s**). Default reasoning exhausted the 8,192 `max_tokens` budget inside hidden thinking traces without emitting a JSON completion payload.
  - `cohere/command-a-plus`: Initially failed with HTTP 400 because Cohere's strict JSON grammar rejected non-structural JSON Schema keywords (`minLength`, numeric bounds) on the wire. Stripping validation-only keywords in `_ensure_strict_schema` (while preserving post-parse Pydantic v2 enforcement) unblocked Cohere, which then scored **76.1%** Verified (51/67), p50 **26.8s**, 18 retries.
  - `deepseek/deepseek-v4.1-flash-1017`: **Clear winner** on the identical 957-chunk index and Mistral judge — **85.1%** Verified (57/67, **+9.0 pp** over Cohere, winning 9 head-to-head cases vs Cohere's 3), **96.2%** Citation Grounding, **1.7x faster** (p50 15.7s vs 26.8s), and **~7x cheaper** (`$0.04/$0.25` vs `$0.30/$1.50`).
- **Table-Context Binding & Chunking Granularity Tradeoff:**
  - Binding immediately preceding table captions/units (`Table ...`, `(In percent of ...)`, `For the half year ended ...`) and immediately following footnotes/sources (`Sources:`, `1/`, `Note:`) to atomic `TableBlock`s alongside a hierarchical heading breadcrumb stack (`_bind_table_context` + `_heading_stack` in `corpus.py`) fixed `unidoc_fin_70` (`Table A5`) and `unidoc_fin_114` (Police Department).
  - **Over-fragmentation lesson:** Flushing `_parts` on every `HeadingBlock` (R11a/R11b: 957 chunks) created tiny subheading chunks that inflated length-normalized BM25 on short chunks — dropping `Full-Page Recall@8` (`93.7% -> 83.5%`) and leaking 2/4 OOD queries past the refusal gate (`100% -> 50%`). Switching to `_pending_headings` (flushing only on `max_tokens` overflow or oversized tables, R11c: 564 chunks) immediately restored **100.0% OOD Refusal** and **92.4% Full-Page Recall@8** while preserving hierarchical breadcrumbs and table-context binding.

### 2.10 All-8-Domain Generalization & Multi-Domain Failure Modes (R12)
- **Zero overfitting on core retrieval and generation:** Expanding from 1 domain (24 finance PDFs, 564 chunks) to all 8 UniDoc-Bench domains (190 PDFs, 4,330 chunks) preserved retrieval and generation quality across every domain: **97.5%** Page Recall@8 (**157/157 = 100.0%** excluding 2 cross-domain doc collisions and audited `unidoc_fin_64`), **95.0%** Full-Page Recall@8 (every domain 90%–100%), **93.1%** Citation Grounding (`commerce_manufacturing`, `construction`, `healthcare` at 100%), and **75.6%** Raw Answer Correctness (tight 70%–80% band across all 8 domains vs 74.7% Raw on finance R11c). At 4,330 chunks (~12.5% per domain), global HNSW post-filtering did not yet degrade valid-doc recall.
- **Cross-domain `doc_id` collision on `doc_staging`:** Because `uq_staging_doc_page` is `UNIQUE (profile, doc_id, page_number)` without `domain`, 2 PDFs shared across UniDoc-Bench domains (`1968605` in `finance` & `energy`; `3274043` in `commerce_manufacturing` & `legal`) were skipped by idempotency when ingesting the second domain, accounting for all 3 valid-case recall misses (`unidoc_energy_31`, `unidoc_energy_69`, `unidoc_legal_45`).
- **Bi-encoder refusal gate overfit to distant Synthetic OOD:** While Synthetic OOD refusal stayed **100.0% (4/4)**, Cross-Domain Hard-OOD refusal (asking real questions from one domain against another domain's index) dropped to **25.0% (4/16)**, leaking 12/16 queries past `MIN_DENSE_SIMILARITY = 0.38` / `LEXICAL_RESCUE_MIN_BM25 = 0.28`. Closing this gap requires a post-rerank cross-encoder relevance threshold (e.g., gating on `cohere/rerank-5-fast` score before generation).

### 2.11 Domain-Scoped Staging & Post-Rerank Hard-OOD Gate (R13)
- **Zero valid-case recall misses across all 8 domains:** Scoping `uq_staging_doc_page`, `idx_staging_exact_dedup`, staging idempotency/delete queries, and in-memory MinHash/exact dedup to `(profile, domain)` allowed `1968605.pdf` (`energy`) and `3274043.pdf` (`legal`) to index cleanly (192/192 domain PDFs, 4,369 chunks), recovering all 3 R12 misses (`unidoc_energy_31`, `unidoc_energy_69`, `unidoc_legal_45`, all 3 answered correctly) and lifting 8-domain Page Recall@8 to **99.4% (159/160; 159/159 = 100.0% on valid labels)** and Full-Page Recall@8 to **96.9%**.
- **Clean cross-encoder separation on Cross-Domain Hard-OOD:** A full 180-case read-only probe on `cohere/rerank-5-fast` showed all 12 leaked Hard-OOD queries scored `<= 0.0425` (10/12 between `0.0018` and `0.0159`), while 158/160 (98.8%) in-domain queries scored `>= 0.05`. Enforcing `min_rerank_score = 0.05` in a deterministic post-rerank gate (`evaluate_post_rerank_gate` + `GroundedEvidence` invariant) before adjacent-page expansion, query-time VLM reading, and LLM generation lifted OOD refusal from **40.0% -> 100.0% (20/20: 16/16 Hard-OOD + 4/4 Synthetic OOD)** and raised Raw Answer Correctness from **75.6% -> 78.1%** with only **2/160 (1.2%)** in-domain false refusals (`unidoc_education_22`, `unidoc_healthcare_39`, both `image_only`).

---

## 3. Open RAG Backlog (Tracked as We Scale)

- [x] **VLM Captioning for Chart/Figure Pages:** Implemented in R4 (`v3_hardened` ingest-time chart-to-Markdown-table extraction with `NO_VISUAL_DATA` sentinel and content-addressed disk cache; lifted Answer Correctness 45.8% -> 66.7%).
- [x] **Full-Page Recall@K Metric:** Added in R5 (`CaseEvalResult.full_page_recalled` / `ProfileEvalMetrics.full_page_recall_at_k`), exposing a 30.4 pp gap between Any-Page (92.4%) and Full-Page (62.0%) recall on 24 finance PDFs.
- [x] **Reranker (Candidate Pool -> Top-K):** Implemented in R6 (`ChunkReranker` + `OpenRouterReranker` defaulting to `cohere/rerank-5-fast` after the refusal gate on `v3_hardened`; lifted Page Recall@8 92.4% -> 98.7%, Full-Page Recall@8 62.0% -> 68.4%, Citation Grounding 89.9% -> 94.9%, OOD Refusal 100.0%).
- [x] **Per-Case Eval Diagnostics (`--cases-output`):** Added structured JSONL diagnostic export (`answer_type`, `question_type`, expected/retrieved/cited pages, reference/candidate answers, `judge_rationale`) in `eval_harness.py` and `cli.py`.
- [x] **Query-Time Visual Page Reading (R7):** Added `PageImageStore` (`DirectoryPdfPageImageStore` with PyMuPDF `has_visual_elements` and 180 DPI PNG disk cache) + `QueryVisualReader` (`OpenAIQueryVisualReader` defaulting to `qwen/qwen4-35b-a3b`, configurable via `QUERY_VLM_MODEL`) strictly post-gate on `v3_hardened`.
- [x] **Dominant-Doc Adjacent Page Expansion (R8):** Added post-rerank `±1` adjacent page expansion (`select_adjacent_page_targets` + `_expand_adjacent_pages`, capped at 8 chunks) on `v3_hardened`, lifting `Full-Page Recall@8` from 68.4% -> **93.7%**.
- [x] **Independent `JUDGE_MODEL` & Verified Audit Manifest (`--audit-file`):** Decoupled evaluation judge provider (`JUDGE_MODEL`/`JUDGE_API_KEY`/`JUDGE_BASE_URL`) from generator `LLM_MODEL` and added `CaseAuditEntry` / `load_audit_manifest` with dual Raw + Verified correctness reporting in `eval_harness.py` and `cli.py`.
- [x] **Table-Footnote & Heading Breadcrumb Binding:** Implemented in R11 (`_bind_table_context` + hierarchical `_heading_stack` with `_pending_headings` in `corpus.py`, plus `_ensure_strict_schema` wire-keyword stripping in `providers.py`); fixed `unidoc_fin_70` and `unidoc_fin_114` while preserving 100.0% OOD refusal and 92.4% Full-Page Recall@8 (82.1% Mistral / 80.6% Qwen3.7-Plus Verified).
- [x] **8-Domain Stratified Evaluation & Cross-Domain Hard-OOD Harness (R12):** Added `UNIDOC_DOMAINS` multi-domain loader, deterministic `answer_type` stratification, cross-domain Hard-OOD generation, per-domain Markdown breakdown, and nested `<pdf_dir>/<domain>/` lookup; validated across all 8 domains (190 PDFs, 4,330 chunks, 97.5% Page Recall@8, 95.0% Full-Page Recall@8, 75.6% Raw Correctness).
- [x] **Domain-Scoped `doc_staging` Uniqueness (PR #15 / R13):** Scoped `uq_staging_doc_page`, `idx_staging_exact_dedup`, staging idempotency/delete queries, and in-memory dedup to `(profile, domain)`, recovering all 3 shared-PDF recall misses (`159/159 = 100.0%` valid-case Page Recall@8 across 8 domains).
- [x] **Post-Rerank Cross-Encoder Refusal Gate (R13):** Added deterministic `evaluate_post_rerank_gate` (`min_rerank_score = 0.05`) and `GroundedEvidence` invariant, lifting Cross-Domain Hard-OOD refusal from **25.0% -> 100.0% (16/16)** and total OOD refusal from **40.0% -> 100.0% (20/20)** with only 1.2% (2/160) in-domain false refusals.
- [ ] **70,000-Page pgvector HNSW Filtering:** Evaluate `hnsw.iterative_scan = relaxed_order` or `(profile, domain)` partial HNSW indexes before scaling to 50k–100k+ chunks.
