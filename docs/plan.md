# Offline retrieval plan

## Scope and evidence

Start with English documents and English or Russian queries. Return a ranked list of up to k candidate IDs with scores. Scores describe similarity, not confidence that an answer is correct. The caller supplies unique opaque IDs and searchable text. Micro Trainer maps each ID back to its document and block, validates the answer and renders it.

The [Micro Trainer probe](https://github.com/MicrowaveDev/micro-trainer/tree/88f09e0/experiments/semantic-search) used 52 synthetic cards, including one blank answer, with a quantized multilingual E5 model. On 24 positive controls the hybrid placed 20 first and 21 in the top three. Without a cutoff it also returned candidates for all 12 negatives. A development-set cutoff left 6 correct hits and 3 false positives. These are prototype results, not Rust library benchmarks or a comparison with live Memora.

## M1 — Reproduce retrieval in Rust

- Build one small library with an in-memory index and an offline test harness. Validate unique IDs, nonempty text and query, a bounded result count and deterministic tie ordering. Test empty collections and fewer than k results.
- Use one local embedding backend and explicit model files. Start with the probe's preprocessing, model revision, query and passage prefixes, mean pooling and normalization. Compare exact cosine ranking before introducing optimizations. Keep the model loaded and index documents once per collection.
- Reuse the pinned synthetic fixtures through the test harness. Compare ranked IDs against the probe, document numerical differences and inspect misses. Keep the existing lexical and hybrid methods as baselines. Do not copy application-specific ranking rules into the core.
- Return explicit model and indexing errors. Never silently contact a service, download weights or treat a failed search as a valid empty result. Check distribution terms before shipping any model or runtime.

## M2 — Check usefulness before integration

Use a fresh labeled set with at least 100 queries, including paraphrases, simulated recognition errors, confusingly similar topics, missing facts and unrelated questions. Separate calibration and evaluation by target document. Freeze parameters before evaluation. Compare current lexical search, semantic ranking and any proposed hybrid on the same corpus. Evaluate both candidate lists and the host's decision to display an answer.

Report top-1 and top-3 hits, wrong first results, false positives and abstentions per language and group. Record model size, cold startup, indexing time, peak memory and warm p50/p95 including query encoding. Repeat offline on supported platforms before release. Provisional integration targets are at least 90% top-3 after filtering, warm p95 at most 150 ms and no higher false-positive rate than the existing search on the same controls. A claim of parity with Memora requires a separate paired evaluation with the same data and real embeddings.

## M3 — Hand off to the host

After review, pin the accepted revision in Micro Trainer through Cargo and commit its lockfile. Test a standalone checkout without sibling repositories. The host owns model setup, optional library sync, company tags, full answers, translations, styles, GPT permissions and fallback policy. Keep the previous search available for rollback. The Live accordion can ship independently.

No desktop UI, HTTP server, background daemon, database, automatic sync, external API or second ranking model in the first library milestone. Revisit persistence or approximate indexing only after measurements show a need.
