# Offline retrieval plan

## Scope and evidence

Start with English documents and English or Russian queries. Return a ranked list of up to k candidate IDs with scores. Scores describe similarity, not confidence that an answer is correct. The caller supplies unique opaque IDs and searchable text. Micro Trainer maps each ID back to its document and block, validates the answer and renders it.

The [Micro Trainer probe](https://github.com/MicrowaveDev/micro-trainer/tree/88f09e0/experiments/semantic-search) used 52 synthetic cards, including one blank answer, with a quantized multilingual E5 model. On 24 positive controls the hybrid placed 20 first and 21 in the top three. Without a cutoff it also returned candidates for all 12 negatives. A development-set cutoff left 6 correct hits and 3 false positives. These are prototype results, not Rust library benchmarks or a comparison with live Memora.

## M1 — Reproduce retrieval in Rust

- Build one small library with an in-memory index and an offline test harness. Validate unique IDs, nonempty text and query, a bounded result count and deterministic tie ordering. Test empty collections and fewer than k results.
- Use one local embedding backend and explicit model files. Start with the probe's preprocessing, model revision, query and passage prefixes, mean pooling and normalization. Compare exact cosine ranking before introducing optimizations. Keep the model loaded and index documents once per collection.
- Reuse the pinned synthetic fixtures through the test harness. Compare ranked IDs against the probe, document numerical differences and inspect misses. Keep the existing lexical and hybrid methods as baselines. Do not copy application-specific ranking rules into the core.
- Return explicit model and indexing errors. Never silently contact a service, download weights or treat a failed search as a valid empty result. Check distribution terms before shipping any model or runtime.

### M1 findings — implemented and verified locally (#3)

[Reproduction commands](../README.md#run-the-offline-comparison). The [fixtures](../fixtures/) copy contracts/cards.json and experiments/semantic-search/{dev.tsv,test.tsv,results.txt} from Micro Trainer commit 88f09e08d897c67532cd4bb594fb958f8055b04a. The harness skips the one blank answer and encodes 51 question + space + answer passages once. It uses Xenova/multilingual-e5-small q8 revision 761b726dd34fb83930e26aab4e9ac3899aa1fa78 with ONNX Runtime 1.21.0 CPU, two intra-op threads, macOS arm64. Each input has the original `passage: ` or `query: ` prefix, special tokens, masked mean pooling over the last hidden state and L2 normalization. The index scans all 384-dimensional vectors.

All 20 dev and 36 test ordered top-three lists matched `vectorRaw`. Maximum absolute differences from `vectorMax` were 0.000004574 and 0.000005053 respectively. Only the best score is recorded to five decimals. Rust accumulates and normalizes in f64 from f32 outputs. Two test rows round differently at the last decimal, 0.862024947 vs 0.86203 for “how does low balancing work” and 0.749505014 vs 0.74950 for the Russian Go race detector query. The harness allows one last-place unit for rounding and arithmetic differences. It cannot verify the other two scores or ranks beyond third.

| Method | Dev top 1 / top 3 of 12 | Dev negatives with hits of 8 | Test top 1 / top 3 of 24 | Test negatives with hits of 12 |
| --- | --- | --- | --- | --- |
| Recorded lexical | 1 / 1 | 2 | 8 / 8 | 5 |
| Rust and recorded vector, raw | 7 / 10 | 8 | 19 / 21 | 12 |
| Recorded hybrid, raw | 6 / 10 | 8 | 20 / 21 | 12 |

The lexical and hybrid rows come from [results.txt](../fixtures/results.txt). No thresholds or host bonuses enter the library. Both dev top-three misses were Russian queries about retries and compression. On test, load balancing missed in both languages, led by message queues in English and safe deployment in Russian. The Russian backup cost query retrieved serialization first and missed the target entirely. The remaining two wrong first results put the Russian queue question third and the noisy latency question second behind a project-specific latency card. Raw search always returned candidates on negatives. Display safety remains open.

The local model test confirms that 10,000 synthetic characters can exceed the 512-token input budget. Long documents and queries fail explicitly without truncation. Memora cards can reach 10,000 characters, so a host policy is needed before integration. No runtime or weights are distributed. Other platforms and redistribution terms remain unchecked.

## M2 — Check usefulness before integration

Use a fresh labeled set with at least 100 queries, including paraphrases, simulated recognition errors, confusingly similar topics, missing facts and unrelated questions. Separate calibration and evaluation by target document. Freeze parameters before evaluation. Compare current lexical search, semantic ranking and any proposed hybrid on the same corpus. Evaluate both candidate lists and the host's decision to display an answer.

Report top-1 and top-3 hits, wrong first results, false positives and abstentions per language and group. Record model size, cold startup, indexing time, peak memory and warm p50/p95 including query encoding. Repeat offline on supported platforms before release. Provisional integration targets are at least 90% top-3 after filtering, warm p95 at most 150 ms and no higher false-positive rate than the existing search on the same controls. A claim of parity with Memora requires a separate paired evaluation with the same data and real embeddings.

### M2 findings — no-go (#5)

[Offline report](m2.md) and [replay](../README.md#replay-m2). With 44 calibration and 120 held-out queries, displayed top-three hits were 11/84 lexical, 53/84 E5 and 55/84 hybrid. False positives were 14/36, 17/36 and 19/36 respectively. Both semantic methods passed the latency gate but failed both quality gates. Keep M3 on hold. M2 replay reproduced all ranks and scores locally. The independent M1 probe again had zero changed lists and maximum absolute score deltas 0.000004574 dev and 0.000005053 test. Other operating systems and live Memora parity remain unchecked.

### M2b — second offline split (#7)

[Report and replay](m2b.md). No-go. Query centering retained M2 vector order but reduced displayed Russian top-three hits from 14/42 to zero. Overall FP fell from 14/36 to 1/36 with only 4/84 displayed hits. Search p95 was 3.164 ms. Replay matched all ranks and scores. The M1 probe had zero changed lists and maximum absolute score deltas 0.000004574 dev and 0.000005053 test.

## M3 — Hand off to the host

After review, pin the accepted revision in Micro Trainer through Cargo and commit its lockfile. Test a standalone checkout without sibling repositories. The host owns model setup, optional library sync, company tags, full answers, translations, styles, GPT permissions and fallback policy. Keep the previous search available for rollback. The Live accordion can ship independently.

No desktop UI, HTTP server, background daemon, database, automatic sync, external API or second ranking model in the first library milestone. Revisit persistence or approximate indexing only after measurements show a need.

## Micro Trainer integration checks (#1)

[Live](https://github.com/MicrowaveDev/micro-trainer/pull/26) and the [Materials proposal](https://github.com/MicrowaveDev/memora/issues/5) share a display rule. Present zero to three distinct questions in rank order, with at most one answer expanded. A formulation of an answer never consumes another result slot. The two sources keep their own APIs, models and thresholds.

- **Before indexing.** The host selects answered Q&A only. Exclude projects, blank answers, question-only markers and copies of the question. Assign a unique opaque ID per document and block pair within a snapshot. Index the question and base answer once. Keep optional Senior and Example text in the host. A style edit alone should not rebuild embeddings.
- **Retrieve.** For Live request k = 3. Accept original RU or EN text when evaluating multilingual retrieval. Return up to three distinct IDs in descending similarity with deterministic ties. The host can prefer a selected company on equal relevance among those candidates. A server may prioritize tags across a larger pool. Record the difference rather than promising identical order. Never hard-code application tags or the probe cutoff in the library.
- **Resolve.** The host applies a calibrated display rule and joins against the same snapshot. Preserve the remaining order, retrieve complete cards and discard duplicates. An unknown ID or stale snapshot is a consistency failure, not evidence that no answer exists. Do not trigger a cloud fallback on failure. Candidate scores stay diagnostic and are not probabilities.
- **Verify.** Extend M2 with zero, one and three results, colliding block names in different documents, a missing answer, stale IDs, a stronger general result and a weaker tagged result. Include a known topic with an unknown fact. Compare pre-filter and displayed hits separately against the same labeled examples. Record wrong first answers and potential fallback counts without external calls. Measure the first displayed answer separately from local retrieval and translation. No server, UI or shared protocol package is required for these checks.
