# M2b — query-relative E5 (#7)

Synthetic fixtures frozen at 5e10002. Follow [M2](m2.md) unchanged for splits, metrics, timing and gates. Compare its original lexical, vector and hybrid policies (36, 0.80, 0.80) against vector cosine minus the arithmetic mean over all 19 answered cards for that query. Keep order. Filter each top-three hit independently. A lower cross-language background similarity could penalize Russian under a global absolute cutoff. Centering may compensate and suppress diffuse unrelated matches, but an unsupported detail can still stand out.

Choose only the centered cutoff, the first hundredth from 0 to 1.11 with dev FP no higher than dev lexical. One shared threshold across languages. Require at least 76/84 displayed hits, FP no higher than test lexical and warm search p95 at most 150 ms simultaneously. No test tuning.

Dev lexical returned zero of 14 negatives. Freeze centered at 0.09 before running test.

## Decision — keep M3 on hold

Cutoff and dev results committed at a37cd81 before test. All four policies fail the joint gate. The candidate passes latency and the lexical limit of 12 FP but loses 51 displayed hits versus M2 vector. Reject it. Keep production unchanged.

| Test policy | Raw first / top 3 | Shown first / top 3 | Shown EN / RU top 3 | Wrong first | FP missing / unrelated | Empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lexical | 22 / 25 | 12 / 12 | 12 / 0 | 0 | 11 / 1 | 96 |
| M2 vector | 65 / 81 | 47 / 55 | 41 / 14 | 10 | 12 / 2 | 49 |
| M2 hybrid | 65 / 80 | 48 / 55 | 41 / 14 | 10 | 15 / 2 | 45 |
| Centered | 65 / 81 | 4 / 4 | 4 / 0 | 0 | 1 / 0 | 115 |

Denominators are 84 positives (42 per language), 28 missing facts, eight unrelated negatives and 120 queries for empty lists. [Dev](../evaluation/m2b/results/dev-summary.tsv) and [test](../evaluation/m2b/results/test-summary.tsv) include raw and displayed breakdowns by group and language. This is a fixed-policy comparison. M2 thresholds came from the original split, so differences include calibration effects.

On dev, lexical, vector, hybrid and centered displayed 2, 24, 24 and 0 of 30 positives with 0, 5, 6 and 0 FP respectively. The unsupported pixel distance for lazy loading scored 0.08827, above even the strongest positive (0.08498). Matching the lexical budget forced abstention on all 44 queries. Five dev documents and seven negative pairs make this rule sensitive to one example.

On test, raw E5 put 39 Russian targets in three. Centering preserved every rank but the strongest Russian positive scored only 0.07739. All four retained hits were English speech errors. The sole false positive matched form labels when asked for their font. Relative prominence still rewards a specific topic even when the answer lacks the requested detail. Future work should test whether the answer supports the requested fact on fresh controls.

The new shared index covers five dev documents on containers and images and fourteen test documents on browser features. As in M2, each has four query pairs including one missing fact. A blank sprite ownership card is excluded. Synthetic translations and simulated errors share scenarios. Topic shift and the small index limit generalization. No live traffic or Memora parity measurement.

## Release CPU timing

Same hardware, runtime and model as M2. One bilingual warm-up, then independent encoding per semantic method in table order. Nearest-rank milliseconds include filtering. Answer timing includes lookup on nonempty queries only. Load 624.850 ms, index 74.811 ms, peak process RSS 685,129,728 bytes. File cache uncontrolled.

| Policy | Search p50 / p95 | First answer p50 / p95 | Answers |
| --- | ---: | ---: | ---: |
| Lexical | 0.013 / 0.017 | 0.012 / 0.016 | 24 |
| M2 vector | 2.530 / 3.931 | 2.379 / 4.199 | 71 |
| M2 hybrid | 2.439 / 3.280 | 2.340 / 3.249 | 75 |
| Centered | 2.363 / 3.164 | 2.063 / 2.574 | 5 |

Only five centered answer samples make that p95 the maximum. Small timing differences may reflect scheduling. A second run reproduced all 656 non-timing rows exactly.

## Offline replay

Use the [local files and runtime variable](../README.md#run-the-offline-comparison) and Python 3.9+ with assertions enabled. Set model to the verified local E5 directory. For model-free validation run the report on each committed TSV instead.

```sh
set -e
model=.local/e5
d=evaluation/m2b/results
cargo test --locked --offline --example evaluate
cargo build --locked --offline --release --example evaluate
for split in dev test; do
  out=".local/m2b-$split"
  /usr/bin/time -l target/release/examples/evaluate "$runtime" "$model" "m2b-$split" >"$out.tsv" 2>"$out.log"
  python3 evaluation/report.py "m2b-$split" "$out.tsv" >"$out-summary.tsv"
  diff -u "$d/$split-summary.tsv" "$out-summary.tsv"
  cut -f1-8 "$out.tsv" >"$out-quality.tsv"
  cut -f1-8 "$d/$split.tsv" | diff -u - "$out-quality.tsv"
done
```
