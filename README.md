# Micro Memora

Rust library for exact offline retrieval over a caller-supplied collection. [M1](docs/plan.md) reproduces the synthetic Micro Trainer vector probe. The host still owns documents, display rules and any network access. No application integration, server or model files are included.

## Build and verify

Use stable Rust with rustfmt and Clippy. The default tests skip the explicit local model check and need neither weights nor a runtime library.

```sh
cargo build --locked
cargo fmt --check
cargo check --locked
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
shasum -a 256 -c fixtures/checksums
```

## Run the offline comparison

One-time online preparation from the repository root on Apple Silicon macOS. Skip downloads if you already have the pinned files. The npm package supplies the native CPU library only. Rust loads it directly.

```sh
set -e
cargo fetch --locked
mkdir -p .local/e5/onnx
npm install --prefix .local --ignore-scripts --no-audit --no-fund onnxruntime-node@1.21.0
base=https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78
for file in tokenizer.json onnx/model_quantized.onnx; do
  curl -fsSL --retry 2 "$base/$file" -o ".local/e5/$file"
done
shasum -a 256 -c model.sha256
```

Run offline with trusted local paths. On other platforms supply the matching native ONNX Runtime library. Only macOS arm64 has been checked.

```sh
runtime=.local/node_modules/onnxruntime-node/bin/napi-v3/darwin/arm64/libonnxruntime.1.21.0.dylib
ORT_LIBRARY="$runtime" E5_DIR=.local/e5 cargo test --locked --offline --test local_e5 -- --ignored
cargo run --locked --offline --example probe -- "$runtime" .local/e5 > .local/report.tsv
```

The example writes per-query comparisons to stdout and split summaries to stderr. Any ordered top-three change or absolute top-score delta above 0.00001 fails the run. See [M1 findings](docs/plan.md#m1--reproduce-retrieval-in-rust) for precision limits and misses.

## Replay M2

[Results and frozen protocol](docs/m2.md) give a **no-go** for integration. The separate example uses the same pinned runtime and model paths as above. It needs no sibling checkout. Use Python 3 with assertions enabled and the standard library. Run from the repository root on macOS after preparation.

```sh
set -e
shasum -a 256 -c model.sha256
cargo test --locked --offline --example evaluate
cargo build --locked --offline --release --example evaluate
for split in dev test; do
  /usr/bin/time -l target/release/examples/evaluate "$runtime" .local/e5 "$split" >".local/$split.tsv" 2>".local/$split.log"
  python3 evaluation/report.py "$split" ".local/$split.tsv" >".local/$split-summary.tsv"
  diff -u "evaluation/results/$split-summary.tsv" ".local/$split-summary.tsv"
done
```

The report checks document separation, labels, method coverage, display decisions and dev calibration. For a model-free review substitute `evaluation/results/$split.tsv` as its input. Compare quality tables across runs. Timings vary. The headerless [fixtures](evaluation/) use split, document, question and optional answer for cards, then anchor document, group, English and Russian for query pairs. Missing and unrelated groups have no correct answer.

## Library contract

```rust
use micro_memora::{E5, Index};
use std::path::Path;

fn example(runtime: &Path, model_dir: &Path) -> Result<(), micro_memora::Error> {
    let model = E5::load(runtime, model_dir)?;
    let mut index = Index::build(model, &[("a", "A cache stores reusable results.")])?;
    for hit in index.search("Зачем нужен кеш?", 3)? {
        println!("{} {}", hit.id, hit.score);
    }
    Ok(())
}
```

Use one trusted runtime per process. The first loaded library stays active. Build once with unique nonblank IDs and nonblank text. The index retains the session, IDs and normalized vectors. Queries must be nonblank and k must be 1 through 100. Inputs over 512 tokens including the E5 prefix and special tokens fail explicitly. Search returns at most k borrowed IDs and cosine scores, with ties ordered by ID. An empty collection returns no hits. Scores do not estimate answer correctness.

**Memora integration limit.** A card of up to 10,000 characters can exceed 512 tokens. The tokenizer has truncation disabled. An oversized query returns `Error::TooLong(actual_tokens)` before inference. An oversized document fails the entire build with `Error::Indexing` containing its ID and the same underlying error. The host needs a policy for long cards before integration. The explicit local test exercises both paths with 10,000 synthetic characters and checks that a subsequent short query succeeds.
