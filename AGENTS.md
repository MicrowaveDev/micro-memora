# Micro Memora

Read README.md and docs/plan.md first. Keep retrieval independent of the host application and the Memora server. Use feature branches and pull requests against main. Never merge on behalf of the owner.

Use synthetic fixtures and offline tests by default. Never commit model weights, caches, personal data or credentials. Keep model downloads explicit and separate from tests.

Run `cargo build --locked`, `cargo fmt --check`, `cargo check --locked`, `cargo test --locked`, `cargo clippy --locked --all-targets -- -D warnings` and `git diff --check`. Check fixture integrity with `shasum -a 256 -c fixtures/checksums`. Keep the pinned reference independent of Rust output.

For retrieval changes follow README.md and run `cargo run --locked --offline --example probe -- "$runtime" .local/e5` with explicit local files. Record ranking and score drift in docs/plan.md. Keep host-specific selection rules out of src/. The hub maintainer updates the manifest after merge.
