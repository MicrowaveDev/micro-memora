# Micro Memora

Planned Rust library for offline retrieval of relevant documents from a local collection. The first intended consumer is [Micro Trainer](https://github.com/MicrowaveDev/micro-trainer), which needs to find prepared answers to English and Russian interview questions.

**Status** — design only. There is no crate, downloadable application or service yet. See the [implementation plan](docs/plan.md) for milestones and evaluation criteria.

The library will rank caller-supplied documents and return stable IDs and similarity scores. The host owns the original text, decides whether to show suggestions and handles any network requests. [Memora](https://github.com/MicrowaveDev/memora) remains an optional knowledge service. Local retrieval should work offline once the model and documents are available.
