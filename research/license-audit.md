# License and provenance audit

The project owner authorized Apache-2.0 for SpecForge source on 2026-12-09. The canonical text is included in the source tree and wheel. The existing controlled-fixture licensing declaration remains scoped to the fixtures. [Source license](../LICENSE)

Both pinned SmolLM2 model cards declare Apache-2.0. Their weights remain external. The Phase 7 experiment manifest records Gutenberg editions as U.S. public domain with Project Gutenberg terms applying and marks the controlled fixtures MIT. Rights can differ by jurisdiction. Preserve upstream notices if redistributing upstream material. [Models](../docs/models.md) · [Frozen manifest](../experiments/phase7/manifest.json)

Dependency versions are fixed in the lock. Validate declared license expressions and notices against the installed distributions. The project wheel does not bundle the dependency wheels, model weights, Gutenberg corpus or indexes.

## Direct dependencies on the clean Windows CPU profile

| Package | Version | Declared terms |
| --- | --- | --- |
| PyTorch | 2.11.0+cpu | BSD-style project license with bundled notices |
| Transformers | 5.6.2 | Apache-2.0 |
| Tokenizers | 0.22.2 | Apache-2.0 classifier |
| psutil | 7.2.2 | BSD-3-Clause |
| FastAPI | 0.166.0 | MIT |
| Uvicorn | 0.56.0 | BSD-3-Clause |
| Streamlit | 1.68.0 | Apache-2.0 |
| Plotly | 6.9.0 | MIT |
| HTTPX | 0.29.0 | BSD-3-Clause |

The audit uses installed distribution metadata and license files where present. Transitive software is resolved by the lock and installed separately. Distribution metadata is an inventory rather than a legal opinion or exhaustive audit of vendored native components.

The [installed distribution inventory](dependency-licenses.csv) records 68 distributions, including SpecForge. All except protobuf contained an expression, classifier or license-file declaration. Protobuf's upstream BSD-3-Clause license is documented separately because the installed wheel metadata provides no declaration in those fields. [Protobuf license](https://github.com/protocolbuffers/protobuf/blob/main/LICENSE)

The final figures are derived from public SpecForge measurements. The publication package links source and model identities without redistributing checkpoint weights, source corpora or generated continuations. CPython source provenance and Gutenberg terms remain in the frozen source manifests. [Artifact index](publication/artifact-index.md)
