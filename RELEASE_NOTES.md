# SpecForge v1.0.0-rc1

SpecForge is a local research implementation of cached autoregression, neural speculation, suffix retrieval and adaptive decoding. It includes versioned experiment manifests, a FastAPI service with SSE and cancellation, and a Streamlit console.

The historical fixed retrieval arm achieved **1.080× [1.017, 1.422]** on the combined Phase 7 workload. The repaired Phase 7.1 adaptive policy preserved the tested greedy parity contract and achieved **0.975× [0.947, 0.984]** under a separately timed comparison. The canonical schedule guarantee is relative to the tested target-only runtime. [Evidence audit](research/evidence-audit.md)

| Environment | Scope |
| --- | --- |
| Windows and Ubuntu, Python 3.12 | Hosted offline checks, CPU dependencies, package build |
| Windows, RTX 2050, Torch 2.11.0+cu128 | Local FP16 pretrained validation using pinned artifacts |
| Loopback serving | Trusted local research use |

Install from the checkout with the [locked setup](docs/reproducibility.md) and use the [deployment guide](docs/deployment.md) to launch the API and dashboard. See the [manuscript](research/manuscript/README.md), [limitations](docs/limitations.md), and [release checklist](docs/release-checklist.md). Generated downloads and frozen inventories are listed in the [artifact manifest](research/release-artifacts.md).

## Final research source update

Phase 10.6 adds the final research paper, frozen evidence index, citation metadata and reproduction audit. The runtime remains version 1.0.0rc1 and the historical tag identifies the original candidate. Use the final source commit for the consolidated research artifacts. [Publication package](research/publication/README.md)
