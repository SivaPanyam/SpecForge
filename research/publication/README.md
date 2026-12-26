# SpecForge publication package

**Manuscript** SpecForge: Numerical Correctness and Cache-Dominated Speculative Decoding on a Laptop GPU.

**Author** Panyam Siva. The title page contains the existing authorized author contact.

**Abstract** We evaluate greedy output parity, retained KV differences, memory residency and paired latency in local speculative decoding. A 32-row SmolLM2-135M batch reached occupied-cache dominance on an RTX 2050. Canonical verification matched every primary whole batch. Synchronized mixed width matched three of 36 and saved no target calls. Execution geometry and cache residency remain confounded.

**Keywords** speculative decoding, numerical parity, finite precision, KV cache, reproducibility.

## Submission materials

- [PDF and source build](../manuscript/README.md), [LaTeX](../manuscript/main.tex), [appendix](../manuscript/appendix.tex), [bibliography](../manuscript/references.bib)
- [Synthesis figure](synthesis.pdf), [Phase 10.5 numerical panels](../../experiments/phase10/cache-dominated-parity-v1/numerical-panels.svg), [timing panels](../../experiments/phase10/cache-dominated-parity-v1/primary-panels.svg)
- [Evidence inventory](artifact-index.md), [reproduction audit](../final-reproducibility-audit.md), [claim audit](../final-claim-audit.md)
- [Software citation](../../CITATION.cff), [author checklist](submission-checklist.md), [communication materials](communications.md)

The public repository contains source, claims, checksums and sanitized experiment outputs. The locked offline suite exercises synthetic fixtures. Exact pretrained reproduction requires pinned model snapshots, matching source editions and live memory admission. This material is a venue-neutral submission candidate.

~~~bibtex
@software{siva_specforge,
  author = {{Panyam Siva}},
  title = {SpecForge},
  version = {1.0.0rc1},
  url = {https://github.com/SivaPanyam/SpecForge},
  note = {Cite the revision used}
}
~~~

[Final manuscript PDF](specforge-paper.pdf) | [Supplemental architecture, geometry, delayed-divergence and hardware panels](controls.pdf) | [Software scope audit](software-audit.md) | [Related-work comparison](related-work.md)
