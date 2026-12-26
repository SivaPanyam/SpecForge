# Reproduce the release evidence

## Offline software and artifacts

Windows and Ubuntu use Python 3.12 and the committed uv lock. The CPU installation and hosted CI need no checkpoints, indexes, or source books. Use the editable source checkout for the documented benchmark entry points.

```text
uv sync --locked --extra inference --extra server --extra dashboard --extra dev
uv pip check
uv run --no-sync python -m unittest discover -s tests -q
python scripts/check_release.py
uv build
```

The release checker verifies the public inventories and ledger schema. Add `--local` to inventory retained raw artifacts, when present. Build the paper from the [manuscript directory](../research/manuscript/README.md). See the [release checklist](release-checklist.md) for actual execution status.

## Frozen workloads and model provenance

- Phase 7 uses Project Gutenberg editions 11 (Alice), 84 (Frankenstein), 1342 (Pride and Prejudice), 1661 (Sherlock Holmes) and 345 (Dracula). The manifest assigns corpus build, calibration, validation and test roles. It pins exact bytes, source offsets, token hashes, index digests and controlled fixture identities. Gutenberg records U.S. public-domain status and its distribution terms. The frozen manifest declares MIT for the controlled fixtures. [Manifest](../experiments/phase7/manifest.json)
- Target SmolLM2-360M is pinned at `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`, weight SHA-256 `7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f`. Draft SmolLM2-135M is pinned at `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, weight SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`. Both model cards declare Apache-2.0. [Model setup](models.md)
- Benchmark runtime was native Windows, Python 3.12.10, RTX 2050, driver 610.88, Torch 2.11.0+cu128, Transformers 5.6.2, SDPA and FP16. The lock selects the CPU wheel for portable offline checks. [CUDA environment](environment.md)

Follow the [historical checkout and acquisition procedure](phase7-reproduction.md) for Phase 7 v1. It checks the upstream text hashes, builds token windows and bounded indexes, and supplies calibration, capture, reanalysis and plotting commands. Phase 7.1 uses its [separate parity and timing workflow](phase7-v2-validation.md) and rejects v1 greedy calibration. The [strict replay](phase7-parity-investigation.md) checks the exact archived input and target output. The [serving guide](deployment.md) and [HTTP and dashboard smoke commands](phase8-validation.md) cover deployment validation.

## Recompute historical summaries from retained inputs

Use new output paths. The release audit executed both commands and compared the outputs with the two released JSON summaries.

```text
python -m benchmarks.phase7_analysis --directory results/phase7-v1 --output results/phase9/v1-reanalysis.json
python -m benchmarks.phase7_analysis --directory results/phase7-v2-performance --output results/phase9/v2-reanalysis.json
```

The Phase 9 release audit reused local raw evidence. Fresh model and corpus acquisition and a complete timing rerun remain separate opt-in operations. A changed upstream edition, GPU, driver, precision or backend requires a separately documented validation.

## Final research record

[Research index](../research/README.md) | [Final synthesis and evidence](../research/publication/README.md) | [Clean-source audit](../research/final-reproducibility-audit.md)
