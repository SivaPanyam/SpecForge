# Final reproducibility audit

The clean baseline is the tracked-source archive of commit `e4ba78fe4795cc91f47b538603ebd15a157a07b6`. A fresh environment resolved the existing lock with CPython 3.12.10, uv 0.12.2 and CPU Torch 2.11.0. Copy-mode installation avoided a OneDrive hardlink failure. No pretrained experiment was rerun.

~~~powershell
git archive --format=tar -o baseline.tar e4ba78fe4795cc91f47b538603ebd15a157a07b6
# Extract to a new directory and work there for the baseline checks.
$env:UV_LINK_MODE='copy'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
uv sync --offline --locked --no-editable --extra inference --extra server --extra dashboard --extra dev --python 3.12
uv pip check
uv run --no-sync python -m unittest discover -s tests -q
uv build --offline
# From the final source, validate public artifacts and regenerate vector figures.
python scripts/check_release.py
python scripts/audit_final_research.py --figure research/publication/synthesis.pdf --supplemental research/publication/controls.pdf
~~~

The isolated baseline passed 148 offline tests, checked 68 installed packages and built the source distribution and universal Python wheel. The wheel was reinstalled with `uv pip install --offline --reinstall-package specforge --no-deps`. Package imports and both module help entry points were checked outside the source checkout.

The final public-data audit recomputes the specified historical counters, the two-process occupied-cache crossover and the Phase 10.5 primary counters with paired latency ratios. The manuscript compiled from LaTeX through Tectonic and was visually reviewed across all eight pages. Reproduction retains original measured values. No new CUDA timings, model downloads or hardware regimes were introduced.

The archived Phase 7 inventories support separate local verification when those raw assets are retained. Public checkouts can verify their public inventories. The distribution is the runtime package; the repository source is the entry point for research fixtures, evidence and figures. A cold installation requires access to pinned distribution wheels or a populated uv cache.

[Artifact index](publication/artifact-index.md) | [Claim audit](final-claim-audit.md) | [Manuscript build](manuscript/README.md)
