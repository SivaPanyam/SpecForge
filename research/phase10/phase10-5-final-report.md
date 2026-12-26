# Phase 10.5 final report

Canonical preserved the batched cached reference in **36/36** primary comparisons. Synchronized mixed width preserved the entire batch in **3/36** and executed multi-position decode in **36** primary cells. Occupied backing measurements establish the memory regime for each boundary. The experiment compares associations across shape changes and cannot identify a causal effect of cache dominance.

## Evidence and methods

The historical Phase 10.4 reference used a single local dense FP16 checkpoint with batch size 32. Phase 10.5 reproduced historical width-one digests and the crossover before evaluating held-out primary cohorts. The protocol freezes six hypotheses, source provenance, model and tokenizer identity, geometry and method order. Its two independent 32-row cohorts cover natural text, technical writing, code, repetition and low-overlap controls.

[Historical feasibility](phase10-4-feasibility-results.md)  |  [Frozen protocol](phase10-5-protocol.md)  |  [Correctness contract](phase10-5-batched-correctness.md)  |  [Historical gate records](../../experiments/phase10/cache-dominated-parity-v1/regression.json)

## Coverage and controls

The main runner recorded **54/54** cells across all tiers, **162** measured arms and **0** rejected arms. Timing and aligned diagnostics remain separate. Input and cache geometry, warmup and timing, scope limitations, and negative findings are recorded in the companion reports. Repetition is a timing and repeatability unit rather than an independent source.

[Numerical results and margin analysis](phase10-5-numerical-results.md)  |  [Performance and memory](phase10-5-performance-results.md)  |  [Causal analysis](phase10-5-causal-analysis.md)

## Reproduction

Use the local SmolLM2-135M checkpoint and pinned Dracula edition from Phase 10.4. The primary runner checks the frozen input digests, model and runtime. Use the same CPython standard library and project technical source files named in the source procedure. Completed cells can be resumed in the existing ignored output directory. A fresh directory starts an independent run.

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_5 --checkpoint models/tokenizers/SmolLM2-135M --output results/phase10-cache-dominated-parity-reproduction
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_5 --checkpoint models/tokenizers/SmolLM2-135M --output results/phase10-cache-dominated-parity-reproduction --followup
python -m benchmarks.phase10_5_export --raw results/phase10-cache-dominated-parity-reproduction --public results/phase10-cache-dominated-parity-export --plot
.\.venv-phase9\Scripts\python.exe -m unittest discover -s tests -q
.\.venv-phase9\Scripts\python.exe scripts/check_release.py --local
```

The exporter uses Matplotlib for figures. The release workflow compiles the manuscript with latexmk.

[Closure](phase10-5-closure.md)  |  [Phase 10.6 entry requirements](phase10-6-entry-requirements.md)
