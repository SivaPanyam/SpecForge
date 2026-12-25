# Phase 10.3.2 guarded verification results

The [frozen protocol](../../experiments/phase10/guarded-verification-v1/manifest.json) uses the prior published checkpoint and source identities. It separates archive reproduction, a projection diagnostic, and baseline timing. Timing is counterbalanced across the three baseline methods within each source and repetition. The design fits no threshold and provides descriptive paired estimates only. Natural, technical, code, repetitive, and low-overlap sources are distinct categories, with one source in each category.

Dual cache and checkpoint replay are assessed analytically because both must carry out canonical transitions before irreversible commitment under the current evidence. The margin guard is assessed offline. Only the isolated rowwise Q/K/V control is implemented for live testing, and no candidate is connected to production decoding. [Correctness contract](guarded-verification-analysis.md) · [Cost and memory analysis](guarded-verification-cost-model.md)

## Reproduction

Use an existing pinned local Qwen2.5-0.5B snapshot and fresh results paths. The benchmark runs after tests exit. It hashes the pinned files and checks host and device staging. Before each arm, it checks the unchanged context-specific memory gate. Profiling and forced-math projection checks run separately from timings.

```powershell
$env:HF_HUB_OFFLINE = '1'
$raw = 'results/phase10-guarded-v1'
$checkpoint = 'models/qwen2.5-0.5b/060db6499f32faf8b98477b0a26969ef7d8b9987'
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_guarded --checkpoint $checkpoint --output $raw
$archive = (Get-ChildItem 'results/phase10-3-loading-v1' -Recurse -Filter manifest.json | Select-Object -First 1).DirectoryName
.\.venv-phase9\Scripts\python.exe -m benchmarks.phase10_3_guarded_export $raw experiments/phase10/guarded-verification-v1 --archive $archive
.\.venv-phase9\Scripts\python.exe -m unittest discover -s tests -q
.\.venv-phase9\Scripts\python.exe scripts/check_release.py --local
```

The sanitized archive omits generated IDs and records exact output hashes instead. The raw results directory retains the generated IDs for exact comparison with the original archive. Phase 10.4 requires separate authorization and an admitted pinned Llama 3.1 8B configuration. Qwen does not exercise a cache-dominated regime.

## Width-invariant projection control

With math SDPA forced at both widths and the same first predictor history, the ordinary width-five run first differed at the layer-zero query projection. Evaluating each Q/K/V projection at width one restored equality through the first layer's Q/K/V projections. The first observable difference moved to the input of the layer-zero attention output projection, which is the attention result before the output linear layer. Later layers again had unequal projection values. [Control data](../../experiments/phase10/guarded-verification-v1/projection.json)

| Width-five control | First aligned full-logit error | Retained KV error after crop | Next width-one full-logit error |
| --- | ---: | ---: | ---: |
| Ordinary Q/K/V, math SDPA | 0.015625 | 0.03125 | 0.016387939453125 |
| Rowwise Q/K/V, math SDPA | 0.015625 | 0.03125 | 0.015625 |

The rowwise control does not restore state. This is an operator diagnosis, not a benchmark of a guarded implementation. No guarded architecture qualified for timed deployment evaluation.

## Archived replay and timing

The fresh process loaded the official snapshot with 4,136,685,568 host bytes available and 3,466,277,684 free VRAM bytes. All nine arm outputs matched their respective archived token sequences at 256, 512, and 1,024 inputs. Canonical matched cached throughout. The mixed first mismatches were indices **3, 1, and 1**, with the first aligned full-logit differences at predictors **256, 512, and 1,024**, respectively. The rowwise control was an isolated forward comparison and did not attempt stream repair.

All 15 paired timing cells completed at 256 inputs and 32 generated tokens. Every mixed-width error remained in the descriptive timing data. Its three mismatches were low-overlap repetitions at output index 3. Paired speedup is the median of per-cell cached duration divided by method duration, and therefore differs from the ratio of median durations. [Machine-readable summary](../../experiments/phase10/guarded-verification-v1/summary.json) · [Candidate decisions](../../experiments/phase10/guarded-verification-v1/architectures.json)

| Method | Exact pairs | Median latency | Latency range | Median TTFT | Median decode tok/s | Median target forwards | Median paired speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached | 15/15 | 2.852 s | 2.568–15.287 s | 0.183 s | 11.77 | 32 | 1.000× |
| Canonical adaptive | 15/15 | 3.656 s | 2.641–9.866 s | 0.142 s | 9.09 | 32 | 0.943× |
| Experimental mixed width | 12/15 | 3.189 s | 1.233–10.100 s | 0.285 s | 10.64 | 28 | 0.983× |

Canonical and mixed median verification times were 3.460 and 2.967 seconds. Mixed used fewer target forwards at the median but was still slower by paired request latency. The latency and paired-ratio ranges are broad, and this design does not establish an out-of-sample throughput gain. Among these observed timing summaries, cached is the lowest-median-latency exact baseline. The stable default retains its existing semantics. No justified guarded candidate advanced to longer timing or to runtime replay-cost measurements.

![Measured baseline latency and parity](../../experiments/phase10/guarded-verification-v1/latency-parity.svg)

Peak CUDA allocation was 1,088,050,176 bytes, peak CUDA reservation was 1,547,698,176 bytes, and Windows peak working set was 2,870,886,400 bytes. Minimum free VRAM across arm endpoints was 1,889,219,380 bytes. Short-lived free-memory minima and private committed bytes were not sampled here. In the 256-input reproduction diagnostics, cached and canonical used 3,330,048 logical and backing KV bytes. Mixed had the same logical size but retained 3,342,336 backing bytes. The actual timing maxima were 3,526,656 logical KV bytes for cached and canonical and 3,538,944 for mixed. No dual-cache or checkpoint duplication was allocated by the runtime study.

**Conclusion.** The measured mixed path neither preserves exact greedy parity nor provides a median paired speedup in this grid. The measured rowwise control fails the numerical-state check. The serial dual-cache and checkpoint-replay alternatives still require canonical transitions before commitment, and the margin experiment supplies no state certificate. These results justify retaining canonical verification on this configuration. They leave open whether a different model, hardware, or fully width-invariant implementation could improve the trade-off.
