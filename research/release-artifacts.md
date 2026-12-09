# Release artifacts

| Artifact | Source or workflow output | Verification |
| --- | --- | --- |
| Python wheel and source archive | `package-windows-latest` and `package-ubuntu-latest` workflow artifacts | `uv build`, installed-wheel imports and CLI smoke |
| Manuscript PDF | `manuscript` workflow artifact, locally `results/phase9/main.pdf` | LaTeX log checks and local Poppler rendering |
| Manuscript sources and bibliography | [Manuscript directory](manuscript/README.md) | Citation and evidence ledgers |
| Frozen v1 evidence | [Inventory](../experiments/phase7/checksums.json) | SHA-256 and regenerated summary |
| Frozen v2 evidence | [Inventory](../experiments/phase7-v2/checksums.json) | SHA-256 and regenerated timing summary |

The release source contains no model weights, corpora, raw inference traces, or generated token dumps. Build outputs and raw logs are stored outside Git history.
