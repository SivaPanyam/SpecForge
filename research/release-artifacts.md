# Release artifacts

| Artifact | Source or workflow output | Verification |
| --- | --- | --- |
| Python wheel and source archive | `package-windows-latest` and `package-ubuntu-latest` workflow artifacts | `uv build`, installed-wheel imports and CLI smoke |
| Manuscript PDF | `manuscript` workflow artifact, locally `results/phase9/main.pdf` | LaTeX log checks and local Poppler rendering |
| Manuscript sources and bibliography | [Manuscript directory](manuscript/README.md) | Citation and evidence ledgers |
| Frozen v1 evidence | [Inventory](../experiments/phase7/checksums.json) | SHA-256 and regenerated summary |
| Frozen v2 evidence | [Inventory](../experiments/phase7-v2/checksums.json) | SHA-256 and regenerated timing summary |

The release source contains no model weights, corpora, raw inference traces, or generated token dumps. Build outputs and raw logs are stored outside Git history.

## Verified hosted build

Commit `358466b0ec28b555f838aaf94fea5e4809ba7c83` produced these GitHub Actions ZIP archives. Digests are the archive SHA-256 values reported by GitHub. Access and retention follow GitHub Actions settings. [Successful build](https://github.com/SivaPanyam/SpecForge/actions/runs/48235903380)

| Download | SHA-256 |
| --- | --- |
| [Manuscript](https://github.com/SivaPanyam/SpecForge/actions/runs/48235903380/artifacts/16250919094) | `a4020c652c5d3608f9589b520283da5366e0634c34687eb2e53e4d43489757f5` |
| [Windows build](https://github.com/SivaPanyam/SpecForge/actions/runs/48235903380/artifacts/16250909264) | `4807e79a655eee3b65fdf150e58c1a9728e9b482a3e1a934910a23b287ce66e0` |
| [Ubuntu build](https://github.com/SivaPanyam/SpecForge/actions/runs/48235903380/artifacts/16252485363) | `f8f3da952bba80997d625315c797aa79bb29736e71224db17b489e6dd07e89ba` |

The visually inspected local Windows manuscript PDF has SHA-256 `8af4aceb87d21690e22a10ae80717f149c62e393f02cd3e445c31e47b83f3bf6`. The hosted PDF uses the Ubuntu TeX toolchain, so its archive digest is recorded separately.
