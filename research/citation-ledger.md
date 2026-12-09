# Citation ledger

Primary publication and project documentation records were checked for title, author list and scope on 2026-12-09. Bibliography identifiers match the manuscript source.

| Work | Authors | Venue and year | Identifier | Claim supported | Status |
| --- | --- | --- | --- | --- | --- |
| Fast Inference from Transformers via Speculative Decoding | Yaniv Leviathan, Matan Kalman, Yossi Matias | ICML / PMLR, 2023 | arXiv:2211.17192 | Parallel target scoring and exact categorical correction | Verified. [Proceedings](https://proceedings.mlr.press/v202/leviathan23a.html) |
| Accelerating Large Language Model Decoding with Speculative Sampling | Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper | arXiv, 2023 | arXiv:2302.01318 | Conditional block scoring and residual sampling within hardware numerics | Verified. [Preprint](https://arxiv.org/abs/2302.01318) |
| REST: Retrieval-Based Speculative Decoding | Zhenyu He, Zexuan Zhong, Tianle Cai, Jason Lee, Di He | NAACL, 2024 | 10.18653/v1/2024.naacl-long.88 | Retrieval proposal generation and packed tree verification | Verified. [ACL Anthology](https://aclanthology.org/2024.naacl-long.88/) |
| Dynamic Speculation Lookahead Accelerates Speculative Decoding of Large Language Models | Jonathan Mamou, Oren Pereg, Daniel Korat, Moshe Berchansky, Nadav Timor, Moshe Wasserblat, Roy Schwartz | arXiv, 2024 | arXiv:2405.04304 | Learned adaptive draft stopping | Verified. [Preprint](https://arxiv.org/abs/2405.04304) |
| Efficient Memory Management for Large Language Model Serving with PagedAttention | Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica | SOSP, 2023 | 10.1145/3600006.3613165 | Serving-level memory management, dynamic allocation and sharing | Verified. [Publisher](https://doi.org/10.1145/3600006.3613165) |
| Numerical Accuracy | PyTorch contributors | PyTorch documentation, rolling | No DOI | Floating-point differences between batched and sliced execution and reduced-precision SDPA considerations | Verified. [Documentation source](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/numerical_accuracy.md) |

Original paper speedups describe their own systems and are excluded from SpecForge's measured comparisons. The literature supports framing this work as a scaled reproduction and empirical study. The controller and parity case study are project-specific engineering and experimental contributions, with priority unestablished.
