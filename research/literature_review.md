# Literature review

## Problem and exactness

Autoregressive decoding samples the next token from the target distribution P(. | prefix) after applying the declared logit processors. A serial token loop repeatedly pays the target forward cost. Speculation proposes continuations cheaply, then scores several positions in one causal target pass. The benefit depends on target verification cost, proposal cost and the number of tokens committed. Batch-one decode throughput is the initial scope.

For each neural proposal x sampled from the actual draft law Q at its proposed prefix, accept with probability min(1, P(x)/Q(x)). At the first rejection, sample from R proportional to max(P−Q, 0). Accepted mass at token x is min(P(x), Q(x)). Total rejection probability equals the sum of the positive residuals, so the correction adds exactly the missing mass. A zero residual means rejection has zero probability in exact arithmetic. Repeat conditional on the committed prefix to recover the target sequence law. Use the post-temperature and post-truncation laws for both models, in the specified processor order. A sampled draft token must have positive Q mass.

```text
draw up to k draft tokens sequentially, retaining each actual Q
score all candidate prefixes with one causal target call
for each proposal in order:
    accept with min(1, P[x] / Q[x]); otherwise commit draw(normalize(max(P-Q, 0))) and stop the round
    commit accepted token; stop generation immediately at EOS or budget
if the entire proposal survived and budget remains: commit one draw from the final P
discard provisional cache entries beyond the valid prefix; consume any pending committed token before using its successor logits
```

Greedy verification compares candidate IDs with target argmax IDs and commits the target choice at the first mismatch. Kernel shape and precision can change near-tie logits, so token parity is an empirical gate even for mathematically equivalent implementations.

## Fixed-length theory

If each proposal is accepted with conditional probability α given survival and rounds are untruncated, the expected committed tokens are 1+α+…+α^k. At α=1 this is k+1. If verification costs one serial target step and each draft step costs c times that target step, idealized speedup is (1+α+…+α^k)/(1+kc). In practice estimate survival separately by position and compare aggregate committed tokens per unit time. Include synchronization, retrieval, cache reconciliation and controller costs. This model predicts decode time only, with no terminal truncation or prefill.

## Four sources

- **Leviathan, Kalman and Matias.** The paper derives the acceptance overlap E[accept | prefix] = Σmin(P,Q) = 1−TV(P,Q) and uses the fixed-length cost model above. Batch-one T5X translation and summarization on one TPU v4 compared an 11B target with several smaller checkpoints at temperatures 0 and 1. Table 2 reports 2.3–3.4× across these tasks/settings for the listed T5-small configurations. The simplified timing and acceptance assumptions can break with context length, kernel selection or shared hardware. Reproduce the exact algorithm and analytical checks locally, then repeat the experimental design at smaller scale. [Paper, §§2–4 and appendix A](https://arxiv.org/html/2211.17192)
- **Chen et al.** Chinchilla 70B and a shallow 4B assistant on 16 TPU v4 devices use conditional scoring and the same residual correction. Their batch-one XSum and HumanEval results report 1.92–2.46× at k=4, with draft and target step examples of 1.8 and 14.1 ms. Longer drafts can increase tail latency or regress mean latency. Exactness is subject to numerics. Task scores are indirect evidence of distribution agreement. Validate with enumerated distributions and matched small-model latency sweeps, without requiring the distributed checkpoint setup. [Paper, §§4–6](https://arxiv.org/html/2302.01318)
- **He et al. (REST).** Use longest-first token suffix lookup, a suffix array and a frequency-ranked continuation trie, then score candidate branches with attention restricted to their ancestors. At each visited position, draw from the target (or take argmax), follow a matching child if present and commit the target draw even when it misses. This samples directly from the target law and needs no neural Q or residual correction. Empty lookup takes one target step. On one A6000 and 96 CPU cores, batch-one HumanEval/MT-Bench runs with CodeLlama/Vicuna 7B/13B and code/conversation datastores yielded reported speedups of 1.62–2.36×. Their 12–27 GB datastores and domain dependence motivate a bounded, leakage-audited index here. A single-continuation implementation is a local simplification. A tree benchmark requires the original verification semantics. [Conference paper, §§3–5](https://aclanthology.org/2024.naacl-long.88.pdf)
- **Mamou et al. (DISCO).** The latest revision is titled *Dynamic Speculation Lookahead Accelerates Speculative Decoding of Large Language Models*. Train a shallow classifier of draft–target conformity and stop drafting adaptively without changing verification. The main greedy experiments on an 80 GB A100 use StarCoder and Vicuna pairs on MBPP, HumanEval, CNN/DM and Alpaca. Table 1 reports 1.84–2.15× versus target-only for DISCO and the paper reports 10.3% average improvement over tuned static length. Appendix G adds a CNN/DM run at temperature 1 (1.82× versus target-only). Two model pairs and limited stochastic evaluation constrain generalization. Reproduce the classifier policy with small models only if training/validation traces are feasible. Treat a confidence threshold as a separate baseline. [Paper, §§3–7](https://arxiv.org/html/2405.04304v5)

```text
REST: retrieve bounded trie from recent suffix; score tree on target
      sample target at current node; commit; follow matching child if present
      stop round at miss or leaf, or stop generation at EOS/budget
DISCO: draft one candidate; update classifier score; repeat while it recommends continuing and budget allows
       verify resulting block with the exact verifier
```

## Related work and research question

Hugging Face's dynamic assisted generation uses assistant confidence and adaptive scheduling. Pin settings and report its results separately from a locally implemented confidence baseline or DISCO classifier. BanditSpec already formulates online configuration selection as a bandit problem. REST itself discusses combining retrieval and neural approaches. The proposed local question is whether switching among the three decoding methods and lengths, based on measured payoff and memory headroom, improves paired throughput on a 4 GiB GPU after switching overhead. Include no-gain and regression cases. Novelty remains unestablished. [HF dynamic speculation](https://huggingface.co/blog/dynamic_speculation_lookahead) · [BanditSpec](https://openreview.net/pdf/ac426a53cbecd66cc6ca5d4a5d3b8ad2ec15d5bf.pdf#page=1)

All four primary full texts were accessible. Reported results above are source-paper measurements.

## Reproduction scope

The algorithm reproduction gates are a faithful ratio/residual verifier for the two neural papers, suffix-trie target sampling for REST, and a trained stop policy for DISCO. Keep the acceptance rules and selection semantics when substituting small local checkpoints, corpora and hardware. The original experiment configurations exceed the local device budget or rely on distributed checkpoints. Any benchmark results from substituted settings will be labeled scaled-down. Hardware-constrained method selection, transition costs and fallback behavior are the proposed research extension.

[Phase 5 implementation and reproduction notes](../docs/rest-decoding.md) describe which REST components were reproduced locally. The paper validates tree attention over larger models and external datastores. Phase 5 uses an ordinary causal branch reference and independently authored fixtures.
