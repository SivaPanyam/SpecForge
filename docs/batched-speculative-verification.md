# Experimental batched speculative verification

The Phase 10.5 runner compares fixed-batch cached, canonical adaptive and synchronized mixed-width greedy decoding. Canonical target transitions remain width one; independent advisory proposals do not change target work. The mixed-width arm commits a common verified prefix plus one target-selected token and crops all rows together. This experimental boundary requires equal unpadded prompt lengths, fixed membership, fixed budget, and disabled EOS.

[State and correctness contract](../research/phase10/phase10-5-batched-correctness.md) · [Protocol](../research/phase10/phase10-5-protocol.md)

## Final research record

[Research index](../research/README.md) | [Final synthesis and evidence](../research/publication/README.md) | [Clean-source audit](../research/final-reproducibility-audit.md)
