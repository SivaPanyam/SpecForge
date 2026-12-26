"""Frozen Phase 10.5 run matrix shared with the offline evidence exporter."""

from pathlib import Path

ROOT = Path("experiments/phase10/cache-dominated-parity-v1")
METHODS = ("cached", "canonical", "mixed")


def select_cells():
    for n in (128,358,384):
        yield "tier-a",0,32,n,8,0
    for n in (128,256,358,364,365,384):
        for cohort in range(2):
            for rep in range(3):
                yield "primary",cohort,32,n,16,rep
    for n in (128,384):
        for budget in (32,64):
            yield "extended",0,32,n,budget,0
    for batch in (8,16,24):
        yield "batch-control",0,batch,384,16,0
    for cohort in range(2):
        for n in (128,364,365,384):
            yield "diagnostic",cohort,32,n,16,0
