# Retrieval provenance and leakage controls

The input is UTF-8 JSON and contains a corpus kind and source records.

```json
{
  "kind": "synthetic",
  "documents": [
    {
      "id": "build-001",
      "source": "independently authored fixture",
      "revision": "v1",
      "license": "CC0-1.0",
      "split": "build",
      "text": "A telescope records light from distant objects."
    }
  ]
}
```

External corpora require explicit build, validation and test records. Only build text contributes token IDs to the index. IDs must be unique. Exact text hashes deduplicate build records and exclude shared held-out text. Normalized word-trigram Jaccard similarity at or above 0.8 excludes near duplicates with either held-out split. The manifest retains hashes, provenance, partition, exclusions and indexed document boundaries without retaining raw held-out text. Candidate diagnostics identify their source and token offset.

This lexical screen misses short paraphrases and related material with little shared text. External evaluations must supply evaluation prompts, references, solutions and known derivatives in appropriate held-out records. Source licenses and source revisions are declarations from the input author. The loader cannot independently establish their accuracy. Freeze the corpus and prompts before measuring and keep raw corpus text, generated outputs and index bytes out of Git.

Phase 5 uses hand-authored synthetic records in the benchmark module with named validation and test prompt records. No evaluated target outputs are supplied as build material. Repetition, code and shared suffixes are deliberate positive controls, and the forced miss prevents any eligible suffix lookup. These fixtures characterize behavior on known histories. They provide no estimate of real-domain leakage, corpus coverage or corpus-scale productivity. External and prompt-only retrieval are deferred.
