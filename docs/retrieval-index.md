# Token suffix index

SpecForge sorts token offsets by their next bounded sequence of IDs. Each sort key ends at its source document boundary. The index stores the original IDs and sorted offsets in two little-endian uint32 arrays. Given committed history, it tries suffixes from longest to shortest and uses two binary bounds over exact token tuples. It skips occurrences with no continuation. A shorter suffix is eligible when the longest one yields no usable occurrence within the configured scan bound.

A lookup scans at most 256 occurrences per suffix by default. It counts equal continuations, then ranks by descending count, descending length and ascending token tuple. Individual proposals carry the source ID and document-relative continuation position for each counted occurrence. Lookup can return a miss or timeout. The timed scan discards partial results on a timeout.

The build cost is O(n m log n) in the worst case for n indexed tokens and maximum key length m. Queries try at most m suffixes and spend O(m² log n) comparing keys in the worst case, plus bounded continuation extraction and ranking. Arrays cost about eight bytes per indexed token. Provenance, document boundaries, tokenizer work, sorting, and serialization add to that payload. The configured limit guards conservative Python workspace estimates. Python allocation tracing and process memory in the benchmark measure different quantities and include different allocation domains.

The versioned file contains a magic header, canonical manifest, arrays and a SHA-256 integrity checksum. Loading checks dimensions, coverage, offset ordering and document bounds. The checksum detects accidental corruption. Deployments that accept files from a third party need an independent authenticity mechanism. The index revision and fingerprint cover the tokenizer backend, vocabulary, normalizer, added tokens and special-token policy, together with the model output width. A local directory's supplied revision identifies its intended provenance. The benchmark separately verifies pretrained weight checksums.

```powershell
$target = 'models/tokenizers/SmolLM2-360M'
$revision = 'f8027fd0eaeea54caa13c31d31b9fdc459c38b49'
python -m specforge index build --model $target --revision $revision --offline --input data/corpus.json --output data/corpus.sfi
python -m specforge index inspect --path data/corpus.sfi
```

See the [provenance policy](retrieval-provenance.md) for the JSON format.
