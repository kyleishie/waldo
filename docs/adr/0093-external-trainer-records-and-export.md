# ADR 0093: Keep external training in native lifecycle records

Status: accepted
- Implementation: planned; rebuild design gate precedes implementation.

## Context

A parallel external BOM hierarchy loses the lineage, training closure and
release checks that native models already carry. Opaque trainer weights also
cannot safely pass through WALDO's built-in architecture converters.

## Decision

- Extend the native schema-1 plan, run and model records. Preserve native
  `corpus_bom_sha256`/`corpus_bom`, `initialization`, `parent`, and
  `run_bom`/`bom_sha256` meanings. External facts have one typed owner;
  they do not create a second lifecycle or provenance hierarchy.
- External plan, model and run kinds are `waldo-external-model-plan`,
  `waldo-external-model` and `waldo-external-training-run`; model and run BOMs
  use `openwaldo-external-bom` with their native subjects. Readers dispatch
  before architecture decoding and hashing. Old readers must refuse these
  records; fixtures must prove refusal, including exported provenance reads.
- WALDO checks rooted paths, sizes and hashes, monotonic progress, finite
  metrics, consumption against sent tokens, exact held-out counts, and
  loss/bits-per-byte against NLL sums. It parses Safetensors headers and scans
  tensors for NaN/Inf. The consumption ledger lives outside trainer-writable
  HOME (L1). Promotion gates and best/final artifact selection are unchanged.
- Manifest `output: safetensors` is the default: weights and opaque JSON
  configuration, without a loader promise. `output: huggingface` additionally
  promises a causal-LM directory for an architecture Transformers knows.
- `model export --format waldo` uses ExportPackage for either output profile.
  Publication includes only verified Safetensors weights, JSON configuration
  and tokenizer assets, plus WALDO's provenance and release metadata; private
  checkpoint files never ship. Native exports keep their existing behavior.
- `--format huggingface` requires the huggingface output profile, copies
  verified files without tensor conversion, and writes the native schema-1
  model-release envelope, LINEAGE.json, provenance-*.json and TRAINING-CLOSURE.json.
  Attribution, EU-BOM and signing retain native semantics. No new format value.
- Reject auto_map, _attn_implementation_internal and remote-code hooks in
  configuration/tokenizer JSON (L4); loading must not require trust_remote_code.
  mlx, gguf and ollama exports refuse external models before conversion.

## Consequences

- Lineage, closure, pull checks and model gate share native traversal after
  external-aware decoding; opaque architecture validation needs explicit work.
- Checks detect faulty trainers, not malicious code running as the operator
  (L6). Hashes do not prove honest computation or create a process sandbox.
- Builds on [0084](0084-record-model-lineage.md), [0087](0087-import-exported-packages-from-a-directory.md),
  [0089](0089-publish-training-provenance-across-lineage.md), [0044](0044-verify-persisted-training-artifacts.md),
  [0075](0075-immutable-evaluation-and-contamination-gates.md) and [0079](0079-publish-best-heldout-checkpoint.md).
