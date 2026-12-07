# Exact identity and alias resolution (8.5.2)

`ExactEntityResolver.resolve(ResolutionRequest(...))` is read-only. The caller
provides the complete eligible same-namespace, same-type candidate set; graph
lookups must include all canonical and alias matches, not only the top result.

- Normalize case and whitespace using the existing graph normalization.
- Prefer `exact` over `alias` **only for the same identity**.
- Return `matched` for one eligible identity, `ambiguous` for multiple identities,
  and `unresolved` for none. An exact match does not beat a distinct alias match.
- Match a pre-registered alias only when aliases are enabled. Never create an
  alias automatically from a similarity score or definite noun phrase.
- Namespace and entity-type isolation, source identity, candidate count, alias
  count and total candidate name characters are validated by `ResolutionRequest`.

A matching name establishes identity only within the caller's declared namespace
and identity policy. Homonyms absent from the candidate inventory cannot be
recognized by this rule. Alias trust and completeness are caller responsibilities.

Run `uv run --offline python examples/25_exact_entity_resolution.py` and
`uv run --offline python benchmarks/benchmark_exact_resolution.py`.
The benchmark includes a 64-candidate lexical workload; measured latency excludes
candidate lookup and request construction.
