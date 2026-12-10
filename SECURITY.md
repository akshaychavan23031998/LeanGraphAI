# Security policy

LeanGraphAI 0.1.0 is experimental, designed for a single trusted local user, not public network exposure. No support SLA or comprehensive security audit is promised. Report suspected vulnerabilities privately to the maintainer via GitHub private vulnerability reporting if enabled. If unavailable, open a nonsensitive issue requesting a private contact channel; do not post exploit details, credentials, private documents or workspaces publicly. Include affected version, impact and minimal synthetic reproduction. Do not test against other users or services without permission. Known AI quality limitations are documented separately in `docs/project_13_consumer_findings.md`.

## ChromaDB dependency status

The pinned ChromaDB 1.5.9 is reported affected by PYSEC-2026-311, PYSEC-2026-3814, PYSEC-2026-3815 and PYSEC-2026-3813. LeanGraphAI uses embedded Rust bindings and precomputed embeddings; running a Chroma HTTP server, sharing workspaces between mutually untrusted users, or importing untrusted database directories is outside the supported security boundary. The configuration hardening is not an upstream fix or a completed non-applicability determination. Publication remains blocked pending review. Do not expose Chroma services or treat local files/model caches as trusted if supplied by an untrusted party.

## Release acceptance

See `docs/project14_vex_draft.json`. All four findings remain under investigation. No exception is approved. Do not import database directories from untrusted sources, including redirected or shared storage; workspace ownership is a trust prerequisite, not a sandbox. The publishing audit remains fail-closed. Recheck advisory applicability before release and whenever dependency versions or supported interfaces change.
