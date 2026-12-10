# Security policy

LeanGraphAI 0.1.0 is experimental, designed for a single trusted local user, not public network exposure. No support SLA or comprehensive security audit is promised. Report suspected vulnerabilities privately to the maintainer via GitHub private vulnerability reporting if enabled. If unavailable, open a nonsensitive issue requesting a private contact channel; do not post exploit details, credentials, private documents or workspaces publicly. Include affected version, impact and minimal synthetic reproduction. Do not test against other users or services without permission. Known AI quality limitations are documented separately in `docs/project_13_consumer_findings.md`.

## ChromaDB dependency status

The pinned ChromaDB 1.5.9 is reported affected by PYSEC-2026-311, PYSEC-2026-3814, PYSEC-2026-3815 and PYSEC-2026-3813. LeanGraphAI uses embedded Rust bindings and precomputed embeddings; running a Chroma HTTP server, sharing workspaces between mutually untrusted users, or importing untrusted database directories is outside the supported security boundary. The configuration hardening is not an upstream fix or a completed non-applicability determination. Publication remains blocked pending review. Do not expose Chroma services or treat local files/model caches as trusted if supplied by an untrusted party.

## Release acceptance

The current locked `chromadb==1.5.9` has four unresolved advisories: PYSEC-2026-311/CVE-2026-45829/GHSA-f4j7-r4q5-qw2c (critical), PYSEC-2026-3814/CVE-2026-45833/GHSA-36p7-vc44-83pf (critical), PYSEC-2026-3815/CVE-2026-45831/GHSA-xph7-9rjv-w5fr (high), and PYSEC-2026-3813/CVE-2026-45830/GHSA-2wm9-hf6c-p5cr (high). The current audit reports no fixed versions. LeanGraphAI has not fixed these vulnerabilities. The supported embedded local Rust path and workspace validation reduce exposure but do not prove universal non-applicability, persisted-database safety, ownership or race-freedom.

Any temporary risk acceptance requires independent security-owner approval, preserved raw audit evidence, exact package/version/advisory matching, an expiration no later than 2027-01-10, and reassessment on dependency, interface, deployment or threat-boundary changes. No exception is approved.

See `docs/project14_vex_draft.json`. All four findings remain under investigation. No exception is approved. Do not import database directories from untrusted sources, including redirected or shared storage; workspace ownership is a trust prerequisite, not a sandbox. The publishing audit remains fail-closed. Recheck advisory applicability before release and whenever dependency versions or supported interfaces change.
