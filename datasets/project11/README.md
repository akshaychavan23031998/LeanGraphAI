# Evaluation datasets (Project 11)

All documents and tasks in these fixtures are fictional/synthetic educational
examples. The Cedar PDFs were supplied by the project owner. They are **not**
redistributed in this patch; copy the original six into `data/uploads` as
before. Their actual SHA256 hashes and page counts are encoded in the Cedar
manifests. Iris PDFs are newly generated public synthetic test fixtures, not
private documents and not a copy of real third-party content.

| JSON file | Split | Purpose |
|---|---|---|
| cedar_development.json | development | Existing 23 Project 8 cases, with independently written page annotations |
| cedar_new_questions.json | new_questions | 12 questions distinct from that 23-question suite, on the same Cedar documents |
| iris_transfer.json | synthetic_transfer | 13 questions on 3 new PDFs, without the Cedar entity vocabulary |
| cedar_tools_agents.json | development | 8 direct tool cases and 6 agent cases |
| optional_models.json | synthetic_transfer | 7 public short tasks for explicit local model evaluation |

Every dataset uses schema version 1. Each case has an opaque identifier,
`target` (rag/tool/agent/proposal/generation), `kind` (answer/retrieval/status),
and `task`. Answer cases contain acceptable exact scalar values in `expected`.
Document cases can annotate relevant PDF pages and require citations. Status
cases explicitly list acceptable statuses. Tool/agent cases can require the
expected final tool and bound attempted calls. See the evaluation documentation
for the precise scoring definitions.

Cedar factual references were read from the six original uploaded manuals;
Iris references were written from the new fictional text. Relevant-page sets
are deliberately non-exhaustive. A multi-hop answer can have multiple valid
proofs. The evaluator checks exact provenance and reference-page overlap, not
complete proof entailment. For ambiguous/insufficient questions, reference
statuses capture the fixture's supported-answer policy, not real-world absence.
New Cedar questions are not an independent holdout. Iris tests a novel corpus
but is still a synthetic fixture designed during development; do not use these
scores as a claim of production or independent real-world accuracy.

The `.gitignore` exceptions permit only the three exact synthetic Iris fixture
paths. Do not add your private PDFs, models, generated reports or database files.
