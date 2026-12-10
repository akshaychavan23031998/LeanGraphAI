# Model licenses and provisioning

LeanGraphAI does not distribute model weights. Its Apache-2.0 license does not grant rights to third-party models. Provision models separately from trusted sources, record their exact revision or digest, and check their own license and usage terms before use or redistribution. Local caches and workspace databases must be trusted. No implicit model downloads are intended.

| Model identifier | Evidence and terms | Artifact status |
|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0 | Separate cache; exact installed revision not verified in this review |
| qwen2.5-coder:1.5b | [Example Ollama artifact license](https://ollama.com/library/qwen2.5-coder%3A1.5b-instruct-q4_K_M/blobs/832dd9e00a68), Apache-2.0 for this variant | Optional; verify actual tag/digest |
| qwen2.5-coder:3b | [Example Ollama artifact](https://ollama.com/library/qwen2.5-coder%3A3b-instruct-q4_1), Qwen Research License Agreement | Optional; do not assume commercial permission; verify exact artifact |
| Other local/user-provided models | Their own terms | Not bundled or cleared by this project |

For Apache-2.0 model redistribution, preserve applicable license and notices and identify modifications. Other models may impose additional obligations or restrictions. For Ollama, inspect `ollama show MODEL --license` and record the installed digest; a model name alone is not evidence of terms. No model files were downloaded during this review.
