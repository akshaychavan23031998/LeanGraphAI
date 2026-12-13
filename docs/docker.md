# Docker

LeanGraphAI publishes public container images for versioned releases.

Primary container registry:

```text
ghcr.io/akshaychavan23031998/leangraphai:<version>
```

Docker Hub mirror:

```text
akshay23031998/leangraphai:<version>
```

Current release:

```text
0.1.1
```

The container is intended for a single trusted local user. The API and compiled
web application are served by one Python process.

## Pull the public image

From GitHub Container Registry:

```powershell
docker pull ghcr.io/akshaychavan23031998/leangraphai:0.1.1
```

From Docker Hub:

```powershell
docker pull akshay23031998/leangraphai:0.1.1
```

The `latest` tag is also available:

```powershell
docker pull akshay23031998/leangraphai:latest
```

For reproducible usage, prefer an explicit version such as `0.1.1` instead of
`latest`.

## Run the public image

Run LeanGraphAI locally and expose the application only on the local machine:

```powershell
docker run --rm `
  --publish 127.0.0.1:8000:8000 `
  --volume leangraphai-data:/data `
  --volume leangraphai-model-cache:/cache `
  akshay23031998/leangraphai:0.1.1
```

Then open:

```text
http://127.0.0.1:8000/
```

The health endpoint is:

```text
http://127.0.0.1:8000/api/v1/health
```

You can use the equivalent GHCR image instead:

```powershell
docker run --rm `
  --publish 127.0.0.1:8000:8000 `
  --volume leangraphai-data:/data `
  --volume leangraphai-model-cache:/cache `
  ghcr.io/akshaychavan23031998/leangraphai:0.1.1
```

## Local image build

Developers can also build the image directly from the repository root:

```powershell
docker build --tag leangraphai:project15-local .
```

Run the locally built image:

```powershell
docker run --rm `
  --publish 127.0.0.1:8000:8000 `
  --volume leangraphai-data:/data `
  --volume leangraphai-model-cache:/cache `
  leangraphai:project15-local
```

## CLI and SDK

The container entrypoint dispatches CLI arguments while retaining the normal
LeanGraphAI package CLI.

For the public Docker Hub image:

```powershell
docker run --rm akshay23031998/leangraphai:0.1.1 --version
docker run --rm akshay23031998/leangraphai:0.1.1 --help
```

For GHCR:

```powershell
docker run --rm ghcr.io/akshaychavan23031998/leangraphai:0.1.1 --version
docker run --rm ghcr.io/akshaychavan23031998/leangraphai:0.1.1 --help
```

Expected version output:

```text
LeanGraphAI v0.1.1
```

The installed Python SDK is available to applications run inside the image.

The container does not automatically download embedding models. Provision the
required trusted model into `/cache` separately, or use a pre-populated cache.
Simple version and help commands do not initialize the application worker.

## Storage

LeanGraphAI uses two important container paths:

```text
/data
/cache
```

`/data` contains the application workspace and should normally use persistent
storage.

`/cache` contains model-related caches and should also be persisted when models
need to be reused across container restarts.

Example:

```powershell
docker run --rm `
  --publish 127.0.0.1:8000:8000 `
  --volume leangraphai-data:/data `
  --volume leangraphai-model-cache:/cache `
  akshay23031998/leangraphai:0.1.1
```

## Optional Ollama generation

Ollama is not bundled or started by the LeanGraphAI container.

Generation remains opt-in and, when configured, uses a separately managed
Ollama service. No Ollama credentials or model files are embedded in the
LeanGraphAI image.

The default Ollama endpoint remains:

```text
http://127.0.0.1:11434
```

When Docker Desktop needs to connect from the container to Ollama running on
the host machine, explicitly override the endpoint:

```powershell
docker run --rm `
  --env LEANGRAPH_OLLAMA_URL=http://host.docker.internal:11434 `
  --publish 127.0.0.1:8000:8000 `
  --volume leangraphai-data:/data `
  --volume leangraphai-model-cache:/cache `
  akshay23031998/leangraphai:0.1.1
```

The provider continues to enforce its existing local-endpoint validation.

## Networking and security model

The application binds to:

```text
0.0.0.0:8000
```

inside the container so Docker port publishing works correctly.

`0.0.0.0` is a bind address, not a browser URL.

For local use, open:

```text
http://127.0.0.1:8000/
```

or:

```text
http://localhost:8000/
```

The current application is designed as a single-user, trusted-local-process
application.

Publishing the container port does not make LeanGraphAI suitable for arbitrary
public or multi-user Internet deployment.

For local workstation use, publish the host side explicitly to `127.0.0.1` and
do not use host networking.

## Platform

The initial supported container target is:

```text
linux/amd64
```

Runtime certification is performed with Docker Engine.

The Docker builder explicitly selects the CPU-only Torch backend. This avoids
installing Linux CUDA and NVIDIA runtime packages that LeanGraphAI does not
require for its default CPU-first container deployment.

## Public registries

GitHub Container Registry package:

```text
https://github.com/akshaychavan23031998/LeanGraphAI/pkgs/container/leangraphai
```

GHCR image:

```text
ghcr.io/akshaychavan23031998/leangraphai:0.1.1
```

Docker Hub repository:

```text
https://hub.docker.com/r/akshay23031998/leangraphai
```

Docker Hub image:

```text
akshay23031998/leangraphai:0.1.1
```

Source repository:

```text
https://github.com/akshaychavan23031998/LeanGraphAI
```

Python package:

```text
https://pypi.org/project/leangraph-ai/
```

## Release security

The release pipeline scans the container for fixable Critical and High
vulnerabilities before publication.

For the `0.1.1` release, all currently fixable Critical and High findings were
remediated before publication.

Some vulnerabilities may still be reported in upstream operating-system
packages when no fixed package version is available. These remain visible to
security scanners and are not silently suppressed.

The GHCR publishing workflow also generates software supply-chain metadata,
including SBOM and provenance attestations.