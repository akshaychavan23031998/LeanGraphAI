# Docker

LeanGraphAI's planned public container image is
`ghcr.io/akshaychavan23031998/leangraphai:<version>`. It is not published by
this development batch. The image is intended for a single trusted local user,
with the API and the compiled web application served by one Python process.

## Local image

Build from the repository root:

```powershell
docker build --tag leangraphai:project15-local .
```

The default command starts the API on port 8000 inside the container. Bind the
host side explicitly for local-only use:

```powershell
docker run --rm `
  --publish 127.0.0.1:8000:8000 `
  --volume leangraphai-data:/data `
  --volume leangraphai-model-cache:/cache `
  leangraphai:project15-local
```

The health endpoint is `http://127.0.0.1:8000/api/v1/health`, and the web UI is
at `http://127.0.0.1:8000/` when the frontend was included in the image.

## CLI and SDK

The entrypoint dispatches CLI arguments while retaining the normal package CLI:

```powershell
docker run --rm leangraphai:project15-local --version
docker run --rm leangraphai:project15-local --help
```

The installed Python SDK is available to applications run in the image. The
container does not automatically download embedding models. Provision the
required trusted model into `/cache` separately, or use a pre-populated cache.
Simple version/help commands do not initialize the application worker.

## Storage and optional generation

`/data` contains the application workspace and should be a persistent volume.
`/cache` is a persistent model-cache volume. Ollama is not bundled or started;
generation remains opt-in and, if configured, uses a separately managed local
Ollama service. No credentials are placed in the image.

The container binds `0.0.0.0` internally so Docker port publishing works. This
does not make the application suitable for public or multi-user deployment.
Publish to `127.0.0.1` for a local workstation and do not use host networking.
The application remains a single-user, trusted-local-process design.

The initial supported target is Linux `amd64`. Runtime certification must be
performed with Docker Engine; a Docker client alone is insufficient.

The Docker builder selects UV's official CPU Torch backend explicitly. The
public Python lock and package dependency contract remain unchanged, while the
CPU-first container avoids installing Linux CUDA/NVIDIA runtime packages that
the application does not use.

To use an external Ollama service from Docker, explicitly set the endpoint
override. Docker Desktop provides `host.docker.internal` for a host service:

```powershell
docker run --rm `
  --env LEANGRAPH_OLLAMA_URL=http://host.docker.internal:11434 `
  --publish 127.0.0.1:8000:8000 `
  --volume leangraphai-data:/data `
  --volume leangraphai-model-cache:/cache `
  leangraphai:project15-local
```

The default remains `http://127.0.0.1:11434`, generation remains opt-in, and
the provider continues to enforce its existing local-endpoint validation.
