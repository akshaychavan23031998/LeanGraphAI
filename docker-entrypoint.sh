#!/bin/sh
set -eu

if [ "$#" -gt 0 ]; then
    case "$1" in
        --help|--version|help|version|init|status|documents|search|ask|graph|models|tools|agents|evaluate|doctor)
            exec leangraph-ai "$@"
            ;;
        python|python3|uvicorn|leangraph-ai)
            exec "$@"
            ;;
        *)
            exec leangraph-ai "$@"
            ;;
    esac
fi

exec python -m uvicorn apps.backend.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --no-access-log \
    --no-proxy-headers
