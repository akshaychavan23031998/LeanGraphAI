"""Support python -m leangraph_ai.cli as well as the console entry point."""
from multiprocessing import freeze_support

from .commands import main

if __name__ == '__main__':
    freeze_support()
    raise SystemExit(main())
