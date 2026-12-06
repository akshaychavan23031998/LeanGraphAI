"""LeanGraphAI: resource-efficient document intelligence."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("leangraph-ai")
except PackageNotFoundError:
    __version__ = "0.1.0"


def main() -> None:
    """Entry point for the LeanGraphAI CLI."""

    print(f"LeanGraphAI v{__version__}")
    print("Less compute. Connected knowledge.")


__all__ = ["__version__", "main"]