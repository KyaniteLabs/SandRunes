"""Zero-dependency Python SDK for SandRunes local & mesh inference servers."""

from .client import SandRunesClient, SandRunesError

__all__ = ["SandRunesClient", "SandRunesError"]
__version__ = "1.0.0"
