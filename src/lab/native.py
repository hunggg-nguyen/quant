"""Native C++ kernel bridge with numpy fallback.

Set LAB_NATIVE=0 to force the numpy path everywhere (useful for testing).
"""
from __future__ import annotations

import os
from typing import Any

HAVE_NATIVE = False
_core: Any = None

if os.environ.get("LAB_NATIVE", "1") != "0":
    try:
        from lab import _core
        HAVE_NATIVE = True
    except ImportError:
        pass


def set_threads(n: int) -> None:
    """Set thread count for native kernels (call with n=1 in ProcessPool workers)."""
    if HAVE_NATIVE and _core is not None:
        _core.set_num_threads(n)


def get_threads() -> int:
    if HAVE_NATIVE and _core is not None:
        return int(_core.get_num_threads())
    return 1
