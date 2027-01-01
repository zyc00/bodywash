"""BodyWash: Signed Cross-Gram Spectral Optimization for Conflicting Gradient Streams.

Backends are imported lazily so the package works in PyTorch-only, JAX-only,
or dual-framework environments:

- PyTorch: ``from bodywash import BodyWash`` or ``from bodywash.torch_optim import BodyWash``
- JAX / Optax: ``from bodywash import bodywash`` or ``from bodywash.jax_optim import bodywash``
"""

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BodyWash",
    "bodywash",
    "bodywash_matrix_update_torch",
    "bodywash_matrix_update_jax",
]


def __getattr__(name: str) -> Any:
    if name == "BodyWash":
        return import_module("bodywash.torch_optim").BodyWash
    if name == "bodywash_matrix_update_torch":
        return import_module("bodywash.torch_optim").bodywash_matrix_update
    if name == "bodywash":
        return import_module("bodywash.jax_optim").bodywash
    if name == "bodywash_matrix_update_jax":
        return import_module("bodywash.jax_optim").bodywash_matrix_update
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
