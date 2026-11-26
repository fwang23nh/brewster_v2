"""Selectable forward-model backends.

Usage from retrieval code::

    from forward_model import backends
    fm = backends.backend_for(args_instance)      # cached per process
    result = fm.compute_spectrum(state, gnostics)

``backend_for`` picks the backend named by ``args_instance.backend``
(default ``"fortran"``; set it with ``ModelConfig(..., backend=...)``) and
builds it from the opacity tables in ``settings`` the first time it is
called in a process. Later calls reuse the same instance, so a GPU backend
only pays its set-up cost (copying tables to the device) once.

Backends other than ``fortran`` are imported only when requested, so their
dependencies (e.g. JAX) are optional.
"""

from __future__ import annotations

import importlib

import numpy as np

from .base import AtmosphereState, ForwardModelBackend, OpacityData, SpectrumResult

__all__ = [
    "AtmosphereState", "ForwardModelBackend", "OpacityData", "SpectrumResult",
    "available_backends", "get_backend_class", "create_backend",
    "backend_for", "opacity_data_from_args", "clear_cache", "DEFAULT_BACKEND",
]

DEFAULT_BACKEND = "fortran"

# name -> "module:Class", imported on first use
_REGISTRY = {
    "fortran": "forward_model.backends.fortran:FortranBackend",
}

# planned backends: name -> message shown if someone asks for them early
_PLANNED = {
    "jax": "The JAX (GPU) backend is not implemented yet (GPU workplan, Phase 2).",
}


def available_backends():
    """Names of the registered backends."""
    return tuple(_REGISTRY)


def get_backend_class(name):
    """Return the backend class registered under ``name``."""
    key = str(name).lower()
    if key not in _REGISTRY:
        if key in _PLANNED:
            raise NotImplementedError(_PLANNED[key])
        raise ValueError(f"unknown forward-model backend {name!r}; "
                         f"available: {', '.join(available_backends())}")
    module, cls = _REGISTRY[key].split(":")
    return getattr(importlib.import_module(module), cls)


def create_backend(name, data: OpacityData) -> ForwardModelBackend:
    """Construct a new backend instance (not cached)."""
    return get_backend_class(name)(data)


def opacity_data_from_args(args_instance, settings_module=None) -> OpacityData:
    """Collect the fixed grids and tables from ``args_instance`` and ``settings``."""
    if settings_module is None:
        import settings as settings_module
    s = settings_module
    return OpacityData(
        wavenum=args_instance.inwavenum,
        press=args_instance.press,
        linetemps=args_instance.inlinetemps,
        linelist=s.linelist,
        gasnames=args_instance.gasnames,
        molmass=args_instance.gasmass,
        cia=s.cia,
        ciatemps=args_instance.ciatemps,
        # cloud-free runs store empty arrays; give the backends valid shapes
        clouddata=(s.cloudata if np.ndim(s.cloudata) == 4 and np.size(s.cloudata)
                   else np.zeros((1, 3, 1, 1))),
        miewave=(args_instance.miewave if np.size(args_instance.miewave)
                 else np.zeros(1)),
        mierad=(args_instance.mierad if np.size(args_instance.mierad)
                else np.zeros(1)),
    )


# One cached backend per process. The cache key uses the identity of the
# arrays it was built from; the cached OpacityData keeps references to them,
# so those identities cannot be reused while the entry exists.
_CACHE = {"key": None, "backend": None}


def _cache_key(name, args_instance, s):
    return (str(name).lower(), id(s.linelist), id(s.cia), id(s.cloudata),
            id(args_instance.inwavenum), id(args_instance.press),
            id(args_instance.inlinetemps), id(args_instance.ciatemps),
            id(args_instance.miewave), id(args_instance.mierad),
            id(args_instance.gasnames), id(args_instance.gasmass))


def backend_for(args_instance, settings_module=None) -> ForwardModelBackend:
    """Return the (cached) backend for this run's configuration and tables."""
    if settings_module is None:
        import settings as settings_module
    name = getattr(args_instance, "backend", None) or DEFAULT_BACKEND
    key = _cache_key(name, args_instance, settings_module)
    if _CACHE["key"] != key:
        _CACHE["backend"] = None            # release the old one first
        _CACHE["key"] = None
        backend = create_backend(name, opacity_data_from_args(args_instance, settings_module))
        _CACHE.update(key=key, backend=backend)
    return _CACHE["backend"]


def clear_cache():
    """Drop the cached backend (e.g. after replacing the opacity tables)."""
    _CACHE.update(key=None, backend=None)
