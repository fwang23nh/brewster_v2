"""JAX backend: the forward model on GPU (or CPU) via JAX.

Two-stream radiative transfer only; ``use_disort=1`` raises an error.

Design
------
* At construction the large tables are split into wavenumber chunks and
  copied to the device once. Each chunk of the (Fortran-ordered) line list is
  a contiguous block of host memory, so it is copied as is and reordered on
  the device to ``(npress, ntemps, ngas, C)``, which makes a layer/temperature
  bracket one contiguous gather. The host never makes a reordered copy.
* Chunks are balanced: the grid is split into the fewest chunks no larger than
  the target size, all of (nearly) equal length, so padding is minimal.
* Per call, the small per-layer quantities (and the cloud opacities on the
  Mie grid) are computed on the host by ``jax_prep``, which mirrors the
  Fortran including its single-precision steps.
* The wavenumber-dependent work runs chunk by chunk
  (``jax_kernels.chunk_spectrum``, compiled once for the chunk shape), so the
  working memory is set by the chunk size, not by the full grid. Chunks are
  dispatched asynchronously, so the device stays busy.
* The two-stream RT, most of the device time at high resolution, runs on a
  GPU as one Pallas kernel (``jax_rt_pallas``) that walks the layers per
  wavenumber; elsewhere, or if that kernel fails its start-up check, as the
  XLA version in ``jax_kernels``. ``rt=`` or ``$BREWSTER_JAX_RT`` override
  ("xla", "pallas", "pallas_interpret").

64-bit mode is switched on when this module is imported, as the radiative
transfer needs double precision.
"""

from __future__ import annotations

import os
import warnings
from functools import partial

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from . import h2minus, jax_kernels, jax_prep   # noqa: E402
from .base import AtmosphereState, ForwardModelBackend, OpacityData, SpectrumResult  # noqa: E402

def default_chunk_size(device=None):
    """Target (maximum) wavenumber points per chunk.

    ``$BREWSTER_JAX_CHUNK`` if set (0 = whole grid in one chunk), otherwise
    by platform: small chunks stay in CPU cache, while GPUs want as many
    wavelengths in flight as possible. On an A100 80 GB at R100k (179k
    points, 10 gases) time per call kept falling up to 65536, the largest
    size tried (benchmarks/profile_backends.py).
    """
    env = os.environ.get("BREWSTER_JAX_CHUNK")
    if env is not None and env.strip() != "":
        return int(env)
    platform = (device.platform if device is not None else jax.default_backend())
    return 1024 if platform == "cpu" else 65536


def chunk_layout(nwave, target):
    """(chunk length, number of chunks): fewest chunks no longer than target,
    of equal length, so at most nchunk-1 padding points. target <= 0 or
    >= nwave gives a single chunk."""
    if target is None or target <= 0 or target >= nwave:
        return nwave, 1
    nchunk = -(-nwave // target)
    return -(-nwave // nchunk), nchunk


def _pad(a, C):
    """Pad the last axis to length C by repeating the last value."""
    n = a.shape[-1]
    if n == C:
        return a
    return np.concatenate([a, np.repeat(a[..., -1:], C - n, axis=-1)], axis=-1)


@partial(jax.jit, static_argnames=("perm", "C"))
def _reorder_pad(x, perm, C):
    """Transpose a chunk on the device, then pad its last axis to C."""
    x = jnp.transpose(x, perm)
    pad = C - x.shape[-1]
    if pad:
        x = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)], mode="edge")
    return x


@partial(jax.jit, static_argnames=("gnostics", "diag", "do_bff", "rt", "unroll"))
def _run_chunk(chunk, h2m, p, gnostics, diag, do_bff, rt, unroll):
    # unroll (= jax_kernels.SCAN_UNROLL, read while tracing) is a static
    # argument only so that changing it compiles a new version
    wn, LL, CIA, rb1, rb2, rbf = chunk
    return jax_kernels.chunk_spectrum(wn, LL, CIA, rb1, rb2, rbf, p, h2m,
                                      gnostics, diag, do_bff, rt)


RT_CHOICES = ("auto", "xla", "pallas", "pallas_interpret")


def _pallas_rt_works(device):
    """Compile the Pallas RT kernel on ``device`` and check it against the
    XLA version on a small, realistic column set. Returns (ok, message)."""
    try:
        from . import jax_rt_pallas
        rng = np.random.default_rng(0)
        nl, C = 24, 300
        wn = np.linspace(500.0, 10000.0, C)
        lt = np.linspace(300.0, 3500.0, nl + 1)
        dtau = 10.0 ** np.linspace(-4, 0.5, nl)[:, None] * (1 + rng.random((nl, C)))
        w0 = rng.uniform(0.0, 0.9, (nl, C))
        cb = rng.uniform(0.0, 0.8, (nl, C))
        args = [jax.device_put(np.asarray(x), device) for x in (wn, lt, dtau, w0, cb)]
        ref = np.asarray(jax_kernels.two_stream_upflux(*args))
        out = np.asarray(jax_rt_pallas.two_stream_upflux(*args))
        err = float(np.max(np.abs(out / ref - 1)))
        if not np.isfinite(err) or err > 1e-9:
            return False, f"disagrees with the XLA RT (max rel diff {err:.1e})"
        return True, f"max rel diff vs XLA RT {err:.1e}"
    except Exception as exc:                      # compile or runtime failure
        return False, f"{type(exc).__name__}: {exc}"


def choose_rt(device=None, rt=None):
    """Which two-stream solver to use: ``rt`` if given, else $BREWSTER_JAX_RT,
    else "auto" = the Pallas kernel on a GPU if it compiles and agrees with
    the XLA version (checked once), otherwise XLA."""
    rt = rt or os.environ.get("BREWSTER_JAX_RT", "").strip() or "auto"
    if rt not in RT_CHOICES:
        raise ValueError(f"unknown RT solver {rt!r}; choose from {RT_CHOICES}")
    if rt != "auto":
        return rt
    platform = (device.platform if device is not None else jax.default_backend())
    if platform != "gpu":
        return "xla"
    key = device if device is not None else jax.devices()[0]
    if key not in _PALLAS_CHECKED:
        ok, msg = _pallas_rt_works(device)
        _PALLAS_CHECKED[key] = ok
        if not ok:
            warnings.warn("Pallas two-stream kernel unavailable, using the XLA "
                          f"version: {msg}")
    return "pallas" if _PALLAS_CHECKED[key] else "xla"


_PALLAS_CHECKED = {}


class JaxBackend(ForwardModelBackend):
    """Forward model in JAX. See module docstring."""

    name = "jax"

    def __init__(self, data: OpacityData, chunk_size: int | None = None,
                 device=None, rt: str | None = None):
        super().__init__(data)
        nwave = data.nwave
        target = default_chunk_size(device) if chunk_size is None else int(chunk_size)
        C, nchunk = chunk_layout(nwave, target)
        self.chunk_size, self.nchunk = C, nchunk
        self.device = device
        self.rt = choose_rt(device, rt)

        wn = np.asarray(data.wavenum, dtype=np.float64)
        ll = np.asarray(data.linelist)          # (ngas, npress, ntemps, nwave)
        cia = np.asarray(data.cia)              # (4, nciatemps, nwave)
        mw = np.asarray(data.miewave, dtype=np.float64)
        if mw.size > 1:
            rb1, rb2, rbf = jax_prep.mie_rebin_indices(mw, wn)
        else:                                   # no Mie grid (cloud-free run)
            rb1 = rb2 = np.zeros(nwave, dtype=np.int32)
            rbf = np.zeros(nwave)
        put = partial(jax.device_put, device=device)

        def to_device(block, perm):
            # A wavenumber slice of a Fortran-ordered array is contiguous;
            # its transpose is then a C-contiguous view, copied as is.
            block = np.asarray(block, dtype=np.float32)
            return _reorder_pad(put(block.T), perm, C)

        self._chunks = []
        for k in range(nchunk):
            sl = slice(k * C, min((k + 1) * C, nwave))
            # ll[..., sl].T is (n, ntemps, npress, ngas) -> (npress, ntemps, ngas, C)
            LLk = to_device(ll[:, :, :, sl], (2, 1, 3, 0))
            # cia[..., sl].T is (n, nciatemps, 4) -> (4, nciatemps, C)
            CIAk = to_device(cia[:, :, sl], (2, 1, 0))
            self._chunks.append((put(_pad(wn[sl], C)), LLk, CIAk,
                                 put(_pad(rb1[sl], C)), put(_pad(rb2[sl], C)),
                                 put(_pad(rbf[sl], C))))
        self._h2m = tuple(put(jnp.asarray(t)) for t in h2minus.table())

    # ------------------------------------------------------------------
    def _prepare(self, state: AtmosphereState):
        d = self.data
        if int(state.use_disort) == 1:
            raise NotImplementedError(
                "The JAX backend supports the two-stream solver only "
                "(use_disort=0); use the fortran backend for DISORT.")
        cover = np.atleast_1d(np.asarray(state.pcover, dtype=np.float32))
        if abs(1.0 - float(np.sum(cover))) > 0.001:
            raise ValueError("Patch coverage doesn't sum to unity.")
        lay = jax_prep.layers(d.press, state.temp, state.logg, state.logVMR,
                              d.molmass, d.gasnames, state.bff, int(state.do_bff))
        la, lb, lc, lfac, colfac = jax_prep.line_brackets(d.linetemps, lay)
        ct1, ct2, cfac, camp = jax_prep.cia_brackets(d.ciatemps, lay)
        has_ch4 = lay.ch4index >= 0
        vmr_ch4 = lay.vmr[lay.ch4index] if has_ch4 else np.zeros_like(lay.temp)
        cold = lay.ndens * lay.dz * jax_prep.E4_SINGLE
        ext, scat, cqs, cloudy = jax_prep.cloud_opacity_on_mie_grid(
            state.cloudprof, state.cloudrad, state.cloudsig, state.cloudmap,
            state.cloud_opaname, state.cloudsize, d.clouddata, d.miewave, d.mierad)
        p = dict(
            temp=lay.temp, press=lay.press, level_temp=lay.level_temp,
            p_top=lay.p_top, dp=lay.dp, fH2=lay.fH2, fHe=lay.fHe, fH=lay.fH,
            fe=lay.fe, fHmin=lay.fHmin, la=la, lb=lb, lc=lc, lfac=lfac,
            colfac=colfac, ct1=ct1, ct2=ct2, cfac=cfac, camp=camp,
            vmr_ch4=vmr_ch4, has_ch4=np.bool_(has_ch4), cold=cold,
            gasss=np.stack([lay.fH2, lay.fHe, vmr_ch4]),
            ng=np.int32(3 if has_ch4 else 2),
            mie_ext=ext, mie_scat=scat, mie_cqs=cqs, cloudy=cloudy,
            cover=cover.astype(np.float64),
            R2D2=np.float64(np.float32(state.R2D2)),
        )
        return jax.device_put(p, self.device), lay, int(state.do_bff) == 1

    def _run(self, p, gnostics, diag, do_bff):
        """Run every chunk; return {name: array} joined along wavenumber."""
        outs = [_run_chunk(ch, self._h2m, p, gnostics, diag, do_bff,
                           self.rt, jax_kernels.SCAN_UNROLL)
                for ch in self._chunks]
        nwave = self.data.nwave
        # wavenumber axis of each output (chunk-level shapes, see jax_kernels)
        axis = dict(flux=0, cloud_phot_press=1, other_phot_press=1, cfunc=1,
                    lines=1, cia=1, rayleigh=1, hmbff=1,
                    cloud_ext=2, cloud_scat=2, cloud_gg=2)
        res = {}
        for key in outs[0]:
            a = np.concatenate([np.asarray(o[key]) for o in outs], axis=axis[key])
            res[key] = np.take(a, np.arange(nwave), axis=axis[key])
        return res

    def compute_spectrum(self, state: AtmosphereState,
                         gnostics: int = 0) -> SpectrumResult:
        p, _, do_bff = self._prepare(state)
        out = self._run(p, bool(gnostics), False, do_bff)
        wavelength = 1.0e4 / np.asarray(self.data.wavenum, dtype=np.float64)
        if not gnostics:
            z = np.zeros((1, 1))
            return SpectrumResult(wavelength, out["flux"], z, z.copy(), None)
        return SpectrumResult(wavelength, out["flux"], out["cloud_phot_press"],
                              out["other_phot_press"], out["cfunc"])

    def compute_intermediates(self, state: AtmosphereState):
        """Per-stage opacities, for validation against ``marv_diag``.

        Returns (nlayers, nwave) arrays lines, cia, rayleigh, hmbff and
        (npatch, nlayers, nwave) cloud_ext, cloud_scat, cloud_gg, plus the
        host-side per-layer quantities under "layers".
        """
        p, lay, do_bff = self._prepare(state)
        res = self._run(p, False, True, do_bff)
        res["layers"] = lay
        return res
