"""JAX backend: the forward model on GPU (or CPU) via JAX.

Two-stream radiative transfer only; ``use_disort=1`` raises an error.

Design
------
* At construction the large tables are split into wavenumber chunks and
  copied to the device once, chunk by chunk (so the host never holds a second
  full copy). Each line-list chunk is laid out ``(npress, ntemps, ngas, C)``
  so a layer/temperature bracket is one contiguous gather.
* Per call, the small per-layer quantities (and the cloud opacities on the
  Mie grid) are computed on the host by ``jax_prep``, which mirrors the
  Fortran including its single-precision steps.
* The wavenumber-dependent work runs chunk by chunk
  (``jax_kernels.chunk_spectrum``, compiled once for the chunk shape), so the
  working memory is set by the chunk size, not by the full grid. Chunks are
  dispatched asynchronously, so the device stays busy.

64-bit mode is switched on when this module is imported, as the radiative
transfer needs double precision.
"""

from __future__ import annotations

import os
from functools import partial

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from . import h2minus, jax_kernels, jax_prep   # noqa: E402
from .base import AtmosphereState, ForwardModelBackend, OpacityData, SpectrumResult  # noqa: E402

def default_chunk_size(device=None):
    """Wavenumber points per chunk: $BREWSTER_JAX_CHUNK, else by platform.

    Small chunks stay in CPU cache; GPUs want larger ones to fill the device.
    Tune on the target hardware (benchmarks/profile_backends.py).
    """
    env = os.environ.get("BREWSTER_JAX_CHUNK")
    if env:
        return int(env)
    platform = (device.platform if device is not None else jax.default_backend())
    return 1024 if platform == "cpu" else 8192


def _pad(a, C):
    """Pad the last axis to length C by repeating the last value."""
    n = a.shape[-1]
    if n == C:
        return a
    return np.concatenate([a, np.repeat(a[..., -1:], C - n, axis=-1)], axis=-1)


@partial(jax.jit, static_argnames=("gnostics", "diag", "do_bff"))
def _run_chunk(chunk, h2m, p, gnostics, diag, do_bff):
    wn, LL, CIA, rb1, rb2, rbf = chunk
    return jax_kernels.chunk_spectrum(wn, LL, CIA, rb1, rb2, rbf, p, h2m,
                                      gnostics, diag, do_bff)


class JaxBackend(ForwardModelBackend):
    """Forward model in JAX. See module docstring."""

    name = "jax"

    def __init__(self, data: OpacityData, chunk_size: int | None = None,
                 device=None):
        super().__init__(data)
        nwave = data.nwave
        C = int(chunk_size or default_chunk_size(device))
        C = max(1, min(C, nwave))
        nchunk = -(-nwave // C)
        self.chunk_size, self.nchunk = C, nchunk
        self.device = device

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
        self._chunks = []
        for k in range(nchunk):
            sl = slice(k * C, min((k + 1) * C, nwave))
            LLk = _pad(np.asarray(ll[:, :, :, sl], dtype=np.float32), C)
            LLk = np.ascontiguousarray(LLk.transpose(1, 2, 0, 3))
            self._chunks.append(tuple(put(x) for x in (
                _pad(wn[sl], C), LLk,
                _pad(np.asarray(cia[:, :, sl], dtype=np.float32), C),
                _pad(rb1[sl], C), _pad(rb2[sl], C), _pad(rbf[sl], C))))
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
        outs = [_run_chunk(ch, self._h2m, p, gnostics, diag, do_bff)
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
