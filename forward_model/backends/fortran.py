"""Fortran backend: wraps the f2py ``forwardmodel.marv`` routine unchanged."""

from __future__ import annotations

import numpy as np

from .base import AtmosphereState, ForwardModelBackend, OpacityData, SpectrumResult


def _f(a, dtype):
    """Fortran-ordered array of the given dtype (no copy if already so)."""
    return np.asfortranarray(a, dtype=dtype)


class FortranBackend(ForwardModelBackend):
    """The reference CPU forward model (``forward_model/*.f90``)."""

    name = "fortran"

    def __init__(self, data: OpacityData):
        super().__init__(data)
        from forward_model.build import forwardmodel
        self._marv = forwardmodel.marv
        # marv needs these exact dtypes; converting once here means the large
        # tables are never copied per call (no-ops if already correct).
        self._tables = dict(
            linelist=_f(data.linelist, np.float32),
            cia=_f(data.cia, np.float32),
            clouddata=_f(data.clouddata, np.float64),
            linetemps=_f(data.linetemps, np.float32),
            ciatemps=_f(data.ciatemps, np.float32),
            wavenum=_f(data.wavenum, np.float64),
            press=_f(data.press, np.float32),
            miewave=_f(data.miewave, np.float64),
            mierad=_f(data.mierad, np.float64),
            molmass=_f(data.molmass, np.float32),
        )

    def compute_spectrum(self, state: AtmosphereState,
                         gnostics: int = 0) -> SpectrumResult:
        t = self._tables
        nwave, nlayers, npatch = self.data.nwave, self.data.nlayers, state.npatch

        out_spec = np.zeros((2, nwave), dtype=np.float64, order="F")
        if gnostics:
            clp = np.zeros((npatch, nwave), dtype=np.float64, order="F")
            olp = np.zeros((npatch, nwave), dtype=np.float64, order="F")
            cfunc = np.zeros((npatch, nwave, nlayers), dtype=np.float64, order="F")
        else:
            # marv fills these in place; tiny placeholders skip the work.
            clp = np.zeros((1, 1), dtype=np.float64, order="F")
            olp = np.zeros((1, 1), dtype=np.float64, order="F")
            cfunc = np.zeros((1, 1, 1), dtype=np.float64, order="F")

        self._marv(
            _f(state.temp, np.float64), state.logg, state.R2D2,
            self.data.gasnames, t["molmass"], _f(state.logVMR, np.float64),
            _f(np.atleast_1d(state.pcover), np.float32),
            _f(state.cloudmap, np.int32), state.cloud_opaname,
            _f(state.cloudsize, np.int32), t["clouddata"], t["miewave"],
            t["mierad"], _f(state.cloudrad, np.float64),
            _f(state.cloudsig, np.float64), _f(state.cloudprof, np.float64),
            t["linetemps"], t["press"], t["wavenum"], t["linelist"], t["cia"],
            t["ciatemps"], int(state.use_disort), int(gnostics),
            int(state.do_bff), _f(state.bff, np.float64),
            out_spec, clp, olp, cfunc)

        if gnostics:
            return SpectrumResult(out_spec[0], out_spec[1], clp, olp, cfunc)
        return SpectrumResult(out_spec[0], out_spec[1], clp, olp, None)
