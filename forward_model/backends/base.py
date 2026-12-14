"""Common interface for forward-model backends.

A backend turns an atmospheric state into an emergent spectrum. The work is
split in two:

* :class:`OpacityData` holds everything that is fixed for a retrieval: the
  wavenumber, pressure and temperature grids and the large opacity tables
  (line list, CIA, Mie coefficients). A backend receives it once, at
  construction, so it can do any expensive preparation there (for a GPU
  backend: reorder the tables and copy them to the device).
* :class:`AtmosphereState` holds what changes from one likelihood call to the
  next: the temperature profile, abundances, gravity, cloud profiles, etc.

``compute_spectrum`` returns a :class:`SpectrumResult` whose arrays follow the
conventions of the Fortran ``marv`` routine: everything is on the working
wavenumber grid in its native (ascending wavenumber) order.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True, eq=False)
class OpacityData:
    """Grids and opacity tables that are fixed for a retrieval.

    Attributes
    ----------
    wavenum : (nwave,) float64
        Working wavenumber grid in cm^-1, ascending.
    press : (nlayers,) float32
        Layer pressures in bar, top of atmosphere first. The line list is
        tabulated on this grid.
    linetemps : (ntemps,) float32
        Temperature grid of the line list (K).
    linelist : (ngas, nlayers, ntemps, nwave) float32
        log10 cross-sections (cm^2/molecule).
    gasnames : (ngas,) bytes
        Gas names, in line-list order.
    molmass : (ngas,) float32
        Molecular masses (amu).
    cia : (4, nciatemps, nwave) float32
        log10 CIA coefficients for H2-H2, H2-He, H2-H, H2-CH4.
    ciatemps : (nciatemps,) float32
        CIA temperature grid (K).
    clouddata : (ncloud, 3, nmiewave, nrad) float64
        Mie qscat, qext and g*qscat. A (1, 3, 1, 1) placeholder when there
        are no Mie clouds.
    miewave, mierad : float64
        Mie wavelength (cm, decreasing) and radius (cm) grids.
    """

    wavenum: np.ndarray
    press: np.ndarray
    linetemps: np.ndarray
    linelist: np.ndarray
    gasnames: np.ndarray
    molmass: np.ndarray
    cia: np.ndarray
    ciatemps: np.ndarray
    clouddata: np.ndarray
    miewave: np.ndarray
    mierad: np.ndarray

    @property
    def nwave(self) -> int:
        return int(np.size(self.wavenum))

    @property
    def nlayers(self) -> int:
        return int(np.size(self.press))

    @property
    def ngas(self) -> int:
        return int(np.size(self.gasnames))


@dataclass(eq=False)
class AtmosphereState:
    """Inputs that change from one forward-model call to the next.

    Attributes
    ----------
    temp : (nlayers,) float64
        Layer temperatures (K).
    logg : float
        log10 surface gravity (cgs).
    R2D2 : float
        (R/D)^2 flux scaling.
    logVMR : (ngas, nlayers) float64
        log10 volume mixing ratios.
    pcover : (npatch,) float32
        Patch covering fractions; must sum to one.
    cloudmap : (npatch, ncloud) int
        1 where a cloud is present in a patch.
    cloud_opaname : (ncloud,) bytes
        Cloud names; names containing 'grey' or 'power' use the power-law
        treatment rather than Mie coefficients.
    cloudsize : (ncloud,) int
        Size distribution: 2 log-normal, 1 Hansen, 0 none.
    cloudprof, cloudrad, cloudsig : (nlayers, ncloud) float64
        Per-layer cloud optical depth at 1 um, radius parameter and width.
    bff : (3 or 5, nlayers) float64
        log10 abundances of e-, H and H- (used when ``do_bff`` is 1), and
        optionally H2 and He. With 5 rows the five are scaled together to
        fill what the gases in ``logVMR`` leave; with 3, H2 and He are split
        0.84:0.16 from 1 - (gases + e- + H + H-).
    do_bff : int
        Include H- bound-free/free-free and H2- free-free opacity.
    use_disort : int
        1 for DISORT radiative transfer, 0 for the two-stream solver.
    """

    temp: np.ndarray
    logg: float
    R2D2: float
    logVMR: np.ndarray
    pcover: np.ndarray
    cloudmap: np.ndarray
    cloud_opaname: np.ndarray
    cloudsize: np.ndarray
    cloudprof: np.ndarray
    cloudrad: np.ndarray
    cloudsig: np.ndarray
    bff: np.ndarray
    do_bff: int = 0
    use_disort: int = 0

    @property
    def npatch(self) -> int:
        return int(np.shape(self.cloudmap)[0])


@dataclass(eq=False)
class SpectrumResult:
    """Forward-model output, on the working grid in ascending wavenumber.

    Attributes
    ----------
    wavelength : (nwave,) float64
        Wavelength in um (= 1e4 / wavenum, so descending).
    flux : (nwave,) float64
        Emergent flux density scaled by R2D2.
    cloud_phot_press, other_phot_press : (npatch, nwave) float64
        Pressure where cloud / non-cloud optical depth reaches 1.
    cfunc : (npatch, nwave, nlayers) float64 or None
        Contribution function.

    The three diagnostics are only computed when ``gnostics=1``. Otherwise
    ``cfunc`` is None and the two photosphere arrays are (1, 1) zero
    placeholders, as returned by ``test_module.modelspec`` historically.
    """

    wavelength: np.ndarray
    flux: np.ndarray
    cloud_phot_press: Optional[np.ndarray] = None
    other_phot_press: Optional[np.ndarray] = None
    cfunc: Optional[np.ndarray] = None


class ForwardModelBackend(abc.ABC):
    """Base class for forward-model backends."""

    #: registry name, e.g. "fortran"
    name: str = ""

    def __init__(self, data: OpacityData):
        self.data = data

    @abc.abstractmethod
    def compute_spectrum(self, state: AtmosphereState,
                         gnostics: int = 0) -> SpectrumResult:
        """Compute the emergent spectrum for one atmospheric state."""

    def __repr__(self) -> str:
        d = self.data
        return (f"<{type(self).__name__} nwave={d.nwave} nlayers={d.nlayers} "
                f"ngas={d.ngas}>")
