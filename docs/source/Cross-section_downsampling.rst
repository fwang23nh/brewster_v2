Cross-section downsampling
==========================

High-resolution molecular cross sections can be resampled onto a smaller,
nearly constant-resolving-power wavenumber grid before loading them into
Brewster. This reduces the spectral dimension of the opacity tables while
retaining the supplied pressure and temperature grid.

Two reference notebooks demonstrate the workflow from text files to an HDF5
table, followed by checks and cross-section plots:

* :download:`Example_constant_R_downsampling_binning.ipynb
  <tutorials/Example_constant_R_downsampling_binning.ipynb>` uses nearest-neighbour sampling.
* :download:`Example_constant_R_linear_interp.ipynb
  <tutorials/Example_constant_R_linear_interp.ipynb>` interpolates at new grid points.

These examples prepare molecular line cross sections. They do not generate
line lists, replace CIA or cloud opacity tables, or convolve the emergent
spectrum with an instrument response. For opacity selection in a model, see
:doc:`model_components/opacities`.

Choose the resampling method
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Property
     - Nearest-neighbour sampling
     - Linear interpolation
   * - Output value
     - Cross section copied from the nearest source wavenumber.
     - Linear cross section evaluated at one wavenumber.
   * - Algorithm
     - Locate the two bracketing source points and select the closer one.
     - Use ``np.interp`` on the source wavenumber and cross-section arrays.
   * - Integrated cross section
     - Not generally preserved; a coarse grid can miss narrow peaks.
     - Not generally preserved; a coarse grid can miss narrow peaks.
   * - Coverage
     - Requires the source to cover every requested target point.
     - Restricts the output to the overlap of source and requested ranges.

Use nearest-neighbour sampling to retain an existing source cross-section value
at each target location. Use linear interpolation to estimate the value between
adjacent source points. Neither method averages over a bin or guarantees
conservation of integrated cross section, flux, or transmission. Both can miss
narrow features when the target grid is too coarse. Compare the final
instrument-processed spectrum against a finer-opacity calculation before
selecting a production resolution.

The filename ``Example_constant_R_downsampling_binning.ipynb`` is retained,
but its current implementation performs nearest-neighbour sampling.

Inputs and configuration
------------------------

Run either notebook with NumPy, Matplotlib, h5py, and Jupyter available. The
cross-section text files must already exist. The examples use CO from ExoMol,
the Li2015 line list, the ``12C-16O`` isotopologue, and H2–He broadening.
These are example settings; change them to match your source files.

Each text file has at least two columns:

.. code-block:: text

   wavenumber_cm^-1    linear_cross_section

Confirm the cross-section units from the source data before processing. Both
notebooks label their values as cm² per molecule. Neither notebook
converts cross-section units during resampling.

The path builder expects the following directory and filename pattern:

.. code-block:: text

   output_0.01_delta_nu/
     CO  ~  (12C-16O)/ExoMol/Li2015/
       CO_T500.0K_log_P0.0_H2-He_sigma.txt

This example is for 500 K and 1 bar. The filename contains ``np.log10(pressure)``;
it does not contain pressure in bar directly. For ``isotope = "default"``,
the species directory is simply ``CO``. Use the notebook's
``cross_section_path`` function to inspect expected paths rather than guessing
the formatting of non-integer log pressures.

Edit the configuration cell before running the processing cells:

.. code-block:: python

   species = "CO"
   database = "ExoMol"
   linelist = "Li2015"
   isotope = "12C-16O"
   broadening = "H2-He"

   target_R = 10_000.0
   nu_min, nu_max = 500.0, 20_000.0  # cm^-1: approximately 20 to 0.5 micrometres.

   # Use explicit paths if the kernel starts outside the input directory.
   input_root = Path("/path/to/output_0.01_delta_nu")

Keep the notebook imports, including ``from pathlib import Path``. Set
``pressures`` in bar and ``temperatures`` in K to the grid actually available
on disk. The example uses 14 pressures from :math:`10^{-4}` to 300 bar and
27 temperatures from 75 to 4000 K: 378 input files per species. No pressure or
temperature resampling is performed by these notebooks.

The nearest-neighbour notebook derives ``output_nearest_neighbor_R10000``
from ``target_R``.
The interpolation notebook instead hard-codes ``output_uniform_R10000``;
update that directory name when changing resolution. Set ``hdf5_file`` after
changing ``output_root`` so it points into the intended output directory.
Use separate output directories for different methods and configurations:
text outputs and HDF5 files are overwritten when rerun.

Constant-resolution grids
-------------------------

Write wavenumber as :math:`\tilde\nu` in cm\ :sup:`-1`. The wavelength in
micrometres is :math:`\lambda = 10^4/\tilde\nu`. Resolving-power notation
:math:`R \simeq \tilde\nu/\Delta\tilde\nu \simeq \lambda/\Delta\lambda`
here describes opacity sampling, not an instrumental line-spread function.

The nearest-neighbour notebook defines target points as

.. math::

   \tilde\nu_k = \tilde\nu_{\min}\exp[(k+1/2)/R], \qquad
   N = \left\lfloor R\ln(\tilde\nu_{\max}/\tilde\nu_{\min})\right\rfloor,
   \qquad k=0,\ldots,N-1.

Thus :math:`\Delta\ln\tilde\nu=1/R`; the grid retains the former bin-centre
locations, but no bin edges or bin averages are used. The first and last target
points lie inside the requested limits. The forward-spacing ratio is
:math:`[\exp(1/R)-1]^{-1}`, approximately the requested :math:`R`.

For each target point, ``nearest_neighbor_sample`` selects

.. math::

   i_k = \operatorname*{arg\,min}_i
       |\tilde\nu_i^{\rm source}-\tilde\nu_k|,
   \qquad \sigma_k^{\rm out}=\sigma_{i_k}^{\rm source}.

``np.searchsorted`` finds the bracketing source indices. The function compares
their absolute wavenumber distances and copies the closer cross section;
an exact tie selects the lower-wavenumber point. An exact source-grid match
returns that point's value. Targets outside the source range raise an error.
The output stores the **target wavenumbers**, not the selected source
coordinates, alongside the copied cross sections.

Distance is measured in wavenumber, not wavelength. Because
:math:`\lambda=10^4/\tilde\nu` is nonlinear, the nearest point in wavelength
need not be the nearest point in wavenumber. The guide follows the notebook's
wavenumber convention.

The interpolation notebook uses a slightly different grid:

.. math::

   \tilde\nu_k = \tilde\nu_{\min}(1+1/R)^k.

Its forward-spacing ratio :math:`\tilde\nu_k/(\tilde\nu_{k+1}-\tilde\nu_k)`
is exactly :math:`R` mathematically. ``np.interp`` interpolates linear cross
sections against linear wavenumber; the logarithmic grid does not imply
logarithmic interpolation of cross sections.

At the default limits and :math:`R=10{,}000`, nearest-neighbour sampling uses
36,888 target points;
interpolation produces 36,891 points when the source covers the full requested
range. Their coordinates are different even at the same nominal resolution.
Do not mix the two grids across species in a Brewster opacity set.

Process the full grid
---------------------

In the nearest-neighbour notebook, run the function-definition cells, then:

.. code-block:: python

   counts = sample_cross_section_grid()
   print(counts)
   if counts["missing"] or counts["failed"]:
       raise RuntimeError("Stop: the sampled pressure-temperature grid is incomplete.")
   write_hdf5()

The notebook already includes this completeness check. For interpolation, use
the same explicit check between processing and HDF5 creation:

.. code-block:: python

   counts = interpolate_grid()
   print(counts)
   if counts["missing"] or counts["failed"]:
       raise RuntimeError("Stop: the interpolated pressure-temperature grid is incomplete.")
   write_hdf5()

The interpolation notebook currently prints counts and calls ``write_hdf5``
in a later cell without this guard. Its HDF5 reader rejects missing files and
inconsistent grids, but files left over from an earlier run could otherwise
be included. Resolve every missing or failed input before packaging the table.

Before processing, check that input wavenumbers and cross sections are finite,
wavenumbers are positive and unique, and cross sections are nonnegative.
Both notebooks sort wavenumbers; only the nearest-neighbour reader explicitly rejects
duplicate coordinates. For interpolation, differing source coverage can produce
different output grids at different pressures or temperatures. Use a common
supported interval and verify the actual output bounds.

HDF5 layout and units
---------------------

Both notebooks write one group, normally ``12C-16O`` for this example, containing:

.. list-table::
   :header-rows: 1

   * - Dataset
     - Shape
     - Stored quantity
   * - ``nu``
     - ``(nnu,)``
     - Increasing wavenumber in cm\ :sup:`-1`, float64.
   * - ``log(P)``
     - ``(npressure,)``
     - :math:`\log_{10}(P/\mathrm{bar})`, float64.
   * - ``T``
     - ``(ntemperature,)``
     - Temperature in K, float64.
   * - ``log(sigma)``
     - ``(npressure, ntemperature, nnu)``
     - Base-10 logarithm of cross section, float32, gzip compressed.

Group attributes record source database, line list, broadening, version, and
modification date. The nearest-neighbour notebook also records
``Downsampling = "nearest-neighbour sampling"`` and ``Resolving power``;
record equivalent provenance for interpolation outputs.

Both writers apply ``np.log10(np.clip(sigma_file, 1e-250, None))``. The floor
allows zero values to be represented in logarithmic storage, but also masks
negative cross sections. Validate the linear inputs first and record the floor;
it is a storage convention, not a measured opacity continuum.

.. important::

   The input cross sections must be in cm² per molecule. The current ``utils.get_opacities`` HDF5 branch reads log cross sections
   without inspecting the units attribute or converting their values.
   ``gas_opacity_mod.f90`` then applies the cm²-to-m² factor of :math:`10^{-4}`
   in the optical-depth calculation. This path therefore expects values in
   cm² per absorbing particle, despite an m² comment in the Python loader.
   If input values are actually in m², convert them to cm² before packaging
   for this path (:math:`\log_{10}\sigma_{\rm cm^2}
   = \log_{10}\sigma_{\rm m^2}+4`).

Inspect and plot the result
---------------------------

After setting ``hdf5_file`` and ``group_name`` as in the notebook, inspect the
stored axes and one pressure-temperature slice:

.. code-block:: python

   import h5py
   import numpy as np
   import matplotlib.pyplot as plt

   pressure_target = 1.0       # bar
   temperature_target = 500.0  # K

   with h5py.File(hdf5_file, "r") as handle:
       group = handle[group_name]
       print(dict(group.attrs))
       print("Cross-section units:", group["log(sigma)"].attrs["Units"])
       nu = group["nu"][:]
       log_pressures = group["log(P)"][:]
       stored_temperatures = group["T"][:]
       expected = (len(log_pressures), len(stored_temperatures), len(nu))
       if group["log(sigma)"].shape != expected:
           raise ValueError("Unexpected cross-section axis order or shape.")
       for axis in (nu, log_pressures, stored_temperatures):
           if not np.isfinite(axis).all() or not (np.diff(axis) > 0).all():
               raise ValueError("Axes must be finite and strictly increasing.")
       if len(nu) < 2 or nu[0] <= 0 or stored_temperatures[0] <= 0:
           raise ValueError("Invalid wavenumber or temperature grid.")
       ip = np.abs(log_pressures - np.log10(pressure_target)).argmin()
       it = np.abs(stored_temperatures - temperature_target).argmin()
       # Cast before exponentiation so the float32 storage floor does not underflow.
       log_sigma_slice = np.asarray(group["log(sigma)"][ip, it, :], dtype=np.float64)

   if not np.isfinite(log_sigma_slice).all():
       raise ValueError("Non-finite cross sections in the selected slice.")
   sigma = 10.0 ** log_sigma_slice
   resolution = nu / np.gradient(nu)
   print("Sampling R (min, max):", resolution.min(), resolution.max())
   print("Selected P, T:", 10.0 ** log_pressures[ip], stored_temperatures[it])

   wavelength = 10_000.0 / nu
   order = np.argsort(wavelength)
   fig, ax = plt.subplots(figsize=(9, 5))
   ax.loglog(wavelength[order], sigma[order])
   ax.set_xlabel("Wavelength (micrometres)")
   ax.set_ylabel(r"Cross section (cm$^2$ molecule$^{-1}$)")
   fig.tight_layout()
   plt.show()

This plot assumes confirmed cm²-per-molecule values. Selection uses the nearest
stored pressure in log pressure and nearest stored temperature; it does not
interpolate in either variable. Print the selected values to avoid mistaking
them for an exact requested state. The ``np.gradient`` resolution diagnostic
uses central differences internally and one-sided differences at the endpoints,
so small deviations from ``target_R`` are expected.

Before use in a retrieval
-------------------------

* Check all pressure-temperature slices for finite values, not just the plotted
  slice, and compare representative resampled cross sections with their sources.
  For nearest-neighbour sampling, verify that selected values match the closest
  source points in wavenumber, including endpoints and ties. Inspect narrow
  peaks for features missed by the coarser grid.
* Use the same method, spectral limits, and resolving power for all species.
  Brewster's HDF5 loader requires exactly matching wavenumber and temperature
  grids across species. Merely using the same ``target_R`` is insufficient.
* Point the gas manifest at the actual HDF5 filenames, preserving gas identifiers
  and metadata. The example produces ``12C-16O.hdf5``, which will not match an
  existing manifest entry of ``CO.hdf5`` without updating the filename mapping.
  Set ``ModelConfig.xpath`` and ``ModelConfig.xlist`` as described in
  :doc:`model_components/opacities`.
* The group lookup accepts a matching species name, ignoring case, or a single
  top-level group. Thus a single ``12C-16O`` group can serve the ``co`` entry;
  multiple unmatched groups are ambiguous.
* Keep the atmospheric pressure and temperature range within the supported
  tables and inspect actual spectral coverage. The current HDF5 pressure
  interpolation permits extrapolation; a completed load does not prove that
  the atmosphere lies inside the input grid.
* Compare forward-model spectra at fixed atmospheric parameters with a finer
  opacity set, using the same line data and broadening. Assess the differences
  after the same instrumental processing used for the observations.

Keep the original high-resolution inputs and record the method, actual grids,
units, floor, and provenance alongside each generated opacity set.
