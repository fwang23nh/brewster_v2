Preparing observations and instruments
======================================

Brewster compares an instrument-processed emission spectrum with measured
flux densities. Preparing the observations therefore requires both a data
table and a description of the instrument response. This guide describes
the current ``Instrument``, ``specops.proc_spec``, and likelihood paths.
For the worked preparation steps, follow
:doc:`Tutorial 3: Prepare instrument response files
<tutorials/Brewster_v2_Tutorial_3_R_file_template>`. The notebook contains the
unit-conversion, response-file construction, and multi-instrument examples.
This page summarizes the input conventions and checks to apply to those examples.

Observation table and units
---------------------------

Use a whitespace-separated text file with one measurement per row and three
columns in this order:

.. code-block:: text

   # wavelength_um    flux_W_m-2_um-1    uncertainty_W_m-2_um-1
   1.10               1.20e-15          8.00e-17
   1.12               1.25e-15          8.50e-17
   1.14               1.30e-15          9.00e-17

The values above illustrate the format, not an atmospheric observation.
Uncertainty is the one-standard-deviation error on flux density, not variance,
inverse variance, signal-to-noise ratio, or an upper limit. Internally, the
loaded ``obspec`` has shape ``(3, ndata)`` and Fortran-contiguous float64 storage.
The standard likelihood assumes diagonal Gaussian measurement errors.
Upper limits and covariance matrices have no input columns in this interface.

Supply observed flux at the object's distance. Do not supply surface flux or
normalize the spectrum to its peak unless you have explicitly adapted the
model and likelihood for that convention. Absolute calibration affects the
retrieved radius-to-distance scaling. Valid noisy measurements may have
negative flux: do not clip them to zero. Require finite wavelengths, fluxes,
and errors, with strictly positive errors and wavelengths.

Convert flux density units before passing arrays to Brewster. Jy measures flux
per frequency; the required flux per wavelength depends on wavelength. Apply
the conversion to both flux and uncertainty, using the actual input unit
(Jy and microjanskys differ). Surface brightness is not source flux.
See Tutorial 3 for conversion examples, and record original units and any
calibration or extinction corrections.

The spectroscopic R file
------------------------

For the recommended spectroscopy path, provide four columns:

.. list-table:: R-file columns
   :header-rows: 1
   :widths: 10 25 65

   * - Column
     - Quantity
     - Meaning
   * - 1
     - ``R``
     - Positive resolving power :math:`\lambda/\mathrm{FWHM}`.
   * - 2
     - Wavelength
     - Micrometres, matching the observation row.
   * - 3
     - Tolerance flag
     - 0: no extra variance; positive integer: shared variance-parameter index.
   * - 4
     - Scale flag
     - 0: no segment scale; positive integer: shared multiplicative-scale index.

For example, a single spectroscopy segment with no nuisance parameters could
use these rows alongside the illustrative observation table above:

.. code-block:: text

   # R     wavelength_um    tolerance_flag    scale_flag
   100     1.10             0                 0
   100     1.12             0                 0
   100     1.14             0                 0

Use a resolution curve appropriate to the observation, not the opacity-table
sampling resolution. Pixel spacing alone does not determine instrumental
resolving power; the line-spread function and sampling per resolution element
also matter. The R-file path uses a Gaussian kernel with
:math:`\mathrm{FWHM}=\lambda/R` and :math:`\sigma=\mathrm{FWHM}/2.355`.
It normalizes discrete kernel weights over the available model samples.
For speed, each kernel is evaluated over model samples within
:math:`\pm10\sigma` of the observed wavelength. The code falls back to the
full model grid when it cannot show that the omitted tails are negligible,
for example on sparse grids or when distant flux is very large.
It is not a general measured line-spread-function interface or explicit
integration over detector-bin edges. Check sensitivity to model sampling and
edge coverage for the resolution and precision of your data.

``Instrument.load_R_file`` first sorts the R file by wavelength. It then
interpolates the resolving power linearly onto the observed wavelengths.
The tolerance flag, scale flag, and optional convolution mode take the value
of the *nearest* R-file row: categorical flags are never interpolated. A flag
value that covers no observed point raises a warning naming that value.
An R file with one row per observation, at matching wavelengths, is
unchanged by this mapping and remains the clearest choice. With a sparser R
file, each region boundary falls midway between neighbouring R-file rows, so
place rows densely enough near boundaries and check the loaded
``logf_flag`` and ``scales`` arrays against the observed wavelengths.
Earlier versions used the flags row by row and required exactly one row per
observation.

Mask and sort both tables together
----------------------------------

Bad pixels, rejected channels, and wavelength cuts must be applied explicitly
before constructing ``Instrument`` and ``ArgsGen``. Changing
``wavelength_range`` sets model opacity coverage; it does not mask observations.
Use the preparation workflow in Tutorial 3 with these checks:

* Confirm finite inputs, positive wavelengths and uncertainties, and positive
  resolving powers.
* Prefer equal row counts and matching wavelengths between observations and
  the response table; otherwise check the nearest-row flag mapping above.
* Apply quality masks, wavelength selections, and sorting to both tables
  together; record why measurements were excluded.
* Use nonnegative integer region flags. After removing entire regions, review
  and consistently renumber positive IDs starting at 1.

For multiple instruments, concatenate the observation and response rows as
matched pairs, then apply the same sorting permutation to both. Assign flags
before sorting so that instrument membership is preserved. If instruments
have duplicate wavelength centres, do not perturb wavelengths to make them
unique or average measurements automatically. Decide how to handle overlaps
and validate the resulting grid and instrument path separately.

Construct the instrument
------------------------

Follow Tutorial 3 to prepare and save the R file, then construct
``Instrument`` before ``Retrieval_params``. Pass the same instrument and
observation arrays to ``ArgsGen``. Tutorial 1 in :doc:`tutorials` introduces
these configuration objects; :doc:`first_retrieval` shows their use in a run.
Check that the loaded resolution and flag arrays match the observation grid,
and keep the final observation/R-file pair together.

Choose model wavelength coverage wide enough for every measurement, the
convolution kernels, and allowed wavelength shifts. A kernel cut off at a
model boundary is renormalized over the available samples; this can return
finite but biased edge values. Check the actual loaded opacity coverage and
repeat representative spectra with wider coverage where tables permit it.

Nuisance parameters and processing switches
-------------------------------------------

* Tolerance flag ``j > 0`` identifies ``tolerance_parameter_j`` when
  ``do_fudge=1``. Its value is base-10 log **additive flux variance**, so the
  likelihood uses :math:`s_i=\sigma_i^2+10^{t_j}`. This is neither a fractional
  error nor a multiplier on the quoted uncertainty. Flag 0 leaves the quoted
  variance unchanged. With ``do_fudge=0``, all tolerance flags are inactive.
* Scale flag ``j > 0`` creates ``scalej``. With ``do_scales=True`` on the
  R-file convolution path, it multiplies the model flux in those rows.
  Flag 0 leaves that segment unscaled. Anchor a reference segment at flag 0
  when fitting relative calibration, since free scales can be degenerate with
  the overall ``r2d2`` normalization.
* Use consecutive positive IDs starting at 1. Parameter generation uses the
  maximum flag value, so gaps can create unused parameters. Repeated IDs share
  one parameter. The current MCMC tolerance-prior check identifies wavelength
  blocks; use distinct tolerance IDs for separate contiguous instrument
  regions and inspect the prior mapping for overlapping or disjoint segments.
* ``vrad=False`` selects ``dlambda``, an additive shift in micrometres.
  ``vrad=True`` selects ``vrad`` in km s\ :sup:`-1`, applied through
  :math:`\Delta\lambda=\lambda v/(3\times10^5)`. Positive values shift the model
  to longer wavelengths. ``vsini=True`` adds rotational broadening in
  km s\ :sup:`-1`. Document the data's wavelength reference frame and any
  corrections already applied; these settings do not perform those corrections.
* ``ModelConfig.do_shift=False`` disables both wavelength shifting and
  rotational broadening in ``proc_spec``. ``do_conv=False`` returns the native
  model grid and skips R-file segment scaling. It is useful for inspecting a
  model, but is not a general way to compare an unconvolved model with the
  observed-grid likelihood. Disable unneeded parameter creation as well as
  processing where the configuration allows it, and inspect the parameter list.

Special paths and current limitations
-------------------------------------

An optional fifth R-file column selects convolution mode: ``0`` uses
spectroscopic resolving power; ``1`` interprets the first column as a full
bandwidth in micrometres. Only these two mode values have implemented branches.
The bandwidth branch currently takes an arithmetic mean of model samples in
the requested interval. It does not use a filter throughput curve, photon
weighting, or a photometric calibration convention. Consequently, do not
treat it as validated synthetic broadband photometry or assume that a band
centre and width are sufficient for your measurements. Test this approximation
against the actual observation response before using it scientifically.
Tutorial 3 illustrates this input format, but does not establish its accuracy
for an arbitrary instrument.

The legacy non-``None`` ``fwhm`` path also needs care. In ``proc_spec`` it calls
the Fortran ``prism`` routine, where the width is a multiple of the local
observation spacing, rather than a constant FWHM in micrometres. The routine
uses centred spacings internally and copies neighbouring spacings at the
endpoints, and also limits the kernel to a :math:`\pm10\sigma` window. Its
likelihood now uses every observed point, as the R-file path does; earlier
versions used only every third point, ``[::3]``, so likelihood values and
evidences from older ``fwhm`` runs are not directly comparable. Use the same ``fwhm`` setting in ``Instrument`` and ``Retrieval_params`` when
adapting a legacy setup. Prefer an explicit calibrated R file for new
spectroscopic inputs rather than interpreting ``fwhm`` from its name.

Before launching a sampler
--------------------------

If the model spectrum contains any NaN, for example from layers far outside
the opacity-table temperatures, both convolution paths return NaN at every
observed point at once, and the likelihood rejects the proposal. Frequent
rejections of this kind point to a forward-model or prior problem to
investigate, not to an instrument setting.

Plot the data and uncertainties, check the R curve and region boundaries,
and evaluate an instrument-processed model on the prepared grid. Inspect
residuals at joins and coverage edges, check flux units and wavelength shifts,
and compare model sampling against the instrument resolution. Finite output
alone does not establish a correct response model. Keep the original data,
quality mask, preparation choices, units, instrument-response provenance,
and final observation/R-file pair with the run configuration.
