Priors and likelihood
=====================

A retrieval combines a probability model for the observations with prior
assumptions about the atmosphere and nuisance parameters. This guide describes
what the current implementation evaluates. Read it alongside
:doc:`observations_instruments`, :doc:`model_components/index`, and the explicit
example in :doc:`first_retrieval`.

Posterior evaluation
--------------------

For ensemble MCMC, ``test_module.lnprob(theta, re_params)`` evaluates

.. math::

   \log p(\theta\mid D) = \log p(\theta) + \log\mathcal{L}(D\mid\theta)
                          + \mathrm{constant}.

It constructs ``Priors.Priors`` using ``settings.runargs``. A non-finite prior
returns ``-inf`` before evaluating the spectrum. Otherwise ``lnlike`` generates
a spectrum, applies instrumental processing, and evaluates the data likelihood.
A NaN likelihood or posterior is converted to ``-inf``. This rejection does not
diagnose the underlying numerical problem; investigate unexpected invalid
spectra instead of interpreting every rejection as a physical prior exclusion.

MultiNest receives separate callbacks: one maps its unit cube to parameters
through ``Priors.Priors``; the other calls ``test_module.lnlike``. It does not
call the MCMC posterior function or automatically apply all MCMC joint checks.
``samplemode='nautilus'`` uses the same unit-cube transform and the same
likelihood callback, so everything this guide says about MultiNest priors also
applies to nautilus; see :doc:`nautilus`.

Parameter order and configuration
---------------------------------

The ordered retrieval dictionary defines the parameter vector. Obtain names
from ``utils.get_all_parametres`` rather than maintaining independent indices.
The following snippet assumes ``re_params`` has already been constructed:

.. code-block:: python

   import utils

   names, _ = utils.get_all_parametres(re_params.dictionary)
   initialization, bounds, transforms = utils.get_dis_range_priors(
       re_params.dictionary
   )
   for name in names:
       print(name, initialization[name], bounds[name], transforms[name])

The dictionary fields have different roles:

.. list-table:: Prior configuration fields
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Role
   * - ``MC_init_dis``
     - Starting proposal distribution; its type also selects how the MCMC
       independent prior is evaluated.
   * - ``MC_prior_range``
     - Bounds for ordinary proposals, or left/right sigma counts for a
       truncated Gaussian. ``None`` skips this independent range check.
   * - ``Multinest_prior``
     - Named unit-cube transform and arguments, or a parameter-specific
       default when ``None``.

These fields do not automatically stay equivalent when one is edited. Set and
inspect the specifications for each sampler you intend to use. Missing bounds
or transforms do not universally mean an uninformative prior.

MCMC initialization and independent priors
------------------------------------------

For ``MC_init_dis=['normal', mu, sigma]`` or ``['uniform', low, high]``,
``MC_prior_range=[a, b]`` produces a constant log-prior contribution inside the
strict interval :math:`a<x<b`, and rejection outside. A normal starting
proposal therefore does not define a Gaussian posterior prior. Its centre and
width affect the initial ensemble, while the bounds determine this independent
prior factor.

For ``['truncated_gaussian', mu, sigma]`` with ``MC_prior_range=[nleft, nright]``,
the evaluator uses a normalized Gaussian truncated to

.. math::

   \mu-n_{\rm left}\sigma \le x \le \mu+n_{\rm right}\sigma.

Here the range entries are sigma counts, not physical endpoints. The initializer
proposes normal draws and retains only those satisfying the bounds and joint
prior. ``MC_P0_gen`` tests prior finiteness, not the likelihood, and does not
weight accepted starting draws by their prior density. Initialization is not
posterior sampling or a convergence diagnostic.

The independent evaluator has explicit branches for normal, uniform, and
truncated-Gaussian specifications. Customized starting draws are supported by
the initializer, but their range is not evaluated by an equivalent customized
branch in ``_check_param_ranges``. Their support must be established by the
applicable joint checks or by an implementation reviewed for the parameter.
Do not assume that adding a custom starting callable defines a custom prior.

Priors depend on parameter coordinates. A constant density in ``log_abund``
is uniform in log VMR, not in linear VMR. Likewise, a constant density in
``r2d2`` is not uniform in radius. Record units, coordinates, and transformations
alongside quoted prior limits.

Joint MCMC constraints
----------------------

``Priors.post_processing_prior`` is called during sampling, despite its name.
It combines constraints that cannot be represented by independent bounds:

* Temperature-profile conditions depend on ``ptype``. Type 2 checks transition
  ordering; type 4 checks its bottom temperature and smoothed profile; other
  profiles have their own conditions. See
  :doc:`model_components/temperature_pressure`. Profile floors, caps, and
  smoothing are part of forward-model behaviour, not proof that a proposed
  atmosphere lies inside the opacity grid.
* Free chemistry requires the sum of the configured linear abundances to be
  below unity. Non-uniform profiles receive additional pressure and abundance
  checks. Combined alkali parameters and equilibrium chemistry have different
  meanings; see :doc:`model_components/gases`.
* Retrieved ``logg`` and ``r2d2`` imply radius and mass at the adopted distance:
  :math:`R=d\sqrt{\mathrm{r2d2}}` and :math:`M=gR^2/G`. The default ``ArgsGen``
  limits are strict intervals of (1, 80) Jupiter masses and (0.5, 2) Jupiter
  radii. The current radius check uses 69,911 km per Jupiter radius. Changing
  distance or these limits changes the accepted joint prior.
* Tolerance parameters have additional data-dependent variance limits.
  Cloud checks constrain optical depth, placement, extent, and particle or
  analytic-opacity parameters; these are separate physical quantities.
  Optional H-minus perturbations add their own profile and metallicity checks.

For type-1 spline temperatures there is also a smoothing-density contribution,
not just a pass/fail check. Writing :math:`\Delta^2T` for second differences,
its implemented form includes

.. math::

   -\frac{1}{2\gamma}\sum(\Delta^2T)^2
   -\frac{N_T}{2}\log\gamma + \log p_{\rm IG}(\gamma),

with inverse-Gamma hyperparameters :math:`\alpha=1` and
:math:`\beta=10^{-5}`. The sum uses the interior second differences;
:math:`N_T` is the number of temperature parameters. The configured bounds on
``gamma`` still apply. Do not describe this model as independent uniform
priors on all temperature knots.

A joint rejection changes marginal distributions even when all independent
factors are constant. Inspect accepted prior draws and derived quantities before
interpreting apparent posterior bounds as constraints supplied by the data.

Gaussian data likelihood
-------------------------

For observations :math:`y_i`, instrument-processed model fluxes
:math:`m_i(\theta)`, and variances :math:`s_i`, the implemented data term is

.. math::

   \log\mathcal{L} = -\frac{1}{2}\sum_{i\in I}
   \left[\frac{(y_i-m_i)^2}{s_i} + \log(2\pi s_i)\right].

With ``do_fudge=0``, :math:`s_i=\sigma_i^2`. With ``do_fudge=1``, a positive
R-file tolerance flag :math:`j` selects

.. math::

   s_i=\sigma_i^2+10^{t_j}.

``tolerance_parameter_j`` is base-10 log additive variance in the squared flux
units of the observations. It is neither a fractional uncertainty nor a
multiplicative error factor. Flag 0 retains the quoted variance. The
normalization term must remain when variance is retrieved; reducing the
weighted residual alone does not describe the likelihood.

On the R-file path, ``I`` includes the rows grouped by their tolerance and
scale flags. On the legacy non-``None`` ``fwhm`` path, ``I`` is every observed
row, with one tolerance parameter when enabled. (Before December 2026 this
path used every third row, ``[::3]``.)
Neither path accepts a covariance matrix or implements a censored likelihood
for upper limits. The physical model spectrum must undergo the same
instrumental processing as the observations; see
:doc:`observations_instruments` for convolution and scale conventions.

MultiNest and nautilus transforms and differences
-------------------------------------------------

``Priors.query_priors()`` lists the registered transform names:

.. list-table:: Unit-cube transforms
   :header-rows: 1

   * - Specification
     - Meaning
   * - ``['uniform', a, b]``
     - Returns a parameter uniform in the specified coordinate.
   * - ``['gaussian', mu, sigma]``
     - Gaussian inverse CDF; this transform has no finite truncation.
   * - ``['truncated_gaussian', mu, sigma, nleft, nright]``
     - Truncated Gaussian inverse CDF with sigma-count limits.
   * - ``['log_uniform', a, b]``
     - Returns a positive linear parameter uniform in its logarithm.
   * - ``['centered_log_abund', factor]``
     - Returns log abundance relative to remaining composition budget.

Do not use ``log_uniform`` on a parameter that is already a logarithm merely
because its name begins with ``log``. Its endpoints are positive linear values;
the implementation has a special sentinel at cube values less than or equal
to zero, so boundary behaviour needs checking when testing transforms.

The default free-gas transform is sequential:
:math:`\log_{10}X_k=\log_{10}r_k+u_k f`, followed by
:math:`r_{k+1}=r_k-X_k`, starting from :math:`r_1=1`.
For the default :math:`f=-12`, this gives a log-distributed fraction of the
remaining budget. It depends on gas order and is not equivalent to independent
MCMC log-abundance bounds with a sum-to-unity rejection.

Several limitations matter before comparing samplers or interpreting evidence:

* ``None`` can trigger pressure, cloud-extent, or tolerance defaults; in other
  cases it leaves a coordinate at its unit-cube value. Inspect the resolved
  transform rather than assuming ``None`` selects a sensible physical prior.
* The type-2 ``logP3`` default is currently resolved before the P–T
  transform loop populates ``logP1``, on which it depends. It can therefore
  read zero instead of the transformed ``logP1``. Do not rely on this default
  to enforce ordered pressures. Correctly implementing a dependent prior
  requires resolving each dependency after its upstream parameter is
  transformed; independent explicit bounds alone do not reproduce that
  conditional prior.
* Type 7 requires explicit ``Multinest_prior`` entries for ``Tint``, ``T1``,
  ``T2``, and ``T3``; a missing entry raises ``ValueError``. With the default
  ``inversion=False``, ``T1`` uses its own prior and ``T2``, ``T3``, and
  ``Tint`` are then drawn uniformly between the previous node (for ``Tint``,
  the value that puts the connection temperature above ``T3``) and their own
  upper bound. All four must be ``uniform``, with upper bounds satisfying
  upper(``T1``) ≤ upper(``T2``) ≤ upper(``T3``) ≤ 0.8708 × upper(``Tint``);
  otherwise the transform raises ``ValueError``. These conditional uniforms are not uniform over the
  ordered region. With ``inversion=True`` the four priors are independent.
  Versions before November 2026 read these dependencies before they were set,
  so the ordering was never enforced; see
  :doc:`model_components/temperature_pressure`.
* The MultiNest callback does not run the MCMC joint mass/radius, cloud, and
  chemistry rejection routine. It also retrieves mass and radius through its
  own parameterization. Shared parameter names do not establish shared priors.
* Type-4 P–T validity, and for type 7 without inversion a monotonic
  :math:`T(P)`, are explicitly checked in the nested-sampling likelihood.
  For type 1, the likelihood also adds the spline smoothing-density term.
  The nautilus ``log_z`` from a type-1 run is therefore not comparable with
  other P–T types, as for MultiNest.
  Consequently that callback is not always a pure observational likelihood.
  Evidence calculations then need a review of the intended normalized prior
  measure, including where the smoothing density is applied.

These are existing implementation differences, not changes made by this guide.
A sampler comparison requires matching the actual probability models, including
coordinate measures and joint constraints, before comparing posterior results.

Tolerance bounds need particular care
-------------------------------------

For MCMC, the joint check requires additive variance between
:math:`0.01\min(\sigma_i^2)` and :math:`100\max(\sigma_i^2)` in the selected
region. For MultiNest's default transform, the corresponding variance limits
are :math:`[0.01\min(\sigma_i)]^2` and
:math:`[100\max(\sigma_i)]^2`. The multiplicative factors are squared in the
latter, so these defaults differ even for identical measurement errors.

MultiNest selects R-file errors by flag equality. The MCMC tolerance check
instead maps an integer parameter index to a contiguous wavelength block.
Flag-zero blocks, repeated flags, or gaps can break the intended correspondence.
Inspect that mapping for a multi-instrument run; the likelihood's flag selection
alone does not establish that the prior uses the same region.

Inspect before sampling
-----------------------

With matching ``theta``, ``re_params``, and ``args_instance`` already available,
inspect a single MCMC prior using:

.. code-block:: python

   import numpy as np
   import Priors

   prior = Priors.Priors(theta, re_params, args_instance)
   print("Log prior:", prior.priors)
   print("Joint checks:", prior.post_check_info)
   if not np.isfinite(prior.priors):
       raise ValueError("Diagnose the rejected state before evaluating a spectrum")

This diagnostic is for ``samplemode='mcmc'``. For MultiNest, ``Priors.Priors``
expects cube coordinates and returns transformed parameters in ``priors``;
``resolved_prior_dict`` records the specifications used in that transformation.
Draw and inspect transformed samples, including derived quantities and
boundaries, before launching a production run.

Save the complete configuration, parameter order, distance, instrument flags,
measurement units, and code/opacity versions with each retrieval. Check prior
sensitivity and posterior-boundary accumulation. The runner's status field
labelled ``Reduced Chi2`` is based on log posterior, including normalization
and prior terms, and must not be reported as conventional reduced chi-squared.
