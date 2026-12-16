First retrieval: Gliese 570D
============================

This guide runs a short ensemble-MCMC retrieval against the supplied Gliese
570D spectrum. It demonstrates setup, sampling, and saved-chain inspection.
Ten iterations are a software check, not a converged retrieval or a published
measurement of this object. The driver has been syntax-checked; a complete
sampling run with external opacity data still needs validation.

Prerequisites and data
----------------------

Complete :doc:`installation` and :doc:`quickstart` first. Use Python and the
compiled modules from the same environment. The MCMC runner requires emcee,
schwimmbad, mpi4py, and a compatible MPI launcher. It currently imports
PyMultiNest unconditionally, so PyMultiNest and its native library must also
be available when launching this MCMC example. They are not in the supplied
``requirements.txt``.

For data formats, masking, unit conversion, and instrument-response settings,
see :doc:`observations_instruments`.

Run from the repository root. The example uses:

* ``examples/example_data/G570D_2MHcalib.dat``: wavelength in micrometres,
  flux density in W m\ :sup:`-2` micrometre\ :sup:`-1`, and its uncertainty.
* ``examples/example_data/G570D_R_file.txt``: resolving power, wavelength,
  tolerance-region flag, and scale-region flag, in that order.
* ``data/gaslistR10K.dat`` and its matching downloaded opacity files.
* ``data/CIA_DS_aug_2015.dat`` and ``data/chem_eq_tables_P3K.pic``.
  The setup loads the chemistry table even with free chemistry and BFF disabled.

The example adopts the supplied driver's distance of 5.84 pc as fixed input;
it does not propagate a distance uncertainty. The selected model interval is
1.0–2.5 micrometres. Check that the observation and resolution files cover
that interval. ``wavelength_range`` selects opacity coverage, rather than
serving as a general observation mask; prepare matching data and instrument
files when adapting the example to another interval.

Model and statistical choices
-----------------------------

For the probability model and sampler-specific constraints, see
:doc:`priors_likelihood`.

The model has one clear atmospheric column, uniform free-chemistry abundances,
and a type-2 Madhusudhan–Seager temperature profile. Its gases are H2O, CO,
CO2, CH4, NH3, H2S, K, and Na. The configuration combines K and Na into the
``K_Na`` parameter using the existing alkali convention; see
:doc:`model_components/gases`. CIA remains active; BFF is disabled.

This example uses type 2 instead of the supplied retrieval driver's type-1
spline profile to keep the parameter list shorter and avoid introducing the
spline smoothing hyperparameter in the first run. It is a teaching setup,
not a reproduction of a published retrieval.

``do_fudge=0`` uses the quoted measurement variances without additional fitted
variance. There are no fitted segment scales or rotational broadening in this
setup. A wavelength offset is retrieved. For this R-file path, the likelihood
uses the data points in each instrument region with a diagonal Gaussian noise
model, including its normalization. It does not account for spectral covariance.

The driver sets these MCMC bounds explicitly:

.. list-table:: Independent MCMC bounds
   :header-rows: 1
   :widths: 25 25 50

   * - Parameter
     - Open interval
     - Convention
   * - Each gas parameter
     - (-12, 0)
     - Base-10 log volume mixing ratio; includes the combined alkali parameter.
   * - ``alpha1``, ``alpha2``
     - (0, 1)
     - Type-2 profile coefficients; see the P–T guide.
   * - ``logP1``, ``logP3``
     - (-4, 2.4)
     - Base-10 log pressure in bar.
   * - ``T3``
     - (500, 3500)
     - Temperature in K.
   * - ``logg``
     - (0, 6)
     - Base-10 gravity in cm s\ :sup:`-2`.
   * - ``r2d2``
     - (0, 1)
     - Dimensionless :math:`(R/d)^2`; constrained further by mass and radius.
   * - ``dlambda``
     - (-0.01, 0.01)
     - Additive wavelength shift in micrometres.

Normal ``MC_init_dis`` settings determine starting proposals, not Gaussian
priors: the MCMC evaluator assigns constant independent density inside the
listed bounds. Joint constraints additionally require ordered transition
pressures, an accepted temperature profile, summed gas VMR below unity, and
derived mass and radius inside (1, 80) Jupiter masses and (0.5, 2) Jupiter radii.
These joint cuts correlate gravity and flux scaling and alter the marginal
priors. Inspect :mod:`Priors` before interpreting them.

The current MCMC radius check uses 69,911 km per Jupiter radius, whereas the
initialization scale uses 71,492 km. These are existing code conventions,
recorded here rather than changed by this example. Type-2 profiles are also
floored at 100 K and capped at 4000 K by ``TPmod``; a finite prior does not
prove that every atmospheric layer lies inside the opacity tables.

Download and check the driver
-----------------------------

Download :download:`g570d_first_retrieval.py
<examples/g570d_first_retrieval.py>` and save it in the repository root.
The source specifies every initialization distribution and MCMC bound used
above. It uses NumPy seed 570; exact reproducibility also depends on code,
dependencies, opacity files, and execution environment.

First evaluate three prior-valid initial states without starting a sampler:

.. code-block:: bash

   python g570d_first_retrieval.py --opacities /path/to/Linelists --check

This loads the gas tables and checks that the selected states have finite log
posterior values. It prints the parameter order, walker count, three log
posterior values, and a completion message. It does not guarantee that every
subsequent proposal is valid, nor establish numerical or physical accuracy.
Initialization failures should be diagnosed from their reported rejection
reason; do not simply increase retry limits.

Run a short sampling demonstration
----------------------------------

Use one node with at least two MPI processes: one master and the remaining
workers. Four processes are an illustrative starting point, subject to your
machine's available memory and cores. The current runner shares opacity arrays
within each node; this introductory example is intended for a single node.

.. code-block:: bash

   export OMP_NUM_THREADS=1
   mpiexec -n 4 python g570d_first_retrieval.py \
       --opacities /path/to/Linelists \
       --output results/g570d_demo --runname g570d_demo --iterations 10

The output directory must not already exist. Use a new directory for each run.
Use the MPI launcher appropriate to your environment; on a cluster, run inside
an allocated job with the matching environment and MPI modules.

The runner sets ``nwalkers = 16 * ndim`` internally: this configuration has
15 parameters and 240 walkers. Ten iterations therefore involve roughly
2,400 walker proposals, plus initial evaluations. Even this demonstration can
take appreciable time. Memory and runtime depend on the loaded opacity subset
and machine; measure them locally rather than assuming a portable estimate.
The driver sets ``runtest=1``, which skips the runner's separate burn-in stage.
All saved iterations belong to the demonstration chain and include transients.

Outputs and progress
--------------------

The example directs these products into ``results/g570d_demo``:

.. list-table:: Saved products
   :header-rows: 1

   * - Filename
     - Contents
   * - ``g570d_demo.pk1``
     - Completed emcee sampler, saved after the requested iterations.
   * - ``g570d_demo_snapshot.pic``
     - ``[chain, log_probability]`` at scheduled checkpoints, including iteration 10.
   * - ``g570d_demo_last_nc.pic``
     - Walker positions from the most recent scheduled checkpoint.
   * - ``g570d_demo_runargs.pic``
     - Forward-model arguments, with shared opacity arrays saved separately.
   * - ``g570d_demo_configs.pic``
     - Retrieval, model, and IO configuration objects.
   * - ``g570d_demo_opacities.pic``
     - Gas and CIA arrays; this file can be large.
   * - ``status_ball_g570d_demo.txt``
     - Latest iteration, acceptance fractions, and walker positions.
   * - ``runtimes_g570d_demo.dat``
     - Recorded cycle timing information.

Clear runs do not write a cloud-data pickle. Snapshots are saved at hard-coded
iteration numbers, not at every iteration or necessarily at the final one.
The final sampler is the appropriate product for a completed run.

The status field labelled ``Reduced Chi2`` is calculated from the log
posterior, which includes likelihood normalization and prior terms. It is not
a conventional reduced chi-squared statistic; calculate residual diagnostics
separately. Status and timing files are overwritten or updated during a run.

Inspect the chain
-----------------

Follow :doc:`Tutorial 4: Analyse a clear-atmosphere retrieval
<tutorials/Brewster_v2_Tutorial_4_Clear_Retrieval_Analysis>` for loading saved
MCMC results, examining parameter distributions, and comparing model spectra
with observations. Set its result path and run name to your own outputs, and
use the matching saved configuration to recover parameter labels.

For this ten-iteration example the expected chain shape is ``(240, 10, 15)``:
walkers, iterations, parameters. A trace plot and acceptance fractions are
operational checks, not convergence evidence. Do not report posterior
intervals from this demonstration. Only load trusted pickle files in a
compatible Brewster environment.

Move toward scientific analysis
-------------------------------

After inspecting the demonstration, use a fresh output directory and increase
the iteration count to assess sampling. Keep the driver settings and exact
opacity manifest with each run. The runner has a fixed 80,000-entry timing
array; do not request more than 80,000 iterations in one invocation without
addressing that implementation limit. Changing ``model.nwalkers`` in the driver
does not override the runner's automatic walker count.

Establish burn-in from the actual traces, estimate autocorrelation only when
the chains are sufficiently long, assess effective sample sizes, and compare
independently initialized runs. Check prior-boundary accumulation, residuals,
posterior predictive spectra, pressure–temperature structures, and sensitivity
to opacity resolution and model choices before reporting physical results.
Good acceptance or a visually good fit alone is insufficient.

This demonstration driver always starts a new chain. To continue a previous
MCMC run in your retrieval driver with ``model.fresh = 1``, see
:doc:`running_restarting_monitoring`. For
posterior plotting and spectral reconstruction, continue with
:doc:`tutorials` (Tutorial 4); for derived luminosity, temperature, radius,
and mass, read the limitations in :doc:`postprocessing`.
