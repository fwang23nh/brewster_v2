Running, continuing, and monitoring
===================================

This guide covers launching a retrieval, continuing MCMC sampling from saved
walker positions, and checking progress. For a complete initial setup, see
:doc:`first_retrieval`; for configuration examples, see :doc:`tutorials`.

Run a retrieval
---------------

Use the environment in which the Fortran modules were built, and run from the
repository root so that local imports and data paths resolve. Check a
representative model before submitting a long sampling job.

Launch your configured MCMC driver with MPI, for example:

.. code-block:: bash

   export OMP_NUM_THREADS=1
   mpiexec -n 4 python my_retrieval.py

Replace ``my_retrieval.py`` with your driver. MCMC uses one master and workers,
so at least two processes are required. On a cluster, use your scheduler's
allocated resources and supported MPI launcher. Start with a single-node job;
the current runner's node-local file writes need review for multi-node runs.
Runtime and memory depend on the opacity subset and atmospheric model.

For a new MCMC run, use ``model.fresh = 0``. The runner draws initial walkers
and sets their number to ``16 * ndim``. ``model.niter`` specifies the number
of sampling iterations for this invocation. With ``io.runtest = 0``, a new
run first performs ``model.nburn`` iterations and resets the sampler;
``io.runtest = 1`` skips that separate stage. A chosen burn-in length is not
a convergence test.

Continue a previous MCMC run
----------------------------

Use the same retrieval setup and set ``model.fresh = 1``. The runner reads
``<runname>_last_nc.pic`` through ``io.chaindump`` and uses those saved walker
positions to reinitialize the ensemble for further sampling.

Use a new run name, for example ``my_run_cont1``, to preserve the previous
run's saved files. Copy ``my_run_last_nc.pic`` to
``my_run_cont1_last_nc.pic`` before launching the continuation. The runner
will read this copy and update it at subsequent checkpoints.

In your existing driver, apply these settings:

.. code-block:: python

   model.fresh = 1
   model.niter = 1000  # Additional sampling iterations; choose for your run.
   io.runname = "my_run_cont1"
   io.update_dictionary()
   io.chaindump = "/path/to/results/my_run_cont1_last_nc.pic"

Here ``model`` and ``io`` denote your ``ModelConfig`` and ``IOConfig`` objects.
If your driver uses names such as ``model_config_instance`` and
``io_config_instance``, apply these settings to those objects. Set the
``chaindump`` path after any ``IOConfig.update_dictionary()`` call, which
regenerates filenames. Launch the driver with MPI as for the previous run.

Keep parameter order, priors, observations, instrument settings, opacities,
and compiled code consistent with the previous run. The saved array must
have shape ``(16 * ndim, ndim)`` and contain finite positions. The continuation
loader does not repeat the initialization routine's prior-validity checks.

Continuation starts a new sampler segment from those positions. Existing
chain history, random state, and acceptance counters are not restored, and
iteration numbering starts again at one. ``model.niter`` is the number of
additional iterations, not the cumulative length of the previous and new
segments. Keep the previous chain or snapshot for subsequent analysis.

Reusing the previous run name and output paths overwrites its snapshots,
configuration products, progress files, and final sampler. Changing the run
name alone does not protect an old checkpoint if ``io.chaindump`` still points
to it: the runner uses that path for both reading and writing. Use the copied
checkpoint under the new name, and review any other custom output paths.
Record which checkpoint initialized the continuation and keep both segments
for analysis, avoiding overlapping branches after the continuation point.

The downloadable demonstration driver in :doc:`first_retrieval` always starts
a new run. These settings apply to your configured retrieval driver; the
demonstration does not provide a continuation command-line option.

Saved progress and output paths
--------------------------------

The main MCMC products are:

* ``<runname>_last_nc.pic`` — walker positions for continuation.
* ``<runname>_snapshot.pic`` — chain and log probabilities at a checkpoint.
* ``<runname>.pk1`` — the completed sampler, saved after normal completion.
* ``<runname>_configs.pic`` and ``<runname>_runargs.pic`` — saved setup.
* ``<runname>_opacities.pic`` and, for cloudy models,
  ``<runname>_cloudata.pic`` — saved optical data.

Checkpoints are written at a fixed list of iterations in ``retrieval_run.py``.
The first is at iteration 10 and the next at 1000; they are not written every
iteration or necessarily at the end of a run. The last scheduled checkpoint
is at 65000. A completed sampler may therefore contain later states than the
last position file. There is no guaranteed checkpoint when a job reaches its
wall-time limit or is cancelled.

Final sampler and snapshot names are concatenated with ``io.outdir``, which
needs a trailing path separator. ``io.chaindump``, ``io.statfile``, and
``io.rfile`` are used directly; relative paths resolve from the working
directory. Check these paths before launching or continuing a run.

Checkpoint files are overwritten without atomic replacement. Read or copy
them after writing has finished, and investigate an unreadable pickle rather
than assuming it is a valid continuation state. The MCMC timing array currently
supports at most 80,000 iterations per invocation.

Monitor a run
--------------

Inspect the job log, status file, and cycle timing file. For example:

.. code-block:: bash

   tail -n 40 my_run.log
   cat /path/to/results/status_ball_my_run.txt
   tail -n 10 /path/to/results/runtimes_my_run.dat

Use the actual paths generated by your driver. The status file is updated
each sampling iteration and reports the current iteration, walker positions,
and acceptance fractions. Loading opacities, initialization, and separate
burn-in can precede these updates. Check the earliest job-log error and
scheduler state if progress stops.

The status field labelled ``Reduced Chi2`` is calculated from log posterior;
it is not conventional reduced chi-squared. Acceptance fractions indicate
proposal behaviour, not convergence. Inspect traces, effective sample sizes,
and posterior predictive residuals before using samples scientifically.
See Tutorial 4 in :doc:`tutorials` and :doc:`priors_likelihood`.

Continue MultiNest sampling
---------------------------

MultiNest uses its native resume files and the output prefix
``io.outdir + io.runname``. The runner passes ``model.resume`` to MultiNest;
it defaults to ``True``, so relaunching the same driver continues from the
native files if they exist. Set ``model.resume = False`` to start again under
the same prefix. ``model.fresh`` and ``io.chaindump`` belong to the MCMC
workflow. Continuing MultiNest requires the original native files and a
compatible unchanged setup. Use a new output prefix for a new analysis, and
consult :doc:`priors_likelihood` before comparing sampler results or evidence.

.. note::

   Before November 2026 the runner always passed ``resume=True`` and ignored
   ``model.resume``. Drivers that set ``model.resume = False`` now really do
   start again and overwrite the native files under that prefix.

After sampling, only MPI rank 0 reads the MultiNest output and prints the
evidence and parameter summary. With ``io.make_arg_pickle = 1``, every rank
exits after rank 0 has written the setup pickles, without sampling.

Continue nautilus sampling
--------------------------

nautilus writes a checkpoint to ``<outdir><runname>_nautilus.h5`` and also
honours ``model.resume``. Delete that file or change ``runname`` whenever the
retrieval setup changes: nautilus does not check that a checkpoint belongs to
the same problem. See :doc:`nautilus`.

For build, input, numerical, or MPI failures, see :doc:`troubleshooting`.
