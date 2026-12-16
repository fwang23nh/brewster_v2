Nested sampling with nautilus
=============================

``samplemode="nautilus"`` runs a retrieval with the
`nautilus <https://nautilus-sampler.readthedocs.io/en/stable/>`_ nested
sampler, as an alternative to MultiNest. nautilus uses neural-network bounds
and often needs fewer likelihood calls than MultiNest. It does not make an
individual forward-model call faster: check how many calls MultiNest needed,
and how long one call takes, before expecting a speed-up.

Relation to MultiNest
---------------------

nautilus samples the same probability model as MultiNest:

* The parameter vector, including the retrieved mass ``M`` and radius ``R``,
  is the same, and every ``Multinest_prior`` specification is used unchanged.
* The prior transform is the existing unit-cube transform in
  ``Priors.Priors``.
* The prior terms that MultiNest evaluates inside ``test_module.lnlike`` are
  applied identically: the type-1 smoothing density and the type-4 and
  type-7 (non-inversion) temperature checks.

Read :doc:`priors_likelihood` for these conventions and for the differences
from the MCMC prior. An existing MultiNest driver needs only the sampler
settings below.

Installation
------------

Install nautilus in the retrieval environment:

.. code-block:: bash

   pip install nautilus-sampler

Checkpointing also uses ``h5py``, which is in ``requirements.txt``. nautilus is
imported only inside the nautilus branch of ``retrieval_run.py``, so MCMC and
MultiNest runs do not need it. The runner still imports emcee and PyMultiNest at
module level, so these must also be importable for a nautilus run.

Driver settings
---------------

Copy an existing MultiNest driver and change the sampler block:

.. code-block:: python

   samplemode = "nautilus"

   model_config_instance = utils.ModelConfig(samplemode, do_fudge, cloudpath=cloudpath)
   # ... dist, xlist, xpath, do_bff etc. as before ...
   model_config_instance.n_live = 2000               # live points
   model_config_instance.n_batch = 510               # likelihood calls per batch
   model_config_instance.n_networks = 4              # neural networks per bound
   model_config_instance.f_live = 0.01               # exploration stopping fraction
   model_config_instance.n_eff = 10000               # target effective sample size
   model_config_instance.discard_exploration = True  # unbiased posterior and evidence
   model_config_instance.resume = True               # continue from an existing checkpoint
   model_config_instance.update_dictionary()

   re_params = utils.Retrieval_params(samplemode=samplemode, ...)  # as before

These values are the ``ModelConfig`` defaults except ``n_batch``, whose
default ``None`` lets nautilus choose the smallest multiple of the number of
MPI workers that is at least 100. MultiNest settings such as
``n_live_points``, ``sampling_efficiency``, and ``evidence_tolerance`` are
ignored in this mode. Set priors through ``Multinest_prior``, exactly as for
MultiNest.

.. list-table:: nautilus settings
   :header-rows: 1
   :widths: 22 78

   * - Setting
     - Meaning
   * - ``n_batch``
     - Points proposed and evaluated together before the sampler updates.
       Use a multiple of the number of workers (MPI ranks minus one), for
       example 255 or 510 on a 256-rank job, so no worker sits idle at the
       end of a batch. Keep it well below ``n_live``: points in one batch all
       come from the same bound.
   * - ``n_live``
     - Points used to train each new bound. More live points give better
       bounds in many dimensions at the cost of more likelihood calls. It is
       not comparable with MultiNest's ``n_live_points``. 2000–3000 is a
       reasonable starting point for about 30 parameters; increase it if
       repeated runs disagree.
   * - ``n_networks``
     - Number of neural networks combined in each bound. More networks give a
       more reliable region but take longer to train.
   * - ``f_live``
     - Exploration stops once the live set is estimated to hold less than
       this fraction of the evidence. ``0.01`` is a much stricter rule than
       MultiNest's ``evidence_tolerance = 0.5``.
   * - ``n_eff``
     - Sampling continues until the weighted posterior has this many
       effective samples, counted after exploration points are discarded.
   * - ``discard_exploration``
     - Drops points drawn from bounds that were later refined. Keep ``True``
       for an unbiased posterior and evidence.

The log shows ``f_live`` decreasing during exploration and ``N_eff`` increasing
during sampling when ``model.verbose`` is ``True``.

Running
-------

Launch the driver in the same way as an MCMC or MultiNest run:

.. code-block:: bash

   export OMP_NUM_THREADS=1
   mpiexec -n 256 python my_nautilus_driver.py

Do not use ``python -m mpi4py.futures``, although the nautilus documentation
recommends it. Every Brewster rank must run the driver so that
``settings.runargs`` and the shared-memory opacity arrays exist on every
worker. The runner therefore uses the schwimmbad ``MPIPool``, as for MCMC.
Rank 0 runs the sampler, applies the prior transform, and trains the
networks; the other ranks evaluate ``lnlike``.

Checkpointing and outputs
-------------------------

The sampler state is saved to ``<outdir><runname>_nautilus.h5`` after each
shell during exploration and after each batch during sampling.

* ``model.resume = True``: a new job with the same driver continues from the
  file, so a long retrieval can be split over several queue jobs. Restarting
  a finished run repeats no likelihood calls and rewrites the outputs.
* ``model.resume = False``: the checkpoint is overwritten and the run starts
  from scratch.

nautilus does not check that a checkpoint belongs to the same problem. Delete
the ``.h5`` file, or change ``runname``, whenever gases, priors, P–T type,
clouds, data, or wavelength range change.

At the end, rank 0 writes ``<outdir><runname>_nautilus_posterior.pic``, a
dictionary with these keys:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Key
     - Contents
   * - ``param_names``
     - Parameter names in parameter-vector order.
   * - ``points``
     - Weighted posterior samples in physical units, shape
       ``(n_samples, n_params)``.
   * - ``log_w``
     - Unnormalized log weights of ``points``.
   * - ``log_l``
     - Log likelihood of ``points``, including the type-1 smoothing term.
   * - ``points_equal_weight``, ``log_l_equal_weight``
     - An equal-weight resample and its log likelihood, for quick looks.
   * - ``log_z``
     - Log evidence.
   * - ``n_eff``, ``n_like``
     - Effective sample size and total number of likelihood calls.

Use the weighted samples for reported values:

.. code-block:: python

   import pickle
   import numpy as np

   with open(outdir + runname + "_nautilus_posterior.pic", "rb") as handle:
       res = pickle.load(handle)
   names = res["param_names"]
   w = np.exp(res["log_w"] - np.max(res["log_w"]))
   w = w / np.sum(w)

   i = names.index("M")  # mass in Jupiter masses
   mean = np.sum(w * res["points"][:, i])
   std = np.sqrt(np.sum(w * (res["points"][:, i] - mean) ** 2))

For corner plots, pass ``weights=w`` to ``corner`` or use
``points_equal_weight``; the equal-weight resample is a degraded version of
the weighted posterior. The post-processing templates in :doc:`postprocessing`
do not yet read nautilus output.

Caveats and validation status
-----------------------------

* nautilus reports ``log_z`` without an uncertainty. Use repeated runs before
  comparing evidences.
* For type-1 P–T profiles the smoothing term sits inside the likelihood for
  both nested samplers, so ``log_z`` is not comparable with other P–T types.
* An exception raised in ``lnlike`` on a worker leaves the MPI pool waiting
  rather than stopping the job (schwimmbad behaviour, as for MCMC). If a job
  stops progressing, look for a Python traceback in the log.
* Network training on rank 0 grows with the number of parameters; check its
  cost in the first run's log.

The implementation has been tested for identical parameter vectors and prior
transforms between MultiNest and nautilus, and on an MPI toy problem with a
known evidence, including resuming from a checkpoint. A full Brewster
retrieval compared side by side with MultiNest on the same target (posteriors,
``log_z``, number of likelihood calls, wall time) has **not** yet been done.
Do that comparison before using nautilus for production retrievals.
