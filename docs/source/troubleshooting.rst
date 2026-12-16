Troubleshooting
===============

Common messages
---------------

The checks below were added so that configuration and numerical problems
stop with a message instead of producing silently wrong spectra. Fix the
cause rather than removing the check.

``Invalid cloud geometry ... Use 'deck' or 'slab'``
   A non-clear cloud has a ``cloud_type`` other than ``deck`` or ``slab``.
   See :doc:`model_components/clouds`.

``Invalid cloud label ...`` or ``Unrecognised cloud type name ...``
   An internal cloud identifier could not be parsed. Check that ``cloud_name``,
   ``cloud_type``, ``cloudpatch_index``, and ``particle_dis`` have one entry per
   cloud and that Mie cloud names match their optical-data files
   (for example ``"Fe.mieff"`` for ``Fe.mieff.pic``).

``Mie file ... has a different wavelength/radius grid ...``
   All Mie clouds in one run must share one wavelength and radius grid.
   Use optical-data files computed on the same grid.

``... no log(sigma) unit information found`` / ``unrecognised log(sigma) units``
   An HDF5 opacity table does not declare its unit. Add a ``log_sigma_units``
   or ``Units`` attribute after checking the table's real unit; see
   :doc:`model_components/opacities`.

``CH4 not identified in gas list ...`` (warning)
   No gas name is recognised as the main CH4 isotopologue, so CH4 Rayleigh
   scattering and H2–CH4 CIA are omitted. Rename the gas to ``ch4``,
   ``12ch4``, or ``12C1H4`` if it is methane.

``R-file ...: logf_flag value(s) [...] cover no observed data points`` (warning)
   A tolerance or scale region in the R file does not contain any observed
   wavelength after the nearest-row mapping. Check region boundaries and flag
   numbering; see :doc:`observations_instruments`.

``PT7 parameter ... requires an explicit Multinest_prior`` and related PT7 errors
   For MultiNest and nautilus, type-7 temperatures need explicit uniform
   priors whose upper bounds allow the ordered profile; see
   :doc:`priors_likelihood`.

``Brewster forward model: gas fractions sum to more than 1``
   With ``do_bff=1``, a very hot layer has H, H-minus, and electron fractions
   that, with the trace gases, exceed unity. The run stops. Review the P–T
   priors; see :doc:`model_components/gases`.

A retrieval stops making progress without an error
   An exception in the likelihood on an MPI worker can leave the schwimmbad
   pool waiting rather than ending the job. Look for a Python traceback in
   the job log, and check the status or progress output described in
   :doc:`running_restarting_monitoring`.

Reporting a problem
-------------------

For help or to report a problem, visit the
`GitHub Issues page <https://github.com/fwang23nh/brewster_v2/issues>`_.
Please include the error message, relevant configuration, the diagnostics block
printed by ``./build`` for build problems, and steps to reproduce the problem.
