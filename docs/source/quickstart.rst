Quickstart: generate a spectrum
===============================

Follow :doc:`Tutorial 2: Generate a spectrum
<tutorials/Brewster_v2_Tutorial_2_Make_a_Spectrum>` for the worked example.
The notebook contains the configuration, parameter initialization, forward-model
calls, instrumental processing, and plotting code in one place.

Before you start
----------------

Complete :doc:`installation`, including the Fortran build. Download the gas
and cloud tables selected in the notebook and update their paths for your
installation. The current Tutorial 2 example uses a cloudy atmosphere with
water and methane; it requires the selected Mie-cloud optical data as well as
the gas tables and supplied observation and response files.

Open the notebook from within the Brewster repository and run its repository
path cell before the imports. Run the remaining cells in order in a fresh
kernel. The displayed outputs come from earlier runs and do not establish
that your current setup has been executed.

What to inspect
---------------

Check the ordered parameter list, the generated temperature structure, and
the native and instrument-processed spectra. Confirm finite model flux,
consistent flux units, and wavelength coverage for all observations and
convolution kernels. The random initialized atmosphere is illustrative;
agreement with the observations is not expected.

For data and response-file preparation, see :doc:`observations_instruments`.
For atmospheric parameterizations, see :doc:`model_components/index`.

Next step
---------

Continue with :doc:`first_retrieval` once you can generate and inspect a
spectrum. Review :doc:`priors_likelihood` before choosing initialization and
prior settings for a retrieval.
