# Forward-model validation cases

Groundwork for the optional GPU (JAX) forward-model backend. Everything here
runs without the shared `Linelists/` or `Clouds/` folders.

## Contents

| File | Purpose |
|---|---|
| `cases.py` | Builds synthetic but physically shaped inputs for `marv` (synthetic line list and Mie tables, real `data/CIA_DS_aug_2015.dat`) and runs the Fortran model. |
| `test_marv_diag.py` | Checks `marv_diag` gives exactly the same output as `marv`, and that the intermediate arrays make sense. |
| `make_references.py` | Saves Fortran reference outputs (spectra and intermediate arrays) as `.npz`, for machines without the Fortran build. |
| `../../benchmarks/profile_forward.py` | Wall-clock timing for each stage, at any R or wavelength range. |
| `../../benchmarks/profile_likelihood.py` | Times the whole likelihood (`lnlike`) for a realistic retrieval set-up (L dwarf-like, Mie clouds, R-file), split into modelspec's Python, the forward model, `proc_spec` (convolution) and the rest. Synthetic or real opacities. |
| `../../benchmarks/profile_jax_stages.py` | Times each stage of the JAX forward model on the device (lines, CIA, Rayleigh, H⁻, clouds, RT, the fused chunk, the whole call), with a sweep of the XLA RT's scan unroll factor (`$BREWSTER_JAX_UNROLL`) and of the Pallas RT kernel's block size. Optional JAX profiler trace. `benchmarks/gpu_rt_kernel_slurm.sh` runs it, the likelihood profile and the throughput test on a UH A100. |
| `../../benchmarks/throughput_ranks.py` | Likelihoods per second with several MPI ranks sharing one GPU (`mpirun -np N`). `benchmarks/gpu_stages_ranks_slurm.sh` runs both on a UH A100. |
| `../../benchmarks/profile_backends.py` | Times Fortran against JAX (GPU if available), checks they agree, and sweeps chunk sizes. Comes with a SLURM GPU example. |
| `../test_rotbroad.py` | Checks the JAX rotational broadening (`forward_model/backends/jax_rotbroad.py`, used by `proc_spec` with the JAX backend on a GPU) against `rotBroadInt.rot_int_cmj`. |
| `../test_convolution.py` | Checks the JAX instrumental convolution (`forward_model/backends/jax_conv.py`, used by `proc_spec` when `backend="jax"`) against `specops.conv_non_uniform_R`, including its fall-backs, and the cached R-file regions. |
| `test_jax_backend.py` | Checks the JAX backend (both two-stream solvers: XLA and the Pallas kernel, the latter through the Pallas interpreter on CPU) against the Fortran at every stage (layer quantities, each opacity, clouds, two-stream RT, photospheres, contribution function), plus chunking and gas-name handling. Skipped if JAX isn't installed. |
| `test_backends.py` | Checks the backend interface: the registry, per-process caching, and that the Fortran backend matches `marv` exactly. |
| `../test_get_opacities.py` | Checks the vectorised `utils.get_opacities` against the original loops. |

## Cases

`clear`, `clear_bff` (H⁻ bound-free/free-free and H2⁻ free-free), `clear_hot_cold` (T profile runs off both ends of the line-list T grid), `mie_lognormal`, `mie_hansen_grey` (Hansen Mie cloud plus a power-law cloud), `patchy` (2 patches), `mie_ascending` (Mie table in the other wavelength order).

## `marv_diag`

`forwardmodel.marv_diag` takes the same arguments as `marv`, plus four arrays it fills in place:

- `diag_opd(7, npatch, nlayers, nwave)`: opacities just before RT, in this order: lines, CIA, Rayleigh, H⁻ bff, cloud extinction, cloud scattering, cloud gg. Pass shape `(1,1,1,1)` to skip this copy.
- `diag_layer(nlayers, 10)`: temp, press, dz, dp, ndens, mu, fH2, fHe, fH, fHmin.
- `diag_tlev(nlayers+1)`: level temperatures used by the RT.
- `diag_time(5)`: wall-clock seconds for setup, lines, continuum, clouds and RT.

`marv` itself is unchanged: its output is bit-identical to the previous build for every case.

## Running

```bash
./build
python -m pytest -q tests
python -m tests.forward_model.make_references --outdir tests/forward_model/refs
python -m benchmarks.profile_forward --R 100000 --w1 3 --w2 18 --ngas 10 --case mie_lognormal
```

## Behaviour of the Fortran code found while building these cases

1. **H⁻ bound-free carry-over bug (fixed on `BB_speedups`).** In `get_hmbff`, `tauhmbf` was never reset, so every hot layer after the first carried the previous layer's short-wavelength bound-free optical depth into all wavelengths beyond 1.642 µm. Effect on the check_brewster L dwarf case: the model flux rises by up to 2.4% between 1.64 and 2 µm (mean +0.7%), and by up to 0.6% between 2 and 2.5 µm. The mean absolute difference from the stored benchmark goes from 0.47% to 0.63%, so the check still passes. The benchmark spectrum was generated with the bug, so it could be regenerated.
2. **Mie wavelength order.** The rebinning in `cloudcalcs` interpolates correctly only when wavenumber increases along the Mie grid, i.e. wavelength decreases. The real `.mieff` pickles are stored that way. The `mie_ascending` case tests the other order, where the code extrapolates between neighbouring points (up to 0.7% difference). A port only needs to match the Fortran in that case.
3. **OpenMP is not active in retrievals.** `run_RT` has an `!$OMP` directive, but retrieval builds don't use `-fopenmp`. Multi-threading is only an option for post-processing.
4. **Faster cloud rebinning (`BB_speedups`).** `cloudcalcs` now finds the Mie-to-working-grid interpolation indices once per call instead of once per layer. Output is bit-identical. The cloud step drops from ~0.96 s to ~0.03 s at R100k over 3–4.5 µm.
5. **CH4 was never recognised by name (fixed on `BB_speedups`).** `main_mod` includes CH4 in Rayleigh scattering and H2-CH4 CIA only when `trim(gasname) == "ch4"`. The old `utils.get_gasdetails` passed the names as a `(ngas, 10)` character array from `np.empty`, so the bytes after each name were uninitialised memory. f2py also doesn't pass a 2-D character array as one name per row. Either way, the match never succeeded. Names are now a blank-padded `'S15'` array (`utils.fortran_gasnames`). Effect on check_brewster: at most 0.015% on the T dwarf (1–1.3 µm), and <3e-7 on the L dwarf. The JAX backend follows the Fortran for every name format (`jax_prep.fortran_names`).
