import numpy as np
from scipy.stats import binned_statistic
from forward_model.build.bbconv import prism
from forward_model.build.bbconv import convfwhm
from forward_model.build.bbconv import convr
from collections import namedtuple
from rotBroadInt import rot_int_cmj as rotBroad   
from scipy.special import ndtr

def region_indices(args_instance):
    """[(logf_flag, scale_flag, indices), ...] for the R-file regions.

    Computed once and cached on args_instance; recomputed if logf_flag or
    scales are replaced. Same result as recomputing np.unique each call.
    """
    logf = args_instance.logf_flag
    scales = args_instance.scales
    cache = getattr(args_instance, "_region_cache", None)
    if cache is None or cache[0] is not logf or cache[1] is not scales:
        region_flags = np.unique(np.vstack((logf, scales)).T, axis=0)
        regions = [(lf, sf, np.where((logf == lf) & (scales == sf)))
                   for lf, sf in region_flags]
        cache = (logf, scales, regions)
        args_instance._region_cache = cache
    return cache[2]


_ROT_BROAD = {}


def _rot_broad(args_instance):
    """Rotational broadening: the JAX version (all 500 disk bins on the
    device) when the JAX backend runs on a GPU, otherwise rotBroadInt (the
    JAX version is slower than NumPy on a CPU). $BREWSTER_JAX_ROTBROAD=1/0
    forces it on/off with the JAX backend."""
    if getattr(args_instance, "backend", "fortran") != "jax":
        return rotBroad
    import os
    env = os.environ.get("BREWSTER_JAX_ROTBROAD", "").strip()
    if env not in _ROT_BROAD:
        if env in ("0", "1"):
            use = env == "1"
        else:
            import jax
            use = jax.default_backend() == "gpu"
        if use:
            from forward_model.backends import jax_rotbroad
            _ROT_BROAD[env] = jax_rotbroad.rot_int_cmj
        else:
            _ROT_BROAD[env] = rotBroad
    return _ROT_BROAD[env]


def _conv_R(args_instance):
    """Convolution routine for this run: on the device for the JAX backend."""
    if getattr(args_instance, "backend", "fortran") == "jax":
        from forward_model.backends import jax_conv
        return jax_conv.conv_non_uniform_R
    return conv_non_uniform_R


def pixel_edges(obs_wl):
    """(lower, upper) wavelength edges of each observed pixel.

    Edges are halfway between neighbouring pixels. Where the spacing on one
    side is more than 1.5 times that on the other (a detector gap, or the
    ends of the spectrum) the pixel is taken to be symmetric, using the
    spacing on the near side.
    """
    w = np.asarray(obs_wl, dtype=float)
    if w.ndim != 1 or w.size < 2 or np.any(np.diff(w) <= 0):
        raise ValueError("pixel edges need at least 2 increasing wavelengths")
    d = np.diff(w)
    left = np.concatenate(([d[0]], d))       # spacing to the previous pixel
    right = np.concatenate((d, [d[-1]]))     # spacing to the next pixel
    half_lo = np.where(left > 1.5 * right, right, left) / 2
    half_hi = np.where(right > 1.5 * left, left, right) / 2
    return w - half_lo, w + half_hi


def _pixel_edges(args_instance):
    """pixel_edges of the observed spectrum, cached on args_instance."""
    obs_wl = args_instance.obspec[0, :]
    cache = getattr(args_instance, "_pixel_edge_cache", None)
    if cache is None or cache[0] is not obs_wl:
        cache = (obs_wl, pixel_edges(obs_wl))
        args_instance._pixel_edge_cache = cache
    return cache[1]


def _pixelized(args_instance):
    return bool(getattr(args_instance, "pixelized_lsf", False))


def proc_spec(inputspec,theta,re_params, args_instance, do_scales=True,do_shift=True,do_conv=True):

    """
    Apply wavelength shifts, rotational broadening, instrumental convolution,
    and optional scaling to a model spectrum.

    This function takes a high-resolution model spectrum and maps it into the
    observed space by:
      1. Applying wavelength shifts (delta-lambda and/or radial velocity)
      2. Applying rotational broadening (vsini)
      3. Convolving with the instrumental line-spread function
      4. Applying multiplicative scale factors

    Parameters
    ----------
    inputspec : ndarray, shape (2, N)
        Input model spectrum with:
        - inputspec[0, :] = wavelength array
        - inputspec[1, :] = flux array

    theta : array_like
        Current parameter vector.

    re_params : object
        Retrieval parameter container defining parameter ordering.

    args_instance : object
        configuration containing observational spectrum, resolution
        information, and region flags.

    do_scales : bool, optional
        If True, apply multiplicative scale parameters (default: True).

    do_shift : bool, optional
        If True, apply wavelength shifts and rotational broadening (default: True).

    do_conv : bool, optional
        If True, apply Instrumental convolution on modelspec (default: True).

    Returns
    -------
    wave_obs : ndarray, shape (Nobs,)
        Observed wavelength grid (copied from args_instance.obspec).

    outspec : ndarray, shape (Nobs,)
        Processed model spectrum on the observed grid.
    """

    import utils

    all_params,all_params_values =utils.get_all_parametres(re_params.dictionary)
    params_master = utils.params_namedtuple(tuple(all_params))
    params_instance = params_master(*theta)

    modspec = None 

    # ------------------------------------------------------------------
    # Step 1: Apply wavelength shifts and rotational broadening
    # ------------------------------------------------------------------
    if do_shift == True:

        # --- Constant wavelength offset (delta-lambda) ---
        if hasattr(params_instance, "dlambda"):
            dlam = params_instance.dlambda
            modspec = np.empty_like(inputspec)
            modspec[0,:] =  inputspec[0,:] + dlam
            modspec[1,:] =  inputspec[1,:]

        # --- Radial velocity Doppler shift ---
        if hasattr(params_instance, "vrad"):
            vrad = params_instance.vrad
            dlam = inputspec[0,:] * vrad/3e5
            
            if modspec is not None:
                modspec[0,:] = modspec[0,:] + dlam
            else:
                modspec = np.empty_like(inputspec)
                modspec[0,:] = inputspec[0,:] + dlam
                modspec[1,:] = inputspec[1,:]

        # --- Rotational broadening ---
        if hasattr(params_instance, "vsini"):
            vsini = params_instance.vsini
            rotspec = _rot_broad(args_instance)(modspec[0],modspec[1],vsini)
            modspec[1,:] = rotspec
    

    else:
        # No shifting or broadening requested
        modspec=inputspec

    # ------------------------------------------------------------------
    # Step 2: Instrumental convolution and regional scaling
    # ------------------------------------------------------------------

    if args_instance.fwhm is not None:
        # Use convolution for Spex
        if do_conv == True:
            # A retrieved resolution scale multiplies R, i.e. divides the FWHM.
            res_scale = getattr(params_instance, "resolution_scale", 1.0)
            fwhm = args_instance.fwhm / res_scale
            if _pixelized(args_instance):
                # FWHM = fwhm pixels, then averaged over each pixel.
                lo, hi = _pixel_edges(args_instance)
                obs_wl = args_instance.obspec[0, :]
                R_pix = obs_wl / (args_instance.fwhm * (hi - lo))
                outspec = _conv_R(args_instance)(modspec[1, :], modspec[0, :], R_pix,
                                                 obs_wl, edges=(lo, hi), scale=res_scale)
            else:
                outspec= prism_non_uniform(args_instance.obspec,modspec,fwhm)
            wave=args_instance.obspec[0,:]
        else:
            outspec= modspec[1,:]
            wave=modspec[0,:]


    else:
        if do_conv == True:
            wave=args_instance.obspec[0,:]
            # Non-uniform resolution using user-supplied R file
            outspec= np.zeros_like(args_instance.obspec[1,:])
            conv_R = _conv_R(args_instance)
            # Retrieved resolution scale (Retrieval_params(retrieve_resolution=True)):
            # applies to the spectroscopic resolving power, not to binned points.
            res_scale = getattr(params_instance, "resolution_scale", 1.0)
            edges = _pixel_edges(args_instance) if _pixelized(args_instance) else None

            # R-file regions (unique [logf, scales] flag pairs), cached
            for logf_flag_val, scale_flag_val, or_indices in region_indices(args_instance):
                obs_wl_i = args_instance.obspec[0, :]

                R_i = args_instance.R[or_indices]
                wl_i = obs_wl_i[or_indices]
                edges_i = None if edges is None else (edges[0][or_indices], edges[1][or_indices])

                if getattr(args_instance, 'conv_mode', None) is None:
                    # Four-column R files contain spectroscopic resolving powers.
                    spec_i = conv_R(modspec[1, :], modspec[0, :], R_i, wl_i, edges=edges_i,
                                    scale=res_scale)
                else:
                    conv_value = args_instance.conv_mode[or_indices]
                    spec_i = np.zeros_like(wl_i)
                    spectroscopy = conv_value == 0
                    if np.any(spectroscopy):
                        spec_i[spectroscopy] = conv_R(
                            modspec[1, :], modspec[0, :], R_i[spectroscopy], wl_i[spectroscopy],
                            edges=None if edges_i is None else
                            (edges_i[0][spectroscopy], edges_i[1][spectroscopy]),
                            scale=res_scale
                        )
                    for j in np.flatnonzero(conv_value == 1):
                        spec_i[j] = conv_binning_values(
                            modspec[1, :], modspec[0, :], R_i[j:j+1], wl_i[j:j+1]
                        )[0]

                if do_scales==True and scale_flag_val > 0:
                    # IF THERE ARE SCALE PARAMETERS
                        scale_name = f"scale{int(scale_flag_val)}"
                        if scale_name in params_instance._fields:
                            scale_value = getattr(params_instance, scale_name)
                            spec_i = scale_value * spec_i
                    
                outspec[or_indices] = spec_i 
            
        else:
            outspec= modspec[1,:]
            wave=modspec[0,:]

    return wave,outspec 
   
   

#**************************************************************************

# This hides the fortran convolution code so it works nicely with rest of
# code

#**************************************************************************

def prism_non_uniform(obspec,modspec,resel):

    if np.isnan(modspec[1]).any():
        # all NaN, as the Fortran gives (whole-grid sums), without the cost
        return np.full(np.shape(obspec)[1], np.nan)
    fluxout = prism(np.asfortranarray(obspec),np.asfortranarray(modspec),resel)[0:obspec[0,:].size]

    return fluxout


def conv_uniform_FWHM(obspec,modspec,fwhm):

    fluxout = convfwhm(np.asfortranarray(obspec),np.asfortranarray(modspec),fwhm)[0:obspec[0,:].size]
    
    return fluxout


        

def conv_uniform_R(obspec,modspec,R):

    fluxout = convr(np.asfortranarray(obspec),np.asfortranarray(modspec),R)[0:obspec[0,:].size]
    
    return fluxout
    
def conv_binning_values(model_flux, model_wl, BW, obs_wl):
    """
    Convolve a model spectrum with a wavelength-dependent band width onto the observed wavelength grid

    Parameters:
    - model_flux: 1D array of model flux values
    - model_wl: 1D array of model wl values
    - obs_wl: 1D array of observed center wl values
    - BW: 1D array of band-width values (for the obs_wl grid)

    Returns: 
    - convolved_flux: 1D array of convolved flux values on the obs_wl grid
    """

    # create the array for the convolved flux

    convolved_flux = np.zeros_like(obs_wl)

    # Calculate the upper and lower bounds, while also removing NaN values
    lw = (obs_wl - BW/2)
    up = (obs_wl + BW/2)
    
    lw1 = lw[~np.isnan(lw)]
    up1 = up[~np.isnan(up)]
    centers = obs_wl[~np.isnan(obs_wl)]

    # Creating bins 
    bin_edges = np.concatenate(([lw1[0]], up1))

    # Calculate Mean Flux for each channel
    convolved_flux, _, _ = binned_statistic(model_wl, model_flux, statistic='mean', bins=bin_edges)

    return convolved_flux


def _gaussian_average(model_flux, model_wl, center, sigma):
    weights = np.exp(-((model_wl - center) ** 2) / (2 * sigma ** 2))
    total = np.sum(weights)
    weights /= total
    return np.sum(model_flux * weights), total


def pixel_lsf_weights(model_wl, lo, hi, sigma):
    """Gaussian LSF (sigma) averaged over the pixel [lo, hi], at model_wl.

    Phi((x - lo)/sigma) - Phi((x - hi)/sigma), written so that neither tail
    loses precision to cancellation.
    """
    u = (model_wl - lo) / sigma
    v = (model_wl - hi) / sigma
    return np.where(model_wl < 0.5 * (lo + hi), ndtr(u) - ndtr(v), ndtr(-v) - ndtr(-u))


def _pixel_average(model_flux, model_wl, lo, hi, sigma):
    weights = pixel_lsf_weights(model_wl, lo, hi, sigma)
    total = np.sum(weights)
    weights /= total
    return np.sum(model_flux * weights), total


def _lsf_average(model_flux, model_wl, i, center, sigma, edges):
    if edges is None:
        return _gaussian_average(model_flux, model_wl, center, sigma)
    return _pixel_average(model_flux, model_wl, edges[0][i], edges[1][i], sigma)


def conv_non_uniform_R(model_flux, model_wl, R, obs_wl, edges=None, scale=1.0):
    """Convolve a model spectrum onto observed wavelengths at variable resolving power.

    The LSF is a Gaussian with FWHM = obs_wl / (R * scale) (scale: a
    retrieved resolution scale, resolution_scale). With edges=(lower, upper)
    pixel edges it is also averaged over each pixel (a post-pixelized LSF,
    for undersampled data); R is then the resolution before pixelization.
    """
    model_flux = np.asarray(model_flux)
    model_wl = np.asarray(model_wl)
    R = np.asarray(R)
    if scale != 1.0:
        R = R * scale
    obs_wl = np.asarray(obs_wl)
    if edges is not None:
        edges = (np.asarray(edges[0], dtype=float), np.asarray(edges[1], dtype=float))
        if edges[0].shape != obs_wl.shape or edges[1].shape != obs_wl.shape:
            raise ValueError("pixel edges must match obs_wl")
    convolved_flux = np.zeros_like(obs_wl)
    if model_flux.size and np.isnan(model_flux).any():
        # A NaN anywhere in the model (e.g. layers far below the line-list
        # temperatures) reaches every point through the whole-grid averages
        # used for non-finite input: the result is all NaN. Return that at
        # once instead of ~2 s of whole-grid averages per call.
        convolved_flux[:] = np.nan
        return convolved_flux
    window_bounds = None

    # A slightly wider window than the 8-sigma profiling prototype gives
    # additional headroom for spectra with deep features and for sparse grids.
    sigma_limit = 10.0
    if (model_wl.ndim == 1 and model_wl.size and model_flux.shape == model_wl.shape
            and obs_wl.ndim == 1 and np.issubdtype(obs_wl.dtype, np.floating)
            and R.shape == obs_wl.shape
            and np.all(np.isfinite(model_wl)) and np.all(model_wl[1:] >= model_wl[:-1])
            and np.all(np.isfinite(model_flux))
            and np.all(np.isfinite(obs_wl)) and np.all(obs_wl > 0)
            and np.all(np.isfinite(R)) and np.all(R > 0)):
        sigmas = (obs_wl / R) / 2.355
        lo, hi = (obs_wl, obs_wl) if edges is None else edges
        lower = np.searchsorted(model_wl, lo - sigma_limit * sigmas, side="left")
        upper = np.searchsorted(model_wl, hi + sigma_limit * sigmas, side="right")
        window_bounds = lower, upper
        peak_flux = np.max(np.abs(model_flux.astype(np.result_type(model_flux, float), copy=False)))
        tail_weight = np.exp(-0.5 * sigma_limit ** 2) if edges is None else ndtr(-sigma_limit)

    for i, center in enumerate(obs_wl):
        sigma = (center / R[i]) / 2.355
        if window_bounds is not None:
            first, last = window_bounds[0][i], window_bounds[1][i]
            if 0 < last - first < model_wl.size:
                window = slice(first, last)
                flux, weight = _lsf_average(model_flux[window], model_wl[window], i, center, sigma, edges)
                # Bound the change from discarded samples, including the change
                # in normalization. Fall back on sparse grids or when far-away
                # high flux or cancellation can make the tails important.
                omitted = (model_wl.size - (last - first)) * tail_weight
                if (peak_flux + abs(flux)) * omitted <= 1e-12 * abs(flux) * weight:
                    convolved_flux[i] = flux
                    continue
        convolved_flux[i], _ = _lsf_average(model_flux, model_wl, i, center, sigma, edges)

    return convolved_flux
