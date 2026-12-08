import pyuvdata
import numpy as np
import bdsf
from calico import calibration_wrappers
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import EarthLocation
import astropy.units as u
import time
import os
import json
import shutil
import tempfile


def get_pixel_az_za(x_pix, y_pix, header):

    wcs_cel = WCS(header).celestial
    ny, nx = header["NAXIS2"], header["NAXIS1"]

    crpix1, crpix2 = header["CRPIX1"] - 1, header["CRPIX2"] - 1
    cd = wcs_cel.pixel_scale_matrix

    y_idx, x_idx = np.mgrid[0:ny, 0:nx]
    dx = x_pix - crpix1
    dy = y_pix - crpix2
    xi = cd[0, 0] * dx + cd[0, 1] * dy
    eta = cd[1, 0] * dx + cd[1, 1] * dy

    az = np.degrees(np.arctan2(eta, -xi)) % 360.0

    R = 180.0 / np.pi
    r = np.sqrt(xi**2 + eta**2)
    za = np.degrees(np.arcsin(r * np.pi / 180))

    return az, za


def get_horizon_sources(fits_path):

    img = bdsf.process_image(
        fits_path,
        thresh_pix=10,  # Default is 5, increase to get only the brightest sources
    )

    x_pixels = np.full(len(img.gaussians), np.nan)
    y_pixels = np.full(len(img.gaussians), np.nan)
    total_flux = np.full(len(img.gaussians), np.nan)
    fwhm_maj = np.full(len(img.gaussians), np.nan)
    for source_ind, source in enumerate(img.gaussians):
        x_pixels[source_ind] = source.centre_pix[0]
        y_pixels[source_ind] = source.centre_pix[1]
        total_flux[source_ind] = source.total_flux
        fwhm_maj[source_ind] = source.size_sky[0]  # Fit major axis FWHM, degrees

    with fits.open(fits_path) as hdul:
        header = hdul[0].header
    az_vals, za_vals = get_pixel_az_za(x_pixels, y_pixels, header)
    horizon_source_inds = np.where((za_vals > 85) + ~np.isfinite(za_vals))

    az_vals, za_vals = get_pixel_az_za(
        x_pixels[horizon_source_inds], y_pixels[horizon_source_inds], header
    )
    horizon_fluxes = total_flux[horizon_source_inds]
    horizon_fwhms = fwhm_maj[horizon_source_inds]

    return az_vals, horizon_fluxes, horizon_fwhms


def simulate_horizon_sources(uv, source_azimuths, source_fluxes, source_fwhms=None):
    # source_fwhms: pyBDSF-fit major axis FWHMs in degrees, or None for point
    # sources. Each source is modeled as a 1d Gaussian extended along the
    # horizon (the fit major axis is assumed tangential), which multiplies the
    # point source fringe by a Gaussian taper in the tangential baseline
    # component. In the all-sky orthographic projection the horizon circle has
    # radius 180/pi degrees, so a tangential FWHM of X degrees in the image
    # subtends an azimuth FWHM of X*pi/180 radians.

    Nsources = len(source_azimuths)
    proj_baseline = -1 * uv.uvw_array[:, [0]] * np.cos(
        np.deg2rad(source_azimuths[np.newaxis, :])
    ) + uv.uvw_array[:, [1]] * np.sin(
        np.deg2rad(source_azimuths[np.newaxis, :])
    )  # Shape (Nbls, Nsources)
    wls = 3e8 / uv.freq_array
    baseline_fringe = source_fluxes[np.newaxis, np.newaxis, :] * np.exp(
        2
        * np.pi
        * 1j
        * proj_baseline[:, np.newaxis, :]
        / wls[np.newaxis, :, np.newaxis]
    )  # Shape (Nbls, Nfreqs, Nsources)
    if source_fwhms is not None:
        tangent_baseline = uv.uvw_array[:, [0]] * np.sin(
            np.deg2rad(source_azimuths[np.newaxis, :])
        ) + uv.uvw_array[:, [1]] * np.cos(
            np.deg2rad(source_azimuths[np.newaxis, :])
        )  # Shape (Nbls, Nsources)
        azimuth_stddev = np.deg2rad(np.asarray(source_fwhms)) / (
            2 * np.sqrt(2 * np.log(2))
        )  # Azimuth extent in radians, shape (Nsources,)
        baseline_fringe *= np.exp(
            -2
            * (
                np.pi
                * azimuth_stddev[np.newaxis, np.newaxis, :]
                * tangent_baseline[:, np.newaxis, :]
                / wls[np.newaxis, :, np.newaxis]
            )
            ** 2
        )

    uv_list = []
    for source_ind in range(Nsources):
        uv_new = uv.copy()
        uv_new.data_array[:, :, 0] = baseline_fringe[:, :, source_ind]
        uv_new.data_array[:, :, 1] = baseline_fringe[:, :, source_ind]
        uv_new.data_array[:, :, 2] = 0 + 0 * 1j
        uv_new.data_array[:, :, 3] = 0 + 0 * 1j
        uv_new.flag_array[...] = False
        uv_new.uvw_array[:, 2] = 0

        uv_list.append(uv_new)

    return uv_list

def peel_sources(
    uv,
    source_azimuths,
    source_fluxes,
    source_fwhms=None,  # pyBDSF major axis FWHMs in degrees; None for point sources
    max_source_offset_deg=2,  # Regularization; set both to None to disable
    source_offset_taper_deg=5,
):

    source_sim_list = simulate_horizon_sources(
        uv, source_azimuths, source_fluxes, source_fwhms=source_fwhms
    )
    data_peeled, uvcal_list = calibration_wrappers.peeling_wrapper(
        uv,
        source_sim_list,
        check_vis_ordering=False,
        gain_init_to_vis_ratio=False,
        gain_init_stddev=0,
        min_cal_baseline_lambda=None,
        max_cal_baseline_lambda=None,
        verbose=True,
        max_source_offset_deg=max_source_offset_deg,
        source_offset_taper_deg=source_offset_taper_deg,
        parallel=True,
        n_workers=10,
        lambda_val=0,
        multiscale_peel=True,
        xtol=1e-5,
    )
    return data_peeled


def write_ttcalx_horizon_source_json(
    uv,
    source_azimuths,
    source_fluxes,
    json_path,
    source_fwhms=None,
    gaussian_n_points=5,
    source_elevation_deg=0.0,
    emitter_distance_m=1e9,
):
    """
    Write horizon sources to a TTCalX source file as near-field "RFI" emitters.

    TTCalX does not support az/el coordinates for sky sources, so each horizon
    source becomes a terrestrial emitter at a fixed ITRF position, placed
    emitter_distance_m from the array centre in the source's direction. This
    keeps the source at a fixed azimuth, as in simulate_horizon_sources. The
    distance must be large enough that the wavefront is effectively planar
    (the near-field path error over a baseline b is about b**2 / (2 * distance)).
    The spectrum is flat at source_fluxes, with Stokes I only and no beam, so
    the model has XX = YY = flux and XY = YX = 0. Beam and source
    polarization must be absorbed by full-Jones solutions (peel_mode="zest"
    in peel_sources_ttcalx).

    LIMITATION: TTCalX's near-field emitters are strictly point sources (no
    shape parameters; Gaussian shapes are only supported for far-field RA/Dec
    sky sources). An extended (Gaussian) horizon source is therefore
    approximated by gaussian_n_points point emitters spread in azimuth across
    +/- 1 FWHM, with Gaussian-weighted fluxes that sum to the total flux.
    Note that TTCalX treats every emitter as an independent direction with its
    own gain solve: the components of one Gaussian are NOT grouped under a
    shared solution (TTCalX has no mechanism for that), so this approximation
    adds gaussian_n_points times the solve cost and degrees of freedom, and
    nearby components may partially absorb each other. For a single shared
    solution per extended source, use the calico path
    (peel_sources(..., source_fwhms=...)) instead.

    Parameters
    ----------
    uv : pyuvdata.UVData
        Data, used for the telescope location and frequency channels.
    source_azimuths : array of float
        Source azimuths in degrees, in the convention returned by
        get_pixel_az_za (direction unit vector: east = -cos(az), north = sin(az)).
    source_fluxes : array of float
        Source fluxes in Jy.
    json_path : str
        Output path for the source JSON file.
    source_fwhms : array of float or None
        pyBDSF-fit major axis FWHMs in degrees, assumed tangential to the
        horizon (an image FWHM of X degrees subtends an azimuth FWHM of X
        degrees; see simulate_horizon_sources). If None, or where zero, each
        source is a single point emitter.
    gaussian_n_points : int
        Number of point emitters used to approximate each Gaussian source.
    source_elevation_deg : float
        Elevation of the sources above the local horizon, in degrees.
    emitter_distance_m : float
        Distance of the emitters from the array centre, in meters.
    """

    if hasattr(uv, "telescope") and hasattr(uv.telescope, "location"):  # pyuvdata >= 3
        center_xyz = np.array(
            [
                uv.telescope.location.x.to_value(u.m),
                uv.telescope.location.y.to_value(u.m),
                uv.telescope.location.z.to_value(u.m),
            ]
        )
    else:
        center_xyz = np.array(uv.telescope_location, dtype=float)
    geodetic = EarthLocation.from_geocentric(*center_xyz, unit=u.m).to_geodetic()
    lat = np.deg2rad(geodetic.lat.to_value(u.deg))
    lon = np.deg2rad(geodetic.lon.to_value(u.deg))

    # Local ENU unit vectors in ITRF
    east_vec = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north_vec = np.array(
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)]
    )
    up_vec = np.array(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )

    freqs = np.sort(np.unique(np.asarray(uv.freq_array).flatten()))
    el = np.deg2rad(source_elevation_deg)
    if source_fwhms is None:
        source_fwhms = np.zeros(len(np.atleast_1d(source_azimuths)))
    source_list = []
    for source_ind, (az_deg, flux, fwhm) in enumerate(
        zip(
            np.atleast_1d(source_azimuths),
            np.atleast_1d(source_fluxes),
            np.atleast_1d(source_fwhms),
        )
    ):
        if fwhm > 0:  # Gaussian source: multiple point emitters (see docstring)
            az_offsets = np.linspace(-fwhm, fwhm, gaussian_n_points)
            stddev = fwhm / (2 * np.sqrt(2 * np.log(2)))
            weights = np.exp(-(az_offsets**2) / (2 * stddev**2))
            weights /= np.sum(weights)  # Component fluxes sum to the total flux
        else:  # Point source
            az_offsets = np.array([0.0])
            weights = np.array([1.0])
        for comp_ind, (az_offset, weight) in enumerate(zip(az_offsets, weights)):
            az = np.deg2rad(az_deg + az_offset)
            direction = (
                np.cos(el) * (-np.cos(az) * east_vec + np.sin(az) * north_vec)
                + np.sin(el) * up_vec
            )
            position = center_xyz + emitter_distance_m * direction
            source_list.append(
                {
                    "name": f"horizon_{source_ind}_az{az_deg:.1f}_comp{comp_ind}",
                    "sys": "ITRF",  # With ITRF, "el", "long", "lat" are X, Y, Z in meters
                    "el": float(position[0]),
                    "long": float(position[1]),
                    "lat": float(position[2]),
                    "rfi-frequencies": [float(f) for f in freqs],
                    "rfi-I": [float(flux * weight)] * len(freqs),
                }
            )

    with open(json_path, "w") as f:
        json.dump(source_list, f, indent=2)


def flag_sparse_channels(uv, min_unflagged_fraction=0.5):
    """
    Fully flag the channels of each time step that are already mostly flagged.

    An antenna with only a few unflagged baselines in a channel has an
    unconstrained peeling gain there. TTCalX rejects a source's solution for
    the whole time step if any single gain amplitude exceeds its maximum
    (--max-gain, default 100), so one mostly-flagged channel can discard the
    solution for all channels and antennas.

    Parameters
    ----------
    uv : pyuvdata.UVData
        Modified in place.
    min_unflagged_fraction : float
        A channel of a time step is flagged if its number of unflagged
        cross-correlation baselines is below this fraction of the median over
        the channels of that time step that have any unflagged data. Baselines
        with any flagged polarization or with all-zero data count as flagged,
        as in TTCalX.

    Returns
    -------
    int
        Number of (time step, channel) pairs newly flagged.
    """

    flagged = np.any(uv.flag_array, axis=-1) | np.all(uv.data_array == 0, axis=-1)
    cross = uv.ant_1_array != uv.ant_2_array
    n_flagged = 0
    for time in np.unique(uv.time_array):
        time_blts = np.where(uv.time_array == time)[0]
        n_unflagged = np.sum(~flagged[time_blts[cross[time_blts]], :], axis=0)
        if not np.any(n_unflagged > 0):
            continue
        threshold = min_unflagged_fraction * np.median(n_unflagged[n_unflagged > 0])
        sparse_chans = np.where((n_unflagged > 0) & (n_unflagged < threshold))[0]
        for chan in sparse_chans:
            uv.flag_array[time_blts, chan, :] = True
        n_flagged += len(sparse_chans)
    return n_flagged


def peel_sources_ttcalx(
    uv,
    source_azimuths,
    source_fluxes,
    tmp_dir=None,
    source_fwhms=None,  # pyBDSF major axis FWHMs in degrees; None for point sources.
    # Each Gaussian is approximated by several point emitters, each solved as
    # an independent direction; see write_ttcalx_horizon_source_json.
    source_elevation_deg=0.0,
    emitter_distance_m=1e9,
    # WARNING: "peel" (diagonal Jones) does not use or subtract the XY/YX
    # visibilities, because the source model has XY = YX = 0 (see docstring).
    # Horizon sources can have large cross-polarized power, which "peel"
    # leaves in the data. It is the default anyway because the reg phase
    # prior constrains only the diagonal gain terms, so "zest" (full Jones)
    # leaves the leakage terms unregularized.
    peel_mode="peel",
    maxiter=5,
    tolerance=1e-4,
    minuvw=5.0,
    peeliter=3,
    reg=None,  # None or (max_offset_deg, taper_deg[, lambda]), TTCalX Tukey phase prior
    amplitude_only=False,  # Fit gain amplitudes only; requires TTCalY
    scalar_amplitude=False,  # Fit one amplitude per source, frequency, and time; requires TTCalY
    # If not None, the sources are peeled in batches of at most this many, in
    # the order given, to limit GPU memory use; see docstring
    max_sources_per_batch=None,
    ttcal_retries=0,  # Reruns of a failed TTCalX call; requires gains_path
    use_gpu=True,
    julia_path="/opt/devel/nkosogor/nkosogor/julia-1.10.4/bin/julia",
    ttcal_path="/opt/devel/nkosogor/nkosogor/TTCalX",
    keep_tmp_files=False,
    gains_path=None,  # Requires TTCalY (https://github.com/rlbyrne/TTCalY) as ttcal_path
    # Before peeling, fully flag the channels of each time step with fewer
    # unflagged baselines than this fraction of the median channel (see
    # flag_sparse_channels). Modifies uv in place. None to disable.
    min_unflagged_fraction=0.5,
):
    """
    Peel horizon sources with TTCalX (https://github.com/nkosogor/TTCalX)
    instead of calico.

    The sources are modeled as fixed-azimuth emitters (see
    write_ttcalx_horizon_source_json) and peeled with TTCalX's
    bin/zest_sky_rfi.jl, using an empty sky source list. The TTCalX call,
    including splitting the data into single times and concatenating them
    again, is done by LWA_calibrate.peel_sources.

    Parameters
    ----------
    uv : pyuvdata.UVData
        Data to peel. Not modified.
    source_azimuths : array of float
        Source azimuths in degrees, as returned by get_horizon_sources.
    source_fluxes : array of float
        Source fluxes in Jy, as returned by get_horizon_sources.
    tmp_dir : str or None
        Directory for the temporary measurement sets and source files. If
        None, a new directory is created with tempfile.mkdtemp and deleted
        afterward (unless keep_tmp_files is True). The temporary files
        include two copies of the data as measurement sets, so the default
        temp location must have enough space; set tmp_dir explicitly to use
        a large scratch disk (e.g. on /fast).
    source_elevation_deg, emitter_distance_m :
        See write_ttcalx_horizon_source_json.
    peel_mode : str
        "zest" solves for a full Jones matrix per antenna, channel and source.
        "peel" solves for diagonal Jones matrices only. The source model is
        Stokes I with no beam, so its XY and YX are zero. With "peel" the
        corrupted model stays zero in XY and YX, so the cross-polarizations
        are neither used in the solve nor subtracted. Horizon sources have
        large cross-polarized power (non-orthogonal projected dipoles near
        the horizon, and possibly intrinsic polarization), which "peel"
        leaves in the data. "zest" uses and subtracts the cross-pols, but
        the reg phase prior constrains only the diagonal gain terms, so the
        leakage terms are unregularized.
    maxiter, tolerance, minuvw, peeliter :
        TTCalX solver options (minuvw is in wavelengths).
    reg : tuple or None
        TTCalX Tukey phase prior (max offset deg, taper deg[, weight]), the
        counterpart of calico's max_source_offset_deg and
        source_offset_taper_deg. None turns it off.
    amplitude_only : bool
        If True, fit the gain amplitudes only: the gains are real and >= 0
        and the phases are not fit, so the source model can be scaled per
        antenna, polarization, and frequency but cannot be shifted. Requires
        TTCalY and diagonal gains (peel_mode "peel"). Not compatible with reg.
    scalar_amplitude : bool
        If True, fit a single amplitude per source, frequency channel, and
        time step, with no per-antenna gains: each source's model is scaled in
        flux but cannot be shifted or otherwise changed. The saved gains are
        sqrt(amplitude) times the identity for every antenna. Requires TTCalY.
        Not compatible with reg or amplitude_only.
    max_sources_per_batch : int or None
        TTCalX holds the model visibilities of every source it solves for in
        memory (about 1.2 GB per source for 352 antennas and 295 channels), so
        20 sources at once do not fit on a 16 GB GPU. If not None, the sources
        are split into batches of at most this many, in the order given, and
        TTCalX is run once per batch, each run peeling its sources from the
        output of the previous one. Sources in different batches are not
        solved jointly: a batch is fit to data from which the earlier batches
        have been subtracted and the later ones have not. Order the sources
        brightest first. Not supported with source_fwhms.
    ttcal_retries : int
        Number of times to rerun TTCalX if it fails, for example when it runs
        out of memory on a GPU shared with other jobs. It waits 5 minutes
        before each retry and reruns only the time steps that were not peeled.
        Requires gains_path.
    use_gpu : bool
        Run on GPU. If False, run on CPU threads.
    julia_path, ttcal_path : str
        Julia executable and TTCalX install directory.
    keep_tmp_files : bool
        If True, keep the temporary files in tmp_dir.
    min_unflagged_fraction : float or None
        If not None, channels of each time step that are mostly flagged are
        fully flagged before peeling; see flag_sparse_channels. This keeps one
        sparse channel from making TTCalX reject a whole time step's solution.
        The flags are applied to uv in place and carry over to the returned
        data.
    gains_path : str or None
        If not None, the peeling gains are saved to this npz file. Requires
        that ttcal_path is a TTCalY install (https://github.com/rlbyrne/TTCalY).
        Each time step is peeled separately, so the arrays have a leading time
        axis, sorted by time:
        gains (Ntimes, Nsources, Nants, Nfreqs, 2, 2): Jones matrices J, with
        [..., 0, 0] = xx, [..., 0, 1] = xy, [..., 1, 0] = yx, [..., 1, 1] = yy.
        A source's subtracted visibilities on baseline (i, j) are
        J_i C_ij J_j^H for its model coherency C_ij;
        gain_flags (Ntimes, Nsources, Nants, Nfreqs);
        subtracted (Ntimes, Nsources): whether the source was subtracted.
        TTCalX's divergence guard rejects any solution that is not finite,
        exceeds the maximum gain, or increases the residual power. If every
        solution of a time step is rejected the gains stay at the identity,
        and the source is then either subtracted as the unmodified model
        (subtracted True, when that lowers the residual power) or left in
        the data (subtracted False). Gains exactly equal to the identity
        for all antennas therefore mark a time step with no accepted solution;
        mjd (Ntimes,); source_names (Nsources,), the emitter names from
        write_ttcalx_horizon_source_json; frequencies_hz (Nfreqs,);
        is_diagonal (True for peel_mode "peel").

    Returns
    -------
    pyuvdata.UVData
        Peeled data, phased to the mean time.
    """

    if peel_mode not in ["peel", "zest"]:
        raise ValueError("peel_mode must be 'peel' or 'zest'.")
    if amplitude_only and peel_mode != "peel":
        raise ValueError("amplitude_only requires peel_mode 'peel'.")

    tmp_dir_created = tmp_dir is None
    if tmp_dir_created:
        tmp_dir = tempfile.mkdtemp(prefix="ttcalx_horizon_peel_")
    os.makedirs(tmp_dir, exist_ok=True)
    rfi_json_path = os.path.join(tmp_dir, "ttcalx_horizon_sources.json")
    sky_json_path = os.path.join(tmp_dir, "ttcalx_empty_sky.json")
    write_ttcalx_horizon_source_json(
        uv,
        source_azimuths,
        source_fluxes,
        rfi_json_path,
        source_fwhms=source_fwhms,
        source_elevation_deg=source_elevation_deg,
        emitter_distance_m=emitter_distance_m,
    )
    with open(sky_json_path, "w") as f:
        json.dump([], f)
    rfi_json_path_list = [rfi_json_path]
    if max_sources_per_batch is not None:
        if source_fwhms is not None:
            raise ValueError("max_sources_per_batch is not supported with source_fwhms.")
        # Split the source file into one file per batch
        with open(rfi_json_path, "r") as f:
            emitters = json.load(f)
        rfi_json_path_list = []
        for batch_start in range(0, len(emitters), max_sources_per_batch):
            batch_json_path = os.path.join(
                tmp_dir, f"ttcalx_horizon_sources_batch{len(rfi_json_path_list)}.json"
            )
            with open(batch_json_path, "w") as f:
                json.dump(emitters[batch_start : batch_start + max_sources_per_batch], f)
            rfi_json_path_list.append(batch_json_path)

    in_ms_path = os.path.join(tmp_dir, "ttcalx_horizon_peel_input.ms")
    out_ms_path = os.path.join(tmp_dir, "ttcalx_horizon_peel_output.ms")
    for filepath in [in_ms_path, out_ms_path]:
        shutil.rmtree(filepath, ignore_errors=True)
    if min_unflagged_fraction is not None:
        n_flagged = flag_sparse_channels(
            uv, min_unflagged_fraction=min_unflagged_fraction
        )
        print(
            f"Flagged {n_flagged} sparse (time step, channel) pairs before peeling.",
            flush=True,
        )

    uv.write_ms(in_ms_path, clobber=True, fix_autos=True)

    import LWA_calibrate  # Imported here so the calico workflow doesn't need its dependencies

    gains_files = LWA_calibrate.peel_sources(
        out_ms_path,
        in_ms_path,
        julia_path=julia_path,
        ttcal_path=ttcal_path,
        peel_sources_path=sky_json_path,
        peel_mode=peel_mode,
        maxiter=maxiter,
        tolerance=tolerance,
        minuvw=minuvw,
        Ntimes=uv.Ntimes,
        column="DATA",
        use_gpu=use_gpu,
        rfi_sources_path=rfi_json_path_list,
        peeliter=peeliter,
        reg=reg,
        amplitude_only=amplitude_only,
        scalar_amplitude=scalar_amplitude,
        save_gains=gains_path is not None,
        ttcal_retries=ttcal_retries,
    )

    if gains_path is not None:
        # Combine the gains files (one per batch and time step) into one file
        # with a time axis, concatenating the batches along the source axis
        gains_list = []
        for time_ind in range(len(gains_files[0])):
            batch_gains = []
            for batch_files in gains_files:
                with np.load(batch_files[time_ind]) as gains_file:
                    batch_gains.append({key: gains_file[key] for key in gains_file.files})
                os.remove(batch_files[time_ind])
            gains = dict(batch_gains[0])
            for key in ["gains", "gain_flags", "subtracted", "source_names"]:
                gains[key] = np.concatenate([batch[key] for batch in batch_gains])
            gains_list.append(gains)
        gains_list.sort(key=lambda gains: float(gains["mjd"]))
        for gains in gains_list[1:]:
            if not np.array_equal(gains["source_names"], gains_list[0]["source_names"]):
                raise ValueError("Peeled sources differ between time steps.")
        with open(gains_path, "wb") as f:  # File object so that np.savez keeps the name
            np.savez(
                f,
                **{
                    key: np.stack([gains[key] for gains in gains_list])
                    for key in ["gains", "gain_flags", "subtracted", "mjd"]
                },
                source_names=gains_list[0]["source_names"],
                frequencies_hz=gains_list[0]["frequencies_hz"],
                is_diagonal=gains_list[0]["is_diagonal"],
            )

    data_peeled = pyuvdata.UVData()
    data_peeled.read(out_ms_path, ignore_single_chan=False)

    if not keep_tmp_files:
        for filepath in [in_ms_path, out_ms_path]:
            shutil.rmtree(filepath, ignore_errors=True)
        for filepath in set([rfi_json_path] + rfi_json_path_list):
            os.remove(filepath)
        os.remove(sky_json_path)
        if tmp_dir_created:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return data_peeled


if __name__ == "__main__":

    data_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled.ms"
    fits_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled-dirty.fits"
    output_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_horizon_peeled_reg0.5.ms"
    extract_source_start = time.time()
    source_azimuths, source_fluxes, source_fwhms = get_horizon_sources(fits_path)
    with open("/fast/rbyrne/pipeline_tmp/timing_documentation.txt", "a") as f:
        print(f"Get horizon sources time {(time.time() - extract_source_start)/60.} minutes.", file=f)
    N_use_sources = 20
    use_source_inds = np.argsort(source_fluxes)[::-1][:N_use_sources]

    uv = pyuvdata.UVData()
    uv.read(data_path, ignore_single_chan=False)
    if False:
        for iter_ind, source_ind in enumerate(use_source_inds):
            use_source_fluxes = source_fluxes[[source_ind]]
            use_source_azimuths = source_azimuths[[source_ind]]
            data_peeled = peel_sources_ttcalx(uv, use_source_azimuths, use_source_fluxes)
            data_peeled.write_ms(f"/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_horizon_peeled_iter{iter_ind}.ms", fix_autos=True, clobber=True)
            uv = data_peeled
            with open("/fast/rbyrne/pipeline_tmp/timing_documentation.txt", "a") as f:
                print(f"Horizon source {iter_ind} peeling time {(time.time() - extract_source_start)/60.} minutes.", file=f)

    # Peel the N_use_sources brightest sources jointly, brightest first,
    # using the Gaussian source model (each Gaussian becomes 5 point
    # emitters; see write_ttcalx_horizon_source_json). TTCalX allocates GPU
    # model visibilities for every emitter up front (4 pols x Nbls x Nfreqs
    # complex, roughly 1 GB per emitter for the full band), so 20 sources x
    # 5 emitters would need ~100 GB on the 16 GB GPU. Peel in frequency
    # chunks to fit: the per-channel gain solves are independent across
    # frequency, so chunking only affects TTCalX's broadband
    # accept/convergence decisions.
    use_source_azimuths = source_azimuths[use_source_inds]
    use_source_fluxes = source_fluxes[use_source_inds]
    use_source_fwhms = source_fwhms[use_source_inds]
    n_freq_chunks = 16  # ~7 GB of GPU model visibilities per chunk
    peeled_chunks = []
    for chunk_ind, chunk_chans in enumerate(
        np.array_split(np.arange(uv.Nfreqs), n_freq_chunks)
    ):
        uv_chunk = uv.select(freq_chans=chunk_chans, inplace=False)
        peeled_chunks.append(
            peel_sources_ttcalx(
                uv_chunk,
                use_source_azimuths,
                use_source_fluxes,
                source_fwhms=use_source_fwhms,
                # Tukey phase prior. The prior bounds each antenna's gain
                # phase by 2*pi*d*nu*sin(max_offset)/c (d = antenna distance
                # from the array centre) and leaves antennas unregularized
                # where that bound exceeds pi (phase wrapping). With
                # max_offset = 2 deg at 44 MHz, antennas beyond ~100 m are
                # unconstrained (~40% of the array, including all long
                # baselines). max_offset = 0.1 deg gives a finite bound for
                # all antennas out to the farthest (1569 m); 0.5 deg
                # regularizes antennas out to ~310 m (~74% of the array).
                reg=(0.5, 2.5),
            )
        )
        del uv_chunk
        with open("/fast/rbyrne/pipeline_tmp/timing_documentation.txt", "a") as f:
            print(f"Frequency chunk {chunk_ind + 1}/{n_freq_chunks} peeling time {(time.time() - extract_source_start)/60.} minutes.", file=f)
    del uv
    data_peeled = peeled_chunks[0]
    data_peeled.fast_concat(peeled_chunks[1:], "freq", inplace=True)
    data_peeled.write_ms(output_path, fix_autos=True, clobber=True)
    with open("/fast/rbyrne/pipeline_tmp/timing_documentation.txt", "a") as f:
        print(f"Total horizon peeling time {(time.time() - extract_source_start)/60.} minutes.", file=f)

    import LWA_calibrate  # Imported here so peeling doesn't need its dependencies

    imaging_start = time.time()
    LWA_calibrate.image_data(output_path.removesuffix(".ms"), output_path)
    with open("/fast/rbyrne/pipeline_tmp/timing_documentation.txt", "a") as f:
        print(f"Imaging time {(time.time() - imaging_start)/60.} minutes.", file=f)