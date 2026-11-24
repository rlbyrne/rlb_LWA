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
    source_list = []
    for source_ind, (az_deg, flux) in enumerate(
        zip(np.atleast_1d(source_azimuths), np.atleast_1d(source_fluxes))
    ):
        az = np.deg2rad(az_deg)
        direction = (
            np.cos(el) * (-np.cos(az) * east_vec + np.sin(az) * north_vec)
            + np.sin(el) * up_vec
        )
        position = center_xyz + emitter_distance_m * direction
        source_list.append(
            {
                "name": f"horizon_{source_ind}_az{az_deg:.1f}",
                "sys": "ITRF",  # With ITRF, "el", "long", "lat" are X, Y, Z in meters
                "el": float(position[0]),
                "long": float(position[1]),
                "lat": float(position[2]),
                "rfi-frequencies": [float(f) for f in freqs],
                "rfi-I": [float(flux)] * len(freqs),
            }
        )

    with open(json_path, "w") as f:
        json.dump(source_list, f, indent=2)


def peel_sources_ttcalx(
    uv,
    source_azimuths,
    source_fluxes,
    tmp_dir=None,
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
    use_gpu=True,
    julia_path="/opt/devel/nkosogor/nkosogor/julia-1.10.4/bin/julia",
    ttcal_path="/opt/devel/nkosogor/nkosogor/TTCalX",
    keep_tmp_files=False,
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
    use_gpu : bool
        Run on GPU. If False, run on CPU threads.
    julia_path, ttcal_path : str
        Julia executable and TTCalX install directory.
    keep_tmp_files : bool
        If True, keep the temporary files in tmp_dir.

    Returns
    -------
    pyuvdata.UVData
        Peeled data, phased to the mean time.
    """

    if peel_mode not in ["peel", "zest"]:
        raise ValueError("peel_mode must be 'peel' or 'zest'.")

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
        source_elevation_deg=source_elevation_deg,
        emitter_distance_m=emitter_distance_m,
    )
    with open(sky_json_path, "w") as f:
        json.dump([], f)

    in_ms_path = os.path.join(tmp_dir, "ttcalx_horizon_peel_input.ms")
    out_ms_path = os.path.join(tmp_dir, "ttcalx_horizon_peel_output.ms")
    for filepath in [in_ms_path, out_ms_path]:
        shutil.rmtree(filepath, ignore_errors=True)
    uv.write_ms(in_ms_path, clobber=True, fix_autos=True)

    import LWA_calibrate  # Imported here so the calico workflow doesn't need its dependencies

    LWA_calibrate.peel_sources(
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
        rfi_sources_path=rfi_json_path,
        peeliter=peeliter,
        reg=reg,
    )

    data_peeled = pyuvdata.UVData()
    data_peeled.read(out_ms_path, ignore_single_chan=False)

    if not keep_tmp_files:
        for filepath in [in_ms_path, out_ms_path]:
            shutil.rmtree(filepath, ignore_errors=True)
        os.remove(rfi_json_path)
        os.remove(sky_json_path)
        if tmp_dir_created:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return data_peeled


if __name__ == "__main__":

    data_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled.ms"
    fits_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled-dirty.fits"
    output_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_horizon_peeled.ms"
    extract_source_start = time.time()
    source_azimuths, source_fluxes, source_fwhms = get_horizon_sources(fits_path)
    with open("/fast/rbyrne/pipeline_tmp/timing_documentation.txt", "a") as f:
        print(f"Get horizon sources time {(time.time() - extract_source_start)/60.} minutes.", file=f)
    N_use_sources = 5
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

    data_peeled = peel_sources_ttcalx(uv, source_azimuths, source_fluxes)
    data_peeled.write_ms(f"/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_horizon_peeled_iter{iter_ind}.ms", fix_autos=True, clobber=True)
    uv = data_peeled
    with open("/fast/rbyrne/pipeline_tmp/timing_documentation.txt", "a") as f:
        print(f"Horizon source {iter_ind} peeling time {(time.time() - extract_source_start)/60.} minutes.", file=f)