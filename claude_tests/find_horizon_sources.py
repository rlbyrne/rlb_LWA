# Find the brightest direction on the horizon in a visibility data set.
#
# Simulates a unit point source at every pixel of a grid in the image plane,
# spaced by the array resolution, from a zenith angle of 80 degrees outwards
# (including pixels outside the horizon), and compares each with the
# visibilities with a matched filter: the weighted mean of the data times the
# conjugate of the simulated fringe. This is the flux density (Jy) of a point
# source at that pixel that best fits the data, and equals the naturally
# weighted dirty image there.
#
# The fringe is that of peel_horizon_sources.simulate_gaussian_sources for a
# point source with zenith_angle = 90, in the same azimuth convention
# (direction of the source: east = -cos(az), north = sin(az)), except that the
# w term is included here by default. simulate_gaussian_sources leaves it out
# because peeling gains absorb it, but with no gains in the comparison it is
# needed for the fringes of different antennas to add coherently.
#
# The results are saved to an .npz file and plotted in
# notebooks/plot_horizon_sources_Dec2026.ipynb.
#
# The search region only determines where the brightest pixel is looked for.
# The location of the brightest source is then fit in azimuth and radius in
# the image plane (radius = sin(zenith angle) on the sky; a radius above 1 is
# a source projected beyond the horizon), within a couple of pixels of the
# brightest pixel, assuming a point source, by least squares: minimizing the
# sum of abs(vis - vis_sim)^2 over the azimuth, radius, and flux density.
# The source is then fit as an elliptical Gaussian, adding the FWHMs of its
# major and minor axes and its position angle to the fit parameters.
#
# The same fits are also done independently for every frequency channel
# (fit_source_per_frequency).
#
# iterative_source_subtraction repeats the scan, the fit, and the subtraction
# on one frequency channel to remove several sources one after another.
#
# Finally the data are imaged with WSClean before and after subtracting each
# fit (this needs LWA_data_preprocessing on the PYTHONPATH). The per-frequency
# fits are subtracted channel by channel before imaging.
#
# All tunable parameters are keywords of find_and_subtract_horizon_sources,
# which runs all of the steps above.
#
# Run in environment py311. The fringes are not built with
# simulate_gaussian_sources itself, which copies the full data set for every
# source; they are evaluated one azimuth at a time with numba.

import os
import time

import numba
import numpy as np
import pyuvdata
import scipy.optimize
from casacore import tables


def write_single_time_step_ms(full_ms_path, output_ms_path, time_step=0):
    """
    Copy one time step of a measurement set to a new measurement set.
    time_step is the index of the time step in chronological order. Does
    nothing if output_ms_path exists.
    """
    if os.path.isdir(output_ms_path):
        print(f"{output_ms_path} exists. Using it.")
        return
    with tables.table(full_ms_path, ack=False) as full_table:
        times = np.unique(full_table.getcol("TIME"))  # Sorted, seconds
        if not 0 <= time_step < len(times):
            raise ValueError(f"time_step must be between 0 and {len(times) - 1}.")
        # Select rows within half an integration of the chosen time
        half_interval = np.min(np.diff(times)) / 2 if len(times) > 1 else 1.0
        selection = full_table.query(
            f"TIME > {float(times[time_step] - half_interval)!r} && TIME < {float(times[time_step] + half_interval)!r}"
        )
        n_rows = selection.nrows()
        selection.copy(output_ms_path, deep=True)
        selection.close()
    print(
        f"Wrote time step {time_step} of {len(times)} ({n_rows} rows) from {full_ms_path} "
        f"to {output_ms_path}."
    )


@numba.njit(parallel=True, cache=True)
def matched_filter_direction_cosines(
    vis,
    weights,
    u_m,
    v_m,
    w_m,
    freq_start_hz,
    channel_width_hz,
    east,
    north,
    up,
    speed_of_light=299792458.0,
):
    """
    Weighted mean over baselines, times, and frequencies of
    vis * conj(fringe), where fringe is that of a unit point source at each
    direction, given by its direction cosines (east, north, up) = (l, m, n).
    The path difference is u l + v m + w (n - 1). l^2 + m^2 > 1 with n = 0 is
    a position outside the horizon in the image plane.

    vis : complex array, shape (Nblts, Nfreqs). Flagged samples must be zero.
    weights : float array, shape (Nblts, Nfreqs). Zero where flagged.
    u_m, v_m, w_m : baseline coordinates in meters, shape (Nblts,). Pass zeros
        for w_m to leave out the w term.
    east, north, up : direction cosines, shape (Ndirections,).
    speed_of_light : speed of light in m/s.
    Returns a complex array of shape (Ndirections,).
    """
    n_az = east.shape[0]
    n_blts, n_freqs = vis.shape
    total_weight = np.sum(weights)
    result = np.zeros(n_az, dtype=np.complex128)
    for az_ind in numba.prange(n_az):
        total = 0j
        for blt_ind in range(n_blts):
            # Path difference in meters, u l + v m + w (n - 1). On the horizon
            # n = 0, so the w term is -w.
            path = (
                u_m[blt_ind] * east[az_ind]
                + v_m[blt_ind] * north[az_ind]
                + w_m[blt_ind] * (up[az_ind] - 1)
            )
            # The fringe phase at frequency f is 2 pi path f / c, which is
            # linear in frequency. Rather than evaluating an exponential for
            # every channel, start from conj(fringe) at the first channel and
            # multiply by a fixed rotation to step to each following channel.
            # phase_start: phase of conj(fringe) at the first channel, radians.
            # phase_step: change of that phase from one channel to the next.
            phase_start = -2 * np.pi * path * freq_start_hz / speed_of_light
            phase_step = -2 * np.pi * path * channel_width_hz / speed_of_light
            fringe_conj = complex(np.cos(phase_start), np.sin(phase_start))
            rotation = complex(np.cos(phase_step), np.sin(phase_step))
            for freq_ind in range(n_freqs):
                total += vis[blt_ind, freq_ind] * fringe_conj
                fringe_conj *= rotation
        result[az_ind] = total / total_weight
    return result


@numba.njit(cache=True)
def matched_filter(
    vis,
    weights,
    u_m,
    v_m,
    w_m,
    freq_start_hz,
    channel_width_hz,
    azimuths_rad,
    radii,
    speed_of_light=299792458.0,
):
    """
    matched_filter_direction_cosines for positions given by their azimuth in
    radians and radius in the image plane, shape (Ndirections,). The radius is
    sin(zenith angle) for a direction on the sky; a radius above 1 is beyond
    the horizon, where n = 0.
    """
    return matched_filter_direction_cosines(
        vis,
        weights,
        u_m,
        v_m,
        w_m,
        freq_start_hz,
        channel_width_hz,
        -radii * np.cos(azimuths_rad),
        radii * np.sin(azimuths_rad),
        np.sqrt(np.maximum(1 - radii**2, 0)),
        speed_of_light,
    )


def prepare_visibilities(uv, min_baseline_lambda=None, speed_of_light=299792458.0):
    """
    Returns pseudo-Stokes I visibilities (XX + YY) / 2 with flagged samples set
    to zero, their weights (1 where both polarizations are unflagged), and the
    baseline coordinates in meters, for the cross-correlations.
    """
    pols = list(uv.polarization_array)
    xx = uv.data_array[:, :, pols.index(-5)]
    yy = uv.data_array[:, :, pols.index(-6)]
    good = ~(uv.flag_array[:, :, pols.index(-5)] | uv.flag_array[:, :, pols.index(-6)])
    good &= (uv.ant_1_array != uv.ant_2_array)[:, np.newaxis]
    if min_baseline_lambda is not None:
        baseline_lambda = (
            np.sqrt(np.sum(uv.uvw_array[:, :2] ** 2, axis=1))[:, np.newaxis]
            * uv.freq_array[np.newaxis, :]
            / speed_of_light
        )
        good &= baseline_lambda >= min_baseline_lambda
    vis = np.where(good, (xx + yy) / 2, 0).astype(np.complex64)
    use_blts = np.any(good, axis=1)  # Drop rows with no unflagged data
    return (
        np.ascontiguousarray(vis[use_blts]),
        np.ascontiguousarray(good[use_blts].astype(np.float32)),
        np.ascontiguousarray(uv.uvw_array[use_blts]),
    )


def find_horizon_sources(
    uv,
    min_zenith_angle_deg=80.0,
    max_radius=1.12,
    min_baseline_lambda=10.0,
    include_w_term=True,
    speed_of_light=299792458.0,
    verbose=True,
):
    """
    Search for bright sources near and outside the horizon: the matched filter
    flux density (Jy) of a point source at every pixel of a grid in the image
    plane (direction cosines l towards east and m towards north), spaced by
    the array resolution, from a zenith angle of min_zenith_angle_deg
    (radius sin(min_zenith_angle_deg)) out to max_radius. The default
    max_radius is about the half width of the WSClean images.

    Pixels with radius sqrt(l^2 + m^2) > 1 are outside the horizon. They are
    not directions on the sky; there the fringe is u l + v m - w, that of the
    horizon (n = 0) continued outwards, as in an image.

    Returns a dict of arrays with one entry per searched pixel: l, m, radius,
    azimuth (degrees, in the convention of get_pixel_az_za: l = -r cos(az),
    m = r sin(az)), zenith_angle (degrees; 90 outside the horizon), and flux
    (Jy); and the scalar resolution (pixel spacing in l and m).
    speed_of_light is in m/s.
    """
    if uv.Nfreqs > 1:
        channel_widths = np.diff(uv.freq_array)
        if not np.allclose(channel_widths, channel_widths[0], rtol=1e-6):
            raise ValueError("The frequency channels are not evenly spaced.")
        channel_width = float(channel_widths[0])
    else:
        channel_width = 0.0  # Not used with a single channel
    vis, weights, uvw = prepare_visibilities(
        uv, min_baseline_lambda=min_baseline_lambda, speed_of_light=speed_of_light
    )

    # Array resolution: wavelength at the band center over the longest baseline
    # with unflagged data, in direction cosines (radians at the image center)
    max_baseline_m = np.max(np.sqrt(np.sum(uvw[:, :2] ** 2, axis=1)))
    wavelength_m = speed_of_light / np.mean(uv.freq_array)
    resolution = wavelength_m / max_baseline_m
    n_side = int(np.ceil(max_radius / resolution))
    grid_axis = np.arange(-n_side, n_side + 1) * resolution
    l_mesh, m_mesh = np.meshgrid(grid_axis, grid_axis)
    radius_mesh = np.sqrt(l_mesh**2 + m_mesh**2)
    min_radius = np.sin(np.radians(min_zenith_angle_deg))
    use_pixels = (radius_mesh >= min_radius) & (radius_mesh <= max_radius)
    l_pixels = l_mesh[use_pixels]
    m_pixels = m_mesh[use_pixels]
    radius = radius_mesh[use_pixels]
    if verbose:
        print(
            f"Longest baseline {max_baseline_m:.1f} m ({max_baseline_m / wavelength_m:.1f} wavelengths at "
            f"{np.mean(uv.freq_array) / 1e6:.2f} MHz): resolution {np.degrees(resolution):.4f} deg, "
            f"{l_pixels.size} pixels between radius {min_radius:.4f} "
            f"and {max_radius:g}.",
            flush=True,
        )
    filter_output = matched_filter_direction_cosines(
        vis,
        weights,
        uvw[:, 0].copy(),
        uvw[:, 1].copy(),
        uvw[:, 2].copy() if include_w_term else np.zeros(uvw.shape[0]),
        float(uv.freq_array[0]),
        channel_width,
        l_pixels,
        m_pixels,
        np.sqrt(np.maximum(1 - radius**2, 0)),  # n; 0 outside the horizon
        speed_of_light,
    )
    return {
        "l": l_pixels,
        "m": m_pixels,
        "radius": radius,
        "azimuth": np.degrees(np.arctan2(m_pixels, -l_pixels)) % 360.0,
        "zenith_angle": np.degrees(np.arcsin(np.minimum(radius, 1))),
        # The data are Hermitian, so the flux density is the real part
        "flux": filter_output.real,
        "resolution": resolution,
    }


def azimuth_profile(search):
    """
    The brightest flux density of the find_horizon_sources search in bins of
    azimuth as wide as the array resolution. Returns the bin centers (degrees)
    and the flux densities (Jy; NaN for a bin with no pixels).
    """
    n_az = int(np.ceil(2 * np.pi / search["resolution"]))
    bin_inds = np.minimum((search["azimuth"] / 360.0 * n_az).astype(int), n_az - 1)
    fluxes = np.full(n_az, -np.inf)
    np.maximum.at(fluxes, bin_inds, search["flux"])
    fluxes[np.isinf(fluxes)] = np.nan
    return (np.arange(n_az) + 0.5) * 360.0 / n_az, fluxes


@numba.njit(parallel=True, cache=True)
def mean_squared_residual(
    vis,
    weights,
    u_m,
    v_m,
    w_m,
    freq_start_hz,
    channel_width_hz,
    azimuths_rad,
    radii,
    fluxes,
    speed_of_light=299792458.0,
):
    """
    Least squares cost of a point source model: the weighted mean over
    baselines, times, and frequencies of abs(vis - vis_sim)^2, where vis_sim is
    the flux density times the fringe of a unit point source at the given
    position. Evaluated for each (azimuth in radians, radius in the image
    plane, flux density). A radius above 1 is beyond the horizon, where n = 0.

    The arguments are those of matched_filter, plus
    fluxes : flux densities in Jy, shape (Ndirections,).
    Returns a float array of shape (Ndirections,), in Jy^2.
    """
    n_az = azimuths_rad.shape[0]
    n_blts, n_freqs = vis.shape
    total_weight = np.sum(weights)
    result = np.zeros(n_az, dtype=np.float64)
    for az_ind in numba.prange(n_az):
        east = -radii[az_ind] * np.cos(azimuths_rad[az_ind])
        north = radii[az_ind] * np.sin(azimuths_rad[az_ind])
        up = np.sqrt(max(1 - radii[az_ind] ** 2, 0.0))
        total = 0.0
        for blt_ind in range(n_blts):
            path = u_m[blt_ind] * east + v_m[blt_ind] * north + w_m[blt_ind] * (up - 1)
            # The simulated visibility at the first channel, and its rotation
            # from one channel to the next (see matched_filter)
            phase_start = 2 * np.pi * path * freq_start_hz / speed_of_light
            phase_step = 2 * np.pi * path * channel_width_hz / speed_of_light
            vis_sim = fluxes[az_ind] * complex(np.cos(phase_start), np.sin(phase_start))
            rotation = complex(np.cos(phase_step), np.sin(phase_step))
            for freq_ind in range(n_freqs):
                residual = vis[blt_ind, freq_ind] - vis_sim
                total += weights[blt_ind, freq_ind] * (residual.real**2 + residual.imag**2)
                vis_sim *= rotation
        result[az_ind] = total / total_weight
    return result


@numba.njit(parallel=True, cache=True)
def gaussian_mean_squared_residual(
    vis,
    weights,
    total_weight,
    u_m,
    v_m,
    w_m,
    freq_start_hz,
    channel_width_hz,
    azimuth_rad,
    radius,
    flux,
    major_stddev_rad,
    minor_stddev_rad,
    position_angle_rad,
    speed_of_light=299792458.0,
):
    """
    Least squares cost of a Gaussian source model: the weighted mean over
    baselines, times, and frequencies of abs(vis - vis_sim)^2, where vis_sim is
    the simulated visibility of one elliptical Gaussian source. The Gaussian is
    that of peel_horizon_sources.simulate_gaussian_sources: defined in the
    image plane (direction cosines), so vis_sim is the point source visibility
    times exp(-2 pi^2 (sigma_major^2 b_major^2 + sigma_minor^2 b_minor^2) / lambda^2),
    with b_major and b_minor the baseline components along the major and minor
    axes. The w term is that of the center of the source.

    vis, weights, u_m, v_m, w_m, freq_start_hz, channel_width_hz : as in
        matched_filter.
    total_weight : sum of weights.
    azimuth_rad, radius : azimuth (radians) and radius in the image plane of
        the center of the source. A radius above 1 is beyond the horizon.
    flux : total flux density, Jy.
    major_stddev_rad, minor_stddev_rad : standard deviations of the Gaussian
        along its axes, in direction cosines (radians at the phase center).
    position_angle_rad : angle of the major axis from north towards east.
    Returns the cost in Jy^2.
    """
    n_blts, n_freqs = vis.shape
    east = -radius * np.cos(azimuth_rad)
    north = radius * np.sin(azimuth_rad)
    up = np.sqrt(max(1 - radius**2, 0.0))
    sin_pa = np.sin(position_angle_rad)
    cos_pa = np.cos(position_angle_rad)
    total = 0.0
    for blt_ind in numba.prange(n_blts):
        path = u_m[blt_ind] * east + v_m[blt_ind] * north + w_m[blt_ind] * (up - 1)
        major_baseline = u_m[blt_ind] * sin_pa + v_m[blt_ind] * cos_pa
        minor_baseline = u_m[blt_ind] * cos_pa - v_m[blt_ind] * sin_pa
        # The taper is exp(-taper_coeff * frequency^2)
        taper_coeff = (
            2
            * np.pi**2
            * ((major_stddev_rad * major_baseline) ** 2 + (minor_stddev_rad * minor_baseline) ** 2)
            / speed_of_light**2
        )
        phase_start = 2 * np.pi * path * freq_start_hz / speed_of_light
        phase_step = 2 * np.pi * path * channel_width_hz / speed_of_light
        fringe = complex(np.cos(phase_start), np.sin(phase_start))
        rotation = complex(np.cos(phase_step), np.sin(phase_step))
        blt_total = 0.0
        for freq_ind in range(n_freqs):
            freq_hz = freq_start_hz + freq_ind * channel_width_hz
            residual = vis[blt_ind, freq_ind] - flux * np.exp(-taper_coeff * freq_hz**2) * fringe
            blt_total += weights[blt_ind, freq_ind] * (residual.real**2 + residual.imag**2)
            fringe *= rotation
        total += blt_total
    return total / total_weight


def fit_source_location(
    uv,
    azimuth_guess,
    radius_guess,
    max_offset_deg=0.3,
    fit_gaussian=False,
    max_fwhm_deg=2.0,
    grid_step_deg=0.05,
    min_baseline_lambda=10.0,
    include_w_term=True,
    speed_of_light=299792458.0,
    verbose=True,
):
    """
    Fit the azimuth, radius, and flux density of a point source near the
    horizon by least squares: minimize the weighted sum of
    abs(vis - vis_sim)^2, where vis_sim is the simulated visibility of the
    point source. The position is kept within max_offset_deg of the initial
    position (azimuth_guess, radius_guess), in each of the radial and
    azimuthal directions.

    The cost has many local minima in direction (the sidelobes of the array),
    so the starting point is found on a grid of directions. At each grid
    direction the model is linear in the flux density, so its least squares
    value is the matched filter output; the cost is evaluated with that flux
    density. The three parameters are then fit together from the best grid
    point with a bounded minimization. The flux density is constrained to be
    positive.

    Parameters
    ----------
    uv : pyuvdata.UVData
        Data.
    azimuth_guess : float
        Initial azimuth in degrees, in the convention of get_pixel_az_za
        (direction of the source: east = -cos(az), north = sin(az)), e.g. that
        of the brightest pixel from find_horizon_sources.
    radius_guess : float
        Initial radius. The radius is that of the source in the image plane:
        sqrt(l^2 + m^2), which is sin(zenith angle) for a direction on the
        sky. A radius above 1 is a source projected beyond the horizon. It is
        not a direction on the sky; its fringe is u l + v m - w, that of the
        horizon (n = 0) continued outwards, as in find_horizon_sources.
    max_offset_deg : float
        Largest distance of the fit position from the initial position, in
        degrees in the image plane (direction cosines converted to degrees,
        the units of the array resolution; about 0.16 deg for a pixel of
        find_horizon_sources). The radius is fit within
        radius_guess +/- max_offset_deg (converted to radians) and the azimuth
        within the same distance along the circle of radius radius_guess.
        The fit can go beyond the horizon and outside the search region of
        find_horizon_sources.
    fit_gaussian : bool
        If True, also fit the source as an elliptical Gaussian: its location,
        flux density, major and minor axis FWHMs, and position angle are fit
        together by least squares, starting from the point source fit and
        several initial shapes (the best is kept). The Gaussian is defined in
        the image plane, as in peel_horizon_sources.simulate_gaussian_sources.
    max_fwhm_deg : float
        Upper limit of the fit FWHMs, in degrees. Used only if fit_gaussian.
    grid_step_deg : float
        Approximate spacing of the search grid in azimuth and, converted to
        radians, in radius.
    min_baseline_lambda : float or None
        Exclude shorter baselines. None for no cut.
    include_w_term : bool
        Include the w term of the fringe.
    speed_of_light : float
        Speed of light in m/s.
    verbose : bool
        Print a warning when a fit parameter is at the edge of its range.

    Returns
    -------
    fit : dict
        azimuth : fit azimuth in degrees.
        radius : fit radius in the image plane (east = -radius cos(azimuth),
            north = radius sin(azimuth)).
        flux : fit flux density, Jy.
        mean_squared_residual : weighted mean of abs(vis - vis_sim)^2 at the
            fit, Jy^2.
        If fit_gaussian, these four are of the Gaussian fit (flux is the total
        flux density), those of the point source fit are in point_azimuth,
        point_radius, point_flux, and point_mean_squared_residual, and
        the shape of the Gaussian is in
        major_fwhm, minor_fwhm : FWHMs in the image plane, degrees.
        position_angle : angle of the major axis in the image plane, degrees
            from north towards east, between 0 and 180 (the convention of
            simulate_gaussian_sources). A major axis tangential to the horizon
            has position_angle equal to azimuth modulo 180.
        mean_squared_data : weighted mean of abs(vis)^2 (the cost with no
            source), Jy^2.
        grid_azimuths, grid_radii : grid axes (degrees and radius).
        grid_fluxes : least squares flux density at each grid direction, Jy,
            shape (len(grid_radii), len(grid_azimuths)).
        grid_mean_squared_residuals : cost at each grid direction with that
            flux density, Jy^2, same shape.
    """
    if uv.Nfreqs > 1:
        channel_widths = np.diff(uv.freq_array)
        if not np.allclose(channel_widths, channel_widths[0], rtol=1e-6):
            raise ValueError("The frequency channels are not evenly spaced.")
        channel_width = float(channel_widths[0])
    else:
        channel_width = 0.0  # Not used with a single channel
    vis, weights, uvw = prepare_visibilities(
        uv, min_baseline_lambda=min_baseline_lambda, speed_of_light=speed_of_light
    )
    u_m = uvw[:, 0].copy()
    v_m = uvw[:, 1].copy()
    w_m = uvw[:, 2].copy() if include_w_term else np.zeros(uvw.shape[0])
    filter_args = (vis, weights, u_m, v_m, w_m, float(uv.freq_array[0]), channel_width)

    def cost(azimuths_deg, radii, fluxes):
        # Weighted mean of abs(vis - vis_sim)^2, Jy^2
        return mean_squared_residual(
            *filter_args,
            np.radians(np.atleast_1d(azimuths_deg).astype(float)),
            np.atleast_1d(radii).astype(float),
            np.atleast_1d(fluxes).astype(float),
            speed_of_light=speed_of_light,
        )

    # Fit range: max_offset_deg from the initial position in radius and,
    # measured along the circle of radius radius_guess, in azimuth
    max_offset = np.radians(max_offset_deg)  # In direction cosines
    azimuth_range_deg = max_offset_deg / max(radius_guess, 1e-6)
    azimuth_bounds = (azimuth_guess - azimuth_range_deg, azimuth_guess + azimuth_range_deg)
    radius_bounds = (max(float(radius_guess - max_offset), 0.0), float(radius_guess + max_offset))
    grid_azimuths = np.linspace(*azimuth_bounds, int(np.ceil(2 * max_offset_deg / grid_step_deg)) + 1)
    grid_radii = np.linspace(
        *radius_bounds,
        int(np.ceil((radius_bounds[1] - radius_bounds[0]) / np.radians(grid_step_deg))) + 1,
    )
    azimuth_mesh, radius_mesh = np.meshgrid(grid_azimuths, grid_radii)
    # Least squares flux density at each grid direction (linear in the flux), not negative
    grid_fluxes = np.maximum(
        matched_filter(
            *filter_args,
            np.radians(azimuth_mesh.flatten()),
            radius_mesh.flatten(),
            speed_of_light=speed_of_light,
        ).real,
        0,
    )
    grid_costs = cost(azimuth_mesh.flatten(), radius_mesh.flatten(), grid_fluxes)
    grid_fluxes = grid_fluxes.reshape(azimuth_mesh.shape)
    grid_costs = grid_costs.reshape(azimuth_mesh.shape)
    grid_best = np.unravel_index(np.argmin(grid_costs), grid_costs.shape)

    # Fit the azimuth, radius, and flux density together from the best grid point
    start_params = np.array(
        [grid_azimuths[grid_best[1]], grid_radii[grid_best[0]], grid_fluxes[grid_best]]
    )
    # The cost with no source is subtracted so that the minimization works with
    # the (much smaller) part of the cost that depends on the parameters
    cost_no_source = cost(0.0, 0.0, 0.0)[0]
    # The minimization works with the parameters divided by these scales, so
    # that a unit step is a comparable change in each
    point_scales = np.array([0.1, 0.002, max(start_params[2], 1e-3) * 0.1])
    fit_result = scipy.optimize.minimize(
        lambda scaled_params: cost(*(scaled_params * point_scales))[0] - cost_no_source,
        x0=start_params / point_scales,
        bounds=[
            tuple(None if bound is None else bound / scale for bound in bounds)
            for bounds, scale in zip([azimuth_bounds, radius_bounds, (0, None)], point_scales)
        ],
        method="L-BFGS-B",
        options={"eps": 1e-4, "ftol": 1e-13, "gtol": 1e-10},
    )
    fit_params = fit_result.x * point_scales
    fit_cost = fit_result.fun + cost_no_source
    if fit_cost > grid_costs[grid_best]:  # The minimization did not improve on the grid
        fit_params = start_params
        fit_cost = grid_costs[grid_best]
    fit_azimuth, fit_radius, fit_flux = fit_params
    if verbose and (
        np.isclose(fit_azimuth, azimuth_bounds[0]) or np.isclose(fit_azimuth, azimuth_bounds[1])
    ):
        print("WARNING: The fit azimuth is at the edge of the fit range.")
    if verbose and (
        np.isclose(fit_radius, radius_bounds[0]) or np.isclose(fit_radius, radius_bounds[1])
    ):
        print("WARNING: The fit radius is at the edge of the fit range.")
    fit = {
        "azimuth": float(fit_azimuth % 360.0),
        "radius": float(fit_radius),
        "flux": float(fit_flux),
        "mean_squared_residual": float(fit_cost),
        "mean_squared_data": float(cost_no_source),
        "grid_azimuths": grid_azimuths,
        "grid_radii": grid_radii,
        "grid_fluxes": grid_fluxes,
        "grid_mean_squared_residuals": grid_costs,
    }
    if not fit_gaussian:
        return fit

    # Gaussian fit. Parameters: azimuth, radius, flux density, FWHMs
    # along two perpendicular axes (degrees), and the angle of the first axis
    # (degrees from north towards east).
    total_weight = float(np.sum(weights))
    fwhm_to_stddev = 1 / (2 * np.sqrt(2 * np.log(2)))

    def gaussian_cost(params):
        return (
            gaussian_mean_squared_residual(
                vis,
                weights,
                total_weight,
                u_m,
                v_m,
                w_m,
                float(uv.freq_array[0]),
                channel_width,
                np.radians(params[0]),
                params[1],
                params[2],
                np.radians(params[3]) * fwhm_to_stddev,
                np.radians(params[4]) * fwhm_to_stddev,
                np.radians(params[5]),
                speed_of_light,
            )
            - cost_no_source
        )

    # The minimization works with the parameters divided by these scales, so
    # that a unit step is a comparable change in each
    fwhm_scale = max(max_fwhm_deg, 1e-3) * 0.1
    param_scales = np.array([0.1, 0.002, max(fit_flux, 1e-3) * 0.1, fwhm_scale, fwhm_scale, 10.0])
    param_bounds = [
        azimuth_bounds,
        radius_bounds,
        (0, None),
        (0, max_fwhm_deg),
        (0, max_fwhm_deg),
        (None, None),
    ]
    scaled_bounds = [
        tuple(None if bound is None else bound / scale for bound in bounds)
        for bounds, scale in zip(param_bounds, param_scales)
    ]
    best_params = None
    best_cost = np.inf
    # Initial shapes: two sizes (fractions of max_fwhm_deg), at four angles
    # relative to the horizon
    for start_fwhm_fractions in [(0.3, 0.05), (0.8, 0.3)]:
        for start_angle_offset in [0.0, 45.0, 90.0, 135.0]:
            start_params = np.array(
                [
                    fit_azimuth,
                    fit_radius,
                    fit_flux,
                    start_fwhm_fractions[0] * max_fwhm_deg,
                    start_fwhm_fractions[1] * max_fwhm_deg,
                    fit_azimuth + start_angle_offset,
                ]
            )
            result = scipy.optimize.minimize(
                lambda scaled_params: gaussian_cost(scaled_params * param_scales),
                x0=start_params / param_scales,
                bounds=scaled_bounds,
                method="L-BFGS-B",
                options={"eps": 1e-4, "ftol": 1e-13, "gtol": 1e-10},
            )
            if result.fun < best_cost:
                best_cost = result.fun
                best_params = result.x * param_scales
    (
        gaussian_azimuth,
        gaussian_radius,
        gaussian_flux,
        fwhm_first,
        fwhm_second,
        angle_first,
    ) = best_params
    # Name the longer axis the major axis
    if fwhm_second > fwhm_first:
        fwhm_first, fwhm_second = fwhm_second, fwhm_first
        angle_first += 90.0
    for value, bounds, name in [
        (gaussian_azimuth, azimuth_bounds, "azimuth"),
        (gaussian_radius, radius_bounds, "radius"),
        (fwhm_first, (None, max_fwhm_deg), "major axis FWHM"),
    ]:
        if verbose and any(bound is not None and np.isclose(value, bound) for bound in bounds):
            print(f"WARNING: The Gaussian fit {name} is at the edge of the fit range.")
    for name in ["azimuth", "radius", "flux", "mean_squared_residual"]:
        fit[f"point_{name}"] = fit[name]
    fit.update(
        {
            "azimuth": float(gaussian_azimuth % 360.0),
            "radius": float(gaussian_radius),
            "flux": float(gaussian_flux),
            "major_fwhm": float(fwhm_first),
            "minor_fwhm": float(fwhm_second),
            "position_angle": float(angle_first % 180.0),
            "mean_squared_residual": float(best_cost + cost_no_source),
        }
    )
    return fit


def fit_source_per_frequency(uv, azimuth_guess, radius_guess, fit_gaussian=True, **fit_kwargs):
    """
    Fit the source independently in every frequency channel with
    fit_source_location: each channel has its own azimuth, radius, flux
    density and, if fit_gaussian, major and minor axis FWHMs and position
    angle. fit_kwargs are passed to fit_source_location.

    Returns a dict with the scalar entries of the fit_source_location result
    as arrays of length Nfreqs, and "frequencies" (Hz). Channels with no
    unflagged data have a flux density of zero and NaN in mean_squared_residual
    and mean_squared_data.
    """
    pols = list(uv.polarization_array)
    cross_correlations = uv.ant_1_array != uv.ant_2_array
    channel_fits = []
    for chan in range(uv.Nfreqs):
        unflagged = ~(
            uv.flag_array[:, chan, pols.index(-5)] | uv.flag_array[:, chan, pols.index(-6)]
        )
        if not np.any(unflagged & cross_correlations):
            channel_fits.append(None)
            continue
        uv_chan = uv.select(freq_chans=[chan], inplace=False)
        channel_fits.append(
            fit_source_location(
                uv_chan,
                azimuth_guess,
                radius_guess,
                fit_gaussian=fit_gaussian,
                verbose=False,
                **fit_kwargs,
            )
        )
        if (chan + 1) % 20 == 0:
            print(f"Fit {chan + 1} of {uv.Nfreqs} frequency channels.", flush=True)
    good_fits = [channel_fit for channel_fit in channel_fits if channel_fit is not None]
    if len(good_fits) == 0:
        raise ValueError("All frequency channels are flagged.")
    fit = {"frequencies": np.array(uv.freq_array)}
    for name, value in good_fits[0].items():
        if np.ndim(value) > 0:  # Search grids are not kept
            continue
        missing = np.nan if "mean_squared" in name else 0.0
        fit[name] = np.array(
            [missing if channel_fit is None else channel_fit[name] for channel_fit in channel_fits]
        )
    return fit


def simulate_source_visibilities(
    uv,
    azimuth,
    radius,
    flux,
    major_fwhm=0.0,
    minor_fwhm=0.0,
    position_angle=0.0,
    include_w_term=True,
    speed_of_light=299792458.0,
):
    """
    Simulated visibilities of one point or Gaussian source, the model that
    fit_source_location fits. Angles and FWHMs are in degrees and the flux
    density in Jy, as returned by fit_source_location. Each parameter is either
    a scalar or an array of length Nfreqs with a value for every frequency
    channel, as returned by fit_source_per_frequency. Returns a complex array
    of shape (Nblts, Nfreqs).
    """
    # Parameters as rows that broadcast over the frequency axis
    azimuth, radius, flux, major_fwhm, minor_fwhm, position_angle = (
        np.atleast_1d(np.asarray(param, dtype=float))[np.newaxis, :]
        for param in (azimuth, radius, flux, major_fwhm, minor_fwhm, position_angle)
    )
    east = -radius * np.cos(np.radians(azimuth))
    north = radius * np.sin(np.radians(azimuth))
    up = np.sqrt(np.maximum(1 - radius**2, 0))  # 0 beyond the horizon
    u_m, v_m, w_m = (uv.uvw_array[:, ind, np.newaxis] for ind in range(3))
    path = u_m * east + v_m * north
    if include_w_term:
        path = path + w_m * (up - 1)
    fwhm_to_stddev = 1 / (2 * np.sqrt(2 * np.log(2)))
    major_baseline = u_m * np.sin(np.radians(position_angle)) + v_m * np.cos(
        np.radians(position_angle)
    )
    minor_baseline = u_m * np.cos(np.radians(position_angle)) - v_m * np.sin(
        np.radians(position_angle)
    )
    taper_coeff = (
        2
        * np.pi**2
        * (
            (np.radians(major_fwhm) * fwhm_to_stddev * major_baseline) ** 2
            + (np.radians(minor_fwhm) * fwhm_to_stddev * minor_baseline) ** 2
        )
        / speed_of_light**2
    )
    freqs = uv.freq_array[np.newaxis, :]
    return (
        flux
        * np.exp(-taper_coeff * freqs**2)
        * np.exp(2j * np.pi * path * freqs / speed_of_light)
    )


def iterative_source_subtraction(
    uv,
    max_sources=100,
    subtraction_gain=0.5,
    fit_gaussian=True,
    stop_sigma=5.0,
    min_zenith_angle_deg=80.0,
    max_search_radius=1.12,
    min_baseline_lambda=10.0,
    include_w_term=True,
    speed_of_light=299792458.0,
    **fit_kwargs,
):
    """
    Find, fit, and subtract horizon sources one at a time: scan the horizon
    region for the brightest pixel (find_horizon_sources), fit a source near
    it (fit_source_location; a Gaussian if fit_gaussian, otherwise a point
    source), subtract its simulated visibilities from the XX and YY
    cross-correlations, and repeat on the residual, for up to max_sources
    sources. The data must be a single time step; it is intended for a single
    frequency channel but any number of channels is fit together.

    The simulated visibilities are multiplied by subtraction_gain before they
    are subtracted, so with the default of 0.5 half of each fit source is
    subtracted per iteration and the rest is left for later iterations (the
    loop gain of CLEAN). 1 subtracts each fit source completely.

    The search covers pixels from a zenith angle of min_zenith_angle_deg out
    to the radius max_search_radius, including pixels outside the horizon. It
    only determines where the brightest pixel is looked for: the fit is kept
    within the max_offset_deg of fit_source_location of that pixel, whether or
    not that is inside the search region.

    Stops when the brightest pixel of the search is within stop_sigma
    standard deviations of the mean of the searched pixels (None to never stop
    for this reason), or when the fit flux density is zero.
    fit_kwargs (max_offset_deg, max_fwhm_deg, grid_step_deg) are passed to
    fit_source_location.

    Returns the residual data (a copy; uv is not modified) and a dict of
    arrays with one entry per source: scan_azimuth and scan_flux (the
    brightest pixel of the search, with its radius in the image plane in
    scan_radius), scan_mean and scan_scatter (the mean and standard deviation
    of the searched pixels), the fit parameters (azimuth,
    radius, flux and, if fit_gaussian, major_fwhm, minor_fwhm,
    position_angle), subtracted_flux (flux times subtraction_gain, the flux
    density that was subtracted), and mean_squared_residual after that
    subtraction; and the scalars mean_squared_data before any subtraction and
    subtraction_gain.
    """
    uv_residual = uv.copy()
    pols = list(uv.polarization_array)
    cross_correlations = uv.ant_1_array != uv.ant_2_array
    param_names = ["azimuth", "radius", "flux"]
    if fit_gaussian:
        param_names += ["major_fwhm", "minor_fwhm", "position_angle"]
    sources = {
        name: []
        for name in [
            "scan_azimuth",
            "scan_radius",
            "scan_flux",
            "scan_mean",
            "scan_scatter",
            *param_names,
            "subtracted_flux",
            "mean_squared_residual",
        ]
    }
    mean_squared_data = None
    for source_ind in range(max_sources):
        search = find_horizon_sources(
            uv_residual,
            min_zenith_angle_deg=min_zenith_angle_deg,
            max_radius=max_search_radius,
            min_baseline_lambda=min_baseline_lambda,
            include_w_term=include_w_term,
            speed_of_light=speed_of_light,
            verbose=False,
        )
        azimuths, fluxes = search["azimuth"], search["flux"]
        brightest = np.argmax(fluxes)
        # Mean and standard deviation of the searched pixels
        pixel_mean = np.mean(fluxes)
        scatter = np.std(fluxes)
        if stop_sigma is not None and fluxes[brightest] <= pixel_mean + stop_sigma * scatter:
            print(
                f"Stopping after {source_ind} sources: the brightest pixel "
                f"({fluxes[brightest]:.1f} Jy) is within {stop_sigma:g} sigma of the mean of the "
                f"searched pixels (mean {pixel_mean:.1f} Jy, sigma {scatter:.1f} Jy)."
            )
            break
        fit = fit_source_location(
            uv_residual,
            azimuths[brightest],
            search["radius"][brightest],
            fit_gaussian=fit_gaussian,
            min_baseline_lambda=min_baseline_lambda,
            include_w_term=include_w_term,
            speed_of_light=speed_of_light,
            verbose=False,
            **fit_kwargs,
        )
        if mean_squared_data is None:
            mean_squared_data = fit["mean_squared_data"]
        if fit["flux"] <= 0:
            print("Stopping: the fit flux density is zero.")
            break
        model = subtraction_gain * simulate_source_visibilities(
            uv_residual,
            *(fit[name] for name in param_names),
            include_w_term=include_w_term,
            speed_of_light=speed_of_light,
        )
        for pol in [-5, -6]:  # XX and YY
            uv_residual.data_array[cross_correlations, :, pols.index(pol)] -= model[
                cross_correlations
            ]
        # Mean squared residual after subtracting the fraction subtraction_gain
        # of the source. The fit flux density is the least squares one, so the
        # cost is quadratic in the subtracted fraction g: it falls by
        # (2 g - g^2) times the reduction of the full subtraction.
        fit["mean_squared_residual"] = fit["mean_squared_data"] - (
            2 * subtraction_gain - subtraction_gain**2
        ) * (fit["mean_squared_data"] - fit["mean_squared_residual"])
        fit["subtracted_flux"] = subtraction_gain * fit["flux"]
        sources["scan_azimuth"].append(azimuths[brightest])
        sources["scan_radius"].append(search["radius"][brightest])
        sources["scan_flux"].append(fluxes[brightest])
        sources["scan_mean"].append(pixel_mean)
        sources["scan_scatter"].append(scatter)
        for name in [*param_names, "subtracted_flux", "mean_squared_residual"]:
            sources[name].append(fit[name])
        shape = (
            f", FWHM {fit['major_fwhm']:.3f} x {fit['minor_fwhm']:.3f} deg, "
            f"position angle {fit['position_angle']:.1f} deg"
            if fit_gaussian
            else ""
        )
        print(
            f"Source {source_ind + 1}: scan {fluxes[brightest]:.1f} Jy at azimuth "
            f"{azimuths[brightest]:.2f} deg, radius {search['radius'][brightest]:.4f} "
            f"({(fluxes[brightest] - pixel_mean) / scatter:.1f} sigma above the mean of "
            f"{pixel_mean:.1f} Jy); fit azimuth "
            f"{fit['azimuth']:.3f} deg, radius {fit['radius']:.4f}, "
            f"{fit['flux']:.1f} Jy ({fit['subtracted_flux']:.1f} Jy subtracted){shape}; "
            f"mean squared residual "
            f"{fit['mean_squared_residual']:.1f} Jy^2.",
            flush=True,
        )
    sources = {name: np.array(values) for name, values in sources.items()}
    sources["mean_squared_data"] = mean_squared_data
    sources["subtraction_gain"] = subtraction_gain
    return uv_residual, sources


def image_source_subtraction(
    uv, fit, data_ms_path, output_prefix, include_w_term=True, speed_of_light=299792458.0
):
    """
    Image the data with WSClean before and after subtracting the fits of
    fit_source_location or fit_source_per_frequency (called with
    fit_gaussian=True): the point source fit and the Gaussian fit. With the
    fits of fit_source_per_frequency, each frequency channel has its own model
    subtracted before imaging. The models are subtracted from the XX and YY
    cross-correlations and the residuals are written to measurement sets.
    Images use the default parameters of LWA_calibrate.image_data (Stokes I
    dirty images).

    Writes <output_prefix>_data-image.fits,
    <output_prefix>_point_subtracted-image.fits, and
    <output_prefix>_gaussian_subtracted-image.fits (and the measurement sets
    <output_prefix>_point_subtracted.ms and <output_prefix>_gaussian_subtracted.ms).
    """
    import LWA_calibrate  # Imported here so that the fits do not need its dependencies

    models = {
        "point_subtracted": simulate_source_visibilities(
            uv,
            fit["point_azimuth"],
            fit["point_radius"],
            fit["point_flux"],
            include_w_term=include_w_term,
            speed_of_light=speed_of_light,
        ),
        "gaussian_subtracted": simulate_source_visibilities(
            uv,
            fit["azimuth"],
            fit["radius"],
            fit["flux"],
            major_fwhm=fit["major_fwhm"],
            minor_fwhm=fit["minor_fwhm"],
            position_angle=fit["position_angle"],
            include_w_term=include_w_term,
            speed_of_light=speed_of_light,
        ),
    }
    # mem is the percentage of system memory that WSClean may use
    LWA_calibrate.image_data(f"{output_prefix}_data", data_ms_path, mem=10)
    cross_correlations = uv.ant_1_array != uv.ant_2_array
    pols = list(uv.polarization_array)
    for label, model in models.items():
        uv_subtracted = uv.copy()
        for pol in [-5, -6]:  # XX and YY
            uv_subtracted.data_array[cross_correlations, :, pols.index(pol)] -= model[
                cross_correlations
            ]
        ms_path = f"{output_prefix}_{label}.ms"
        uv_subtracted.write_ms(ms_path, clobber=True, fix_autos=True)
        del uv_subtracted
        LWA_calibrate.image_data(f"{output_prefix}_{label}", ms_path, mem=10)


def image_iterative_subtraction(
    uv, sources, output_prefix, include_w_term=True, speed_of_light=299792458.0
):
    """
    Image the data with WSClean before any subtraction and after subtracting
    each successive source of iterative_source_subtraction (uv is the data
    passed to it and sources the dict it returned). Images use the default
    parameters of LWA_calibrate.image_data.

    Writes <output_prefix>_data-image.fits and
    <output_prefix>_subtracted_NN-image.fits, the data with the first NN
    sources subtracted (each multiplied by the subtraction_gain of
    iterative_source_subtraction). The measurement sets <output_prefix>_data.ms and
    <output_prefix>_subtracted.ms (all sources subtracted) are kept.
    """
    import LWA_calibrate  # Imported here so that the fits do not need its dependencies

    uv.write_ms(f"{output_prefix}_data.ms", clobber=True, fix_autos=True)
    LWA_calibrate.image_data(f"{output_prefix}_data", f"{output_prefix}_data.ms", mem=10)
    uv_residual = uv.copy()
    pols = list(uv.polarization_array)
    cross_correlations = uv.ant_1_array != uv.ant_2_array
    param_names = ["azimuth", "radius", "flux"]
    if "major_fwhm" in sources:
        param_names += ["major_fwhm", "minor_fwhm", "position_angle"]
    for source_ind in range(len(sources["flux"])):
        model = sources.get("subtraction_gain", 1.0) * simulate_source_visibilities(
            uv,
            *(sources[name][source_ind] for name in param_names),
            include_w_term=include_w_term,
            speed_of_light=speed_of_light,
        )
        for pol in [-5, -6]:  # XX and YY
            uv_residual.data_array[cross_correlations, :, pols.index(pol)] -= model[
                cross_correlations
            ]
        uv_residual.write_ms(f"{output_prefix}_subtracted.ms", clobber=True, fix_autos=True)
        LWA_calibrate.image_data(
            f"{output_prefix}_subtracted_{source_ind + 1:02d}",
            f"{output_prefix}_subtracted.ms",
            mem=10,
        )


def find_and_subtract_horizon_sources(
    data_path,
    output_dir,
    full_data_path=None,
    time_step=0,
    min_zenith_angle_deg=80.0,
    max_search_radius=1.12,
    max_fit_offset_deg=0.3,
    max_fwhm_deg=2.0,
    fit_grid_step_deg=0.05,
    min_baseline_lambda=10.0,
    include_w_term=True,
    n_report=10,
    image_subtraction=True,
    fit_per_frequency=True,
    per_frequency_channels=None,
    iterative_subtraction=True,
    iterative_channel=147,
    iterative_max_sources=100,
    iterative_subtraction_gain=0.5,
    iterative_fit_gaussian=True,
    iterative_stop_sigma=5.0,
    speed_of_light=299792458.0,
):
    """
    Search a single time step of data for the brightest source near or outside
    the horizon, fit it as a point source and as a Gaussian, and optionally
    image the data with the fits subtracted, repeat the fit for every
    frequency channel, and iteratively find, fit, and subtract several sources
    in one frequency channel. Results are written to output_dir, with file
    names starting with the name of the measurement set.

    Parameters
    ----------
    data_path : str
        Measurement set with a single time step.
    output_dir : str
        Directory of the outputs. Created if it does not exist.
    full_data_path : str or None
        If not None, a measurement set with several time steps: time step
        time_step of it is written to data_path, unless data_path exists.
    time_step : int
        Index of that time step, in chronological order.
    min_zenith_angle_deg : float
        Inner extent of the search region: the brightest pixel is looked for
        at zenith angles above this (radius above sin(min_zenith_angle_deg)
        in the image plane), including outside the horizon. The search region
        only determines where the brightest pixel is identified; it does not
        limit the fits.
    max_search_radius : float
        Outer extent of the search region, as a radius in the image plane
        (1 is the horizon). The default is about the half width of the WSClean
        images.
    max_fit_offset_deg : float
        The fit position of a source is kept within this distance of the
        brightest pixel, in degrees in the image plane (see max_offset_deg of
        fit_source_location). The default is about two pixels of the search
        (two resolution elements of the array) at 45 MHz.
    max_fwhm_deg : float
        Largest FWHM of the Gaussian fits, in degrees.
    fit_grid_step_deg : float
        Spacing of the grid of positions on which each fit is started.
    min_baseline_lambda : float or None
        Minimum baseline length in wavelengths: shorter baselines (diffuse
        emission) are excluded from the search and the fits. None for no cut.
        The fit sources are still subtracted from all baselines, and the
        images use all baselines.
    include_w_term : bool
        Include the w term of the fringes (see the top of this file).
    n_report : int
        Number of local maxima over azimuth to print.
    image_subtraction : bool
        Image the data with WSClean before and after subtracting the fits
        (image_source_subtraction and image_iterative_subtraction). Needs
        LWA_data_preprocessing on the PYTHONPATH.
    fit_per_frequency : bool
        Also fit the brightest source independently in every frequency
        channel.
    per_frequency_channels : list of int or None
        Frequency channels of the per-frequency fit, e.g. [147] to test on one
        channel; None for all. The images are then of those channels only.
    iterative_subtraction : bool
        Iteratively find, fit, and subtract sources in one frequency channel
        (iterative_source_subtraction).
    iterative_channel : int
        Frequency channel of the iterative subtraction.
    iterative_max_sources : int
        Largest number of iterations (sources) of the iterative subtraction.
    iterative_subtraction_gain : float
        The simulated visibilities of each fit source are multiplied by this
        before they are subtracted. With 0.5 half of the source is subtracted
        per iteration; 1 subtracts it completely.
    iterative_fit_gaussian : bool
        Fit the sources of the iterative subtraction as Gaussians; point
        sources if False.
    iterative_stop_sigma : float or None
        Stop the iterative subtraction when the brightest pixel of the search
        is within this many standard deviations of the mean of the searched
        pixels. None to always run iterative_max_sources iterations.
    speed_of_light : float
        Speed of light in m/s.

    Returns
    -------
    results : dict
        search : output of find_horizon_sources.
        fit : output of fit_source_location for the brightest source.
        frequency_fit : output of fit_source_per_frequency (if
            fit_per_frequency).
        sources : source dict of iterative_source_subtraction (if
            iterative_subtraction).
    """
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)
    if full_data_path is not None:
        write_single_time_step_ms(full_data_path, data_path, time_step=time_step)
    uv = pyuvdata.UVData()
    uv.read(data_path, ignore_single_chan=False)
    print(f"Read {data_path} in {(time.time() - start_time) / 60:.1f} minutes.", flush=True)

    search_kwargs = {
        "min_zenith_angle_deg": min_zenith_angle_deg,
        "min_baseline_lambda": min_baseline_lambda,
        "include_w_term": include_w_term,
        "speed_of_light": speed_of_light,
    }
    fit_kwargs = {
        "max_offset_deg": max_fit_offset_deg,
        "max_fwhm_deg": max_fwhm_deg,
        "grid_step_deg": fit_grid_step_deg,
        "min_baseline_lambda": min_baseline_lambda,
        "include_w_term": include_w_term,
        "speed_of_light": speed_of_light,
    }
    image_kwargs = {"include_w_term": include_w_term, "speed_of_light": speed_of_light}
    results = {}

    filter_start = time.time()
    search = find_horizon_sources(uv, max_radius=max_search_radius, **search_kwargs)
    results["search"] = search
    print(f"Matched filter completed in {(time.time() - filter_start) / 60:.1f} minutes.")
    brightest_pixel = np.argmax(search["flux"])
    print(
        f"Brightest pixel: l {search['l'][brightest_pixel]:.4f}, m {search['m'][brightest_pixel]:.4f} "
        f"(radius {search['radius'][brightest_pixel]:.4f}, azimuth "
        f"{search['azimuth'][brightest_pixel]:.2f} deg), {search['flux'][brightest_pixel]:.1f} Jy."
    )

    # Brightest flux density at each azimuth
    azimuths, fluxes = azimuth_profile(search)
    # Compass azimuths, degrees east of north, from the get_pixel_az_za convention
    compass_azimuths = (azimuths - 90.0) % 360.0
    brightest = np.nanargmax(fluxes)
    print(
        f"Brightest azimuth: {azimuths[brightest]:.2f} deg "
        f"({compass_azimuths[brightest]:.2f} deg east of north), {fluxes[brightest]:.1f} Jy."
    )
    print(
        f"Median {np.nanmedian(fluxes):.2f} Jy, standard deviation {np.nanstd(fluxes):.2f} Jy over azimuth."
    )
    # Local maxima, brightest first
    is_peak = (fluxes > np.roll(fluxes, 1)) & (fluxes >= np.roll(fluxes, -1))
    peak_inds = np.where(is_peak)[0]
    peak_inds = peak_inds[np.argsort(fluxes[peak_inds])[::-1]][:n_report]
    print("Brightest local maxima (azimuth, deg east of north, Jy):")
    for ind in peak_inds:
        print(f"  {azimuths[ind]:8.2f} {compass_azimuths[ind]:8.2f} {fluxes[ind]:10.1f}")

    baseline_label = (
        "all_baselines" if min_baseline_lambda is None else f"min_baseline{min_baseline_lambda:g}"
    )
    output_prefix = (
        f"{output_dir}/{os.path.basename(data_path).removesuffix('.ms')}"
        f"_horizon_fluxes_{baseline_label}"
    )
    np.savez(
        f"{output_prefix}.npz",
        azimuths=azimuths,
        compass_azimuths=compass_azimuths,
        fluxes=fluxes,
        min_zenith_angle_deg=min_zenith_angle_deg,
        max_search_radius=max_search_radius,
        **{f"pixel_{name}": value for name, value in search.items()},
    )
    print(f"Saved {output_prefix}.npz")

    # Fit the location and Gaussian shape of the brightest source, near the
    # brightest pixel
    fit_start = time.time()
    fit = fit_source_location(
        uv,
        search["azimuth"][brightest_pixel],
        search["radius"][brightest_pixel],
        fit_gaussian=True,
        **fit_kwargs,
    )
    results["fit"] = fit
    print(
        f"Brightest source, point source fit: azimuth {fit['point_azimuth']:.3f} deg "
        f"({(fit['point_azimuth'] - 90.0) % 360.0:.3f} deg east of north), radius "
        f"{fit['point_radius']:.4f}, {fit['point_flux']:.1f} Jy "
        f"(brightest pixel of the search: {search['flux'][brightest_pixel]:.1f} Jy)."
    )
    print(
        f"Brightest source, Gaussian fit: azimuth {fit['azimuth']:.3f} deg "
        f"({(fit['azimuth'] - 90.0) % 360.0:.3f} deg east of north), radius "
        f"{fit['radius']:.4f}, {fit['flux']:.1f} Jy, FWHM {fit['major_fwhm']:.3f} x "
        f"{fit['minor_fwhm']:.3f} deg, position angle {fit['position_angle']:.1f} deg east of north "
        f"in the image (the horizon is tangential at {fit['azimuth'] % 180.0:.1f} deg)."
    )
    print(
        f"Mean squared residual: no source {fit['mean_squared_data']:.2f}, point source "
        f"{fit['point_mean_squared_residual']:.2f}, Gaussian {fit['mean_squared_residual']:.2f} Jy^2."
    )
    print(f"Fit completed in {(time.time() - fit_start) / 60:.1f} minutes.")
    fit_path = f"{output_prefix.replace('_horizon_fluxes_', '_brightest_source_fit_')}.npz"
    np.savez(fit_path, **fit)
    print(f"Saved {fit_path}")

    if image_subtraction:
        image_start = time.time()
        image_source_subtraction(
            uv,
            fit,
            data_path,
            output_prefix.replace("_horizon_fluxes_", "_brightest_source_"),
            **image_kwargs,
        )
        print(f"Imaging completed in {(time.time() - image_start) / 60:.1f} minutes.")

    if fit_per_frequency:
        # Fit the brightest source independently in every frequency channel
        fit_start = time.time()
        frequency_label = "per_frequency"
        frequency_data_path = data_path
        if per_frequency_channels is not None:
            # Use only the selected channels, written to their own measurement set
            uv.select(freq_chans=per_frequency_channels)
            frequency_label = "chan" + "_".join(f"{chan:04d}" for chan in per_frequency_channels)
            frequency_data_path = (
                f"{output_dir}/{os.path.basename(data_path).removesuffix('.ms')}_{frequency_label}.ms"
            )
            uv.write_ms(frequency_data_path, clobber=True, fix_autos=True)
        frequency_fit = fit_source_per_frequency(
            uv,
            search["azimuth"][brightest_pixel],
            search["radius"][brightest_pixel],
            fit_gaussian=True,
            **fit_kwargs,
        )
        results["frequency_fit"] = frequency_fit
        print(f"Per-frequency fit completed in {(time.time() - fit_start) / 60:.1f} minutes.")
        fit_path = f"{output_prefix.replace('_horizon_fluxes_', f'_brightest_source_fit_{frequency_label}_')}.npz"
        np.savez(fit_path, **frequency_fit)
        print(f"Saved {fit_path}")
        if image_subtraction:
            image_source_subtraction(
                uv,
                frequency_fit,
                frequency_data_path,
                output_prefix.replace("_horizon_fluxes_", f"_brightest_source_{frequency_label}_"),
                **image_kwargs,
            )
    if iterative_subtraction:
        iterative_start = time.time()
        uv_chan = pyuvdata.UVData()
        uv_chan.read(data_path, ignore_single_chan=False)
        uv_chan.select(freq_chans=[iterative_channel])
        iterative_prefix = (
            f"{output_dir}/{os.path.basename(data_path).removesuffix('.ms')}"
            f"_iterative_chan{iterative_channel:04d}_{baseline_label}"
        )
        _, sources = iterative_source_subtraction(
            uv_chan,
            max_sources=iterative_max_sources,
            subtraction_gain=iterative_subtraction_gain,
            fit_gaussian=iterative_fit_gaussian,
            stop_sigma=iterative_stop_sigma,
            max_search_radius=max_search_radius,
            max_offset_deg=max_fit_offset_deg,
            max_fwhm_deg=max_fwhm_deg,
            grid_step_deg=fit_grid_step_deg,
            **search_kwargs,
        )
        results["sources"] = sources
        np.savez(
            f"{iterative_prefix}_sources.npz",
            min_zenith_angle_deg=min_zenith_angle_deg,
            max_search_radius=max_search_radius,
            max_fit_offset_deg=max_fit_offset_deg,
            max_fwhm_deg=max_fwhm_deg,
            **sources,
        )
        print(f"Saved {iterative_prefix}_sources.npz")
        if image_subtraction:
            image_iterative_subtraction(uv_chan, sources, iterative_prefix, **image_kwargs)
        print(
            f"Iterative subtraction completed in {(time.time() - iterative_start) / 60:.1f} minutes."
        )
    print(f"Total time {(time.time() - start_time) / 60:.1f} minutes.")
    return results


if __name__ == "__main__":
    obs_name = "20260419_055641-055832_44MHz_selfcal_peeled"
    time_step = 0
    find_and_subtract_horizon_sources(
        f"/fast/rbyrne/pipeline_tmp/{obs_name}_time_step{time_step:02d}.ms",
        "/fast/rbyrne/pipeline_tmp/find_horizon_sources",
        full_data_path=f"/lustre/21cmpipe/2026-04-19/{obs_name}.ms",
        time_step=time_step,
    )
