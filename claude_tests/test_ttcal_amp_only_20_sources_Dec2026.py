"""Test amplitude-only TTCal peeling of the 20 brightest fit horizon sources,
saving the peeling gains.

Same as test_ttcal_amp_only_save_gains_Dec2026.py, but with 20 sources instead
of one, each modeled as a point source and solved as its own direction. As
compared to test_ttcal_reg_save_gains_Dec2026.py, instead of regularizing the
gain phases, only the gain amplitudes are fit (TTCalY --amplitude-only: real
diagonal gains >= 0), so the source model cannot be shifted onto other
sources. Peels with TTCalY (https://github.com/rlbyrne/TTCalY). The peeled data are saved as a
measurement set and imaged with LWA_calibrate.image_data (dirty image). The
gains are saved to an npz file; see the gains_path documentation in
peel_horizon_sources.peel_sources_ttcalx for its contents.

Run in environment py311.
"""

import time

import numpy as np
import pyuvdata

import LWA_calibrate
from peel_horizon_sources import get_horizon_sources, peel_sources_ttcalx

data_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled.ms"
fits_path = (
    "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled-dirty.fits"
)
output_name = (
    "/fast/rbyrne/pipeline_tmp/"
    "20260419_055641-055832_44MHz_selfcal_horizon_peeled_ttcaly_amp_20src"
)
gains_path = f"{output_name}_gains.npz"
ttcal_path = "/opt/devel/rbyrne/TTCalY"
n_sources = 20  # Number of horizon sources to peel, brightest first

if __name__ == "__main__":

    start = time.time()

    # Find horizon sources and keep the brightest n_sources
    source_azimuths, source_fluxes, source_fwhms = get_horizon_sources(fits_path)
    brightest_inds = np.argsort(source_fluxes)[::-1][:n_sources]
    use_source_azimuths = source_azimuths[brightest_inds]
    use_source_fluxes = source_fluxes[brightest_inds]
    print(
        f"Found {len(source_fluxes)} horizon sources in {(time.time() - start) / 60.0:.1f} "
        f"minutes. Peeling the brightest {len(use_source_fluxes)}:",
        flush=True,
    )
    for azimuth, flux in zip(use_source_azimuths, use_source_fluxes):
        print(f"    azimuth {azimuth:.2f} deg, flux {flux:.1f} Jy", flush=True)

    # Peel
    peel_start = time.time()
    uv = pyuvdata.UVData()
    uv.read(data_path, ignore_single_chan=False)
    data_peeled = peel_sources_ttcalx(
        uv,
        use_source_azimuths,
        use_source_fluxes,
        tmp_dir="/fast/rbyrne/pipeline_tmp/ttcaly_tmp_amp_20src",
        amplitude_only=True,
        ttcal_path=ttcal_path,
        gains_path=gains_path,
    )
    data_peeled.write_ms(f"{output_name}.ms", fix_autos=True, clobber=True)
    del data_peeled
    print(
        f"Peeling completed in {(time.time() - peel_start) / 60.0:.1f} minutes.",
        flush=True,
    )

    # Summarize the saved gains
    with np.load(gains_path) as gains_file:
        gains = gains_file["gains"]
        subtracted = gains_file["subtracted"]
        source_names = gains_file["source_names"]
    print(f"Gains saved to {gains_path}.")
    print(
        f"Gains shape (Ntimes, Nsources, Nants, Nfreqs, 2, 2): {gains.shape}. "
        f"Sources: {list(source_names)}."
    )
    diagonal_gains = gains[..., [0, 1], [0, 1]]
    print(
        f"Max abs imaginary part of the gains: {np.max(np.abs(diagonal_gains.imag))}. "
        f"Gain amplitude min {np.min(diagonal_gains.real):.3g}, "
        f"median {np.median(diagonal_gains.real):.3g}, "
        f"max {np.max(diagonal_gains.real):.3g}."
    )
    print(
        f"Solutions subtracted: {np.sum(subtracted)}/{subtracted.size} "
        "(time steps x sources).",
        flush=True,
    )
    for source_ind, source_name in enumerate(source_names):
        source_gains = diagonal_gains[:, source_ind].real
        print(
            f"    {source_name}: subtracted in {np.sum(subtracted[:, source_ind])}/"
            f"{subtracted.shape[0]} time steps, median gain amplitude "
            f"{np.median(source_gains):.3g}",
            flush=True,
        )

    # Image
    image_start = time.time()
    LWA_calibrate.image_data(output_name, f"{output_name}.ms")
    print(
        f"Imaging completed in {(time.time() - image_start) / 60.0:.1f} minutes.",
        flush=True,
    )

    print(f"Finished in {(time.time() - start) / 60.0:.1f} minutes.", flush=True)
