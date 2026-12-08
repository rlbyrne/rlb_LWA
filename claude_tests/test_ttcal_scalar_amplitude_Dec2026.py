"""Test single-amplitude TTCal peeling of the brightest fit horizon source.

Peels with TTCalY (https://github.com/rlbyrne/TTCalY) using --scalar-amplitude:
a single amplitude is fit per source, frequency channel, and time step. There
are no per-antenna gains, so the source model can be scaled in flux but cannot
be shifted onto other sources. Compare to
test_ttcal_amp_only_save_gains_Dec2026.py (independent gain amplitudes per
antenna) and test_ttcal_reg_save_gains_Dec2026.py (regularized gain phases).

The peeled data are saved as a measurement set and imaged with
LWA_calibrate.image_data (dirty image). The gains are saved to an npz file;
see the gains_path documentation in peel_horizon_sources.peel_sources_ttcalx
for its contents. Every antenna has the same gain, sqrt(amplitude) times the
identity, so the fit amplitude is abs(gain)**2.

Run in environment py311.
"""

import subprocess
import sys
import time

import numpy as np
import pyuvdata

import LWA_calibrate
from peel_horizon_sources import get_horizon_sources, peel_sources_ttcalx


def test_scalar_amplitude_peeling(
    data_path="/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled.ms",
    fits_path="/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled-dirty.fits",
    output_name=(
        "/fast/rbyrne/pipeline_tmp/"
        "20260419_055641-055832_44MHz_selfcal_horizon_peeled_ttcaly_scalar_amp"
    ),
    tmp_dir="/fast/rbyrne/pipeline_tmp/ttcaly_tmp_scalar_amp",
    ttcal_path="/opt/devel/rbyrne/TTCalY",
    n_sources=1,  # Number of horizon sources to peel, brightest first; None for all
    # Sources per TTCalY run (GPU memory); see peel_sources_ttcalx
    max_sources_per_batch=3,
):
    """Peel the brightest horizon sources from data_path with a single amplitude
    per source, frequency channel, and time step, then image.

    Outputs are {output_name}.ms (peeled data), {output_name}_gains.npz
    (peeling gains), and {output_name}-dirty.fits (dirty image). Sources are
    found in the image fits_path, which should be the dirty image of data_path.
    """

    start = time.time()
    gains_path = f"{output_name}_gains.npz"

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
        tmp_dir=tmp_dir,
        scalar_amplitude=True,
        max_sources_per_batch=max_sources_per_batch,
        ttcal_retries=20,  # The GPUs are shared with other jobs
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
        gains = gains_file["gains"]  # (Ntimes, Nsources, Nants, Nfreqs, 2, 2)
        subtracted = gains_file["subtracted"]
        source_names = gains_file["source_names"]
    print(f"Gains saved to {gains_path}.")
    print(
        f"Solutions subtracted: {np.sum(subtracted)}/{subtracted.size} "
        "(time steps x sources)."
    )
    same_for_all_antennas = np.all(gains == gains[:, :, [0]])
    scalar = np.all(gains[..., 0, 0] == gains[..., 1, 1]) and np.all(
        gains[..., [0, 1], [1, 0]] == 0
    )
    print(
        f"Gains identical for all antennas: {same_for_all_antennas}. Gains equal "
        f"for both polarizations with no off-diagonal terms: {scalar}. Max abs "
        f"imaginary part: {np.max(np.abs(gains.imag))}."
    )
    # Fit amplitudes, shape (Ntimes, Nsources, Nfreqs)
    amplitudes = np.abs(gains[:, :, 0, :, 0, 0]) ** 2
    for source_ind, source_name in enumerate(source_names):
        source_amplitudes = amplitudes[:, source_ind]
        print(
            f"    {source_name}: subtracted in {np.sum(subtracted[:, source_ind])}/"
            f"{subtracted.shape[0]} time steps. Amplitude min "
            f"{np.min(source_amplitudes):.3g}, median {np.median(source_amplitudes):.3g}, "
            f"max {np.max(source_amplitudes):.3g}; median per time step: "
            f"{np.array2string(np.median(source_amplitudes, axis=1), precision=3)}",
            flush=True,
        )

    # Image. WSClean can fail with std::bad_alloc when the machine is short on
    # memory, so the imaging is retried.
    image_start = time.time()
    for attempt in range(3):
        try:
            LWA_calibrate.image_data(output_name, f"{output_name}.ms")
            break
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            print("Imaging failed; retrying in 5 minutes.", flush=True)
            time.sleep(300)
    print(
        f"Imaging completed in {(time.time() - image_start) / 60.0:.1f} minutes.",
        flush=True,
    )

    print(f"Finished in {(time.time() - start) / 60.0:.1f} minutes.", flush=True)


if __name__ == "__main__":
    # With the argument "all", peel all horizon sources instead of the brightest
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        test_scalar_amplitude_peeling(
            output_name=(
                "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_"
                "horizon_peeled_ttcaly_scalar_amp_all_sources"
            ),
            tmp_dir="/fast/rbyrne/pipeline_tmp/ttcaly_tmp_scalar_amp_all_sources",
            n_sources=None,
        )
    else:
        test_scalar_amplitude_peeling()
