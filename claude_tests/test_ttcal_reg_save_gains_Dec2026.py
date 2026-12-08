"""Test regularized TTCal peeling of the brightest fit horizon source, saving
the peeling gains.

Peels with TTCalY (https://github.com/rlbyrne/TTCalY), a fork of TTCalX that
can save the peeling gains. Regularization settings match the previous
production run (max offset 2 deg, taper 5 deg), as in the ttcalx_reg mode of
test_horizon_peeling_modes_Nov2026.py. The peeled data are saved as a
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
    "20260419_055641-055832_44MHz_selfcal_horizon_peeled_ttcaly_reg"
)
gains_path = f"{output_name}_gains.npz"
ttcal_path = "/opt/devel/rbyrne/TTCalY"
reg = (2, 5)  # Max offset 2 deg, taper 5 deg

if __name__ == "__main__":

    start = time.time()

    # Find horizon sources and keep the brightest
    source_azimuths, source_fluxes, source_fwhms = get_horizon_sources(fits_path)
    brightest_ind = np.argmax(source_fluxes)
    use_source_azimuths = source_azimuths[[brightest_ind]]
    use_source_fluxes = source_fluxes[[brightest_ind]]
    print(
        f"Found {len(source_fluxes)} horizon sources in {(time.time() - start) / 60.0:.1f} "
        f"minutes. Peeling brightest only: azimuth {use_source_azimuths[0]:.2f} deg, "
        f"flux {use_source_fluxes[0]:.1f} Jy.",
        flush=True,
    )

    # Peel
    peel_start = time.time()
    uv = pyuvdata.UVData()
    uv.read(data_path, ignore_single_chan=False)
    data_peeled = peel_sources_ttcalx(
        uv,
        use_source_azimuths,
        use_source_fluxes,
        tmp_dir="/fast/rbyrne/pipeline_tmp/ttcaly_tmp_reg",
        reg=reg,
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
    print(
        f"Solutions subtracted: {np.sum(subtracted)}/{subtracted.size} "
        "(time steps x sources).",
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
