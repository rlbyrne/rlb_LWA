"""Test source peeling, comparing five modes:
ttcalx and calico on the brightest fit horizon source, each with
and without regularization, plus ttcalx_rfi, which instead peels only the
near-field RFI (horizon) source from the default TTCalX RFI model, with no
sky sources and no fit horizon sources. The ttcalx modes run the TTCalY fork
(/opt/devel/rbyrne/TTCalY) rather than the original TTCalX install.
Regularization settings match the previous production run (max offset 2 deg,
taper 5 deg). Outputs are saved as measurement sets and imaged with
LWA_calibrate.image_data (dirty images, same settings as the input image).

Run in environment py311. Mode names may be given as command-line arguments
to run a subset of the modes.

The __main__ guard is required: calico's peeling_wrapper uses a forkserver
multiprocessing pool that preloads __main__, re-executing any unguarded
module-level code in every worker.
"""

import sys
import time
import traceback

import numpy as np
import pyuvdata

import LWA_calibrate
from peel_horizon_sources import (
    get_horizon_sources,
    peel_sources,
    peel_sources_ttcalx,
)

data_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled.ms"
fits_path = (
    "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled-dirty.fits"
)
output_root = (
    "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_horizon_peeled"
)
# TTCal install directory: TTCalY (https://github.com/rlbyrne/TTCalY), a fork
# of TTCalX
ttcal_path = "/opt/devel/rbyrne/TTCalY"
# TTCalY's reference near-field RFI model (identical to the production copy at
# /lustre/gh/calibration/pipeline/reference/sources/rfi_43.2_ver20251101.json).
# Passing it also routes the run through zest_sky_rfi.jl, which guards against
# diverged solutions; ttcal_gpu.jl subtracts them unguarded.
rfi_sources_path = f"{ttcal_path}/sources/rfi_43.2_ver20251101.json"

if __name__ == "__main__":

    start = time.time()

    def read_data():
        uv = pyuvdata.UVData()
        uv.read(data_path, ignore_single_chan=False)
        return uv

    def peel_ttcalx_rfi(suffix="ttcalx_rfi", reg=None):
        # Peel only the near-field RFI (horizon) source in rfi_sources_path
        # with TTCalX. The sky source list is empty: no catalog sources and
        # no fit horizon sources. LWA_calibrate.peel_sources writes the
        # output MS itself.
        empty_sky_path = "/fast/rbyrne/pipeline_tmp/ttcalx_empty_sky.json"
        with open(empty_sky_path, "w") as f:
            f.write("[]")
        LWA_calibrate.peel_sources(
            f"{output_root}_{suffix}.ms",
            data_path,
            ttcal_path=ttcal_path,
            peel_sources_path=empty_sky_path,
            rfi_sources_path=rfi_sources_path,
            reg=reg,
        )
        return None

    modes = {
        "ttcalx_noreg": lambda: peel_sources_ttcalx(
            read_data(),
            use_source_azimuths,
            use_source_fluxes,
            tmp_dir="/fast/rbyrne/pipeline_tmp/ttcalx_tmp_noreg",
            ttcal_path=ttcal_path,
            reg=None,
        ),
        "ttcalx_reg": lambda: peel_sources_ttcalx(
            read_data(),
            use_source_azimuths,
            use_source_fluxes,
            tmp_dir="/fast/rbyrne/pipeline_tmp/ttcalx_tmp_reg",
            ttcal_path=ttcal_path,
            reg=(2, 5),
        ),
        "calico_noreg": lambda: peel_sources(
            read_data(),
            use_source_azimuths,
            use_source_fluxes,
            source_fwhms=use_source_fwhms,  # Gaussian source model
            max_source_offset_deg=None,
            source_offset_taper_deg=None,
        ),
        "calico_reg": lambda: peel_sources(
            read_data(),
            use_source_azimuths,
            use_source_fluxes,
            source_fwhms=use_source_fwhms,  # Gaussian source model
            max_source_offset_deg=2,
            source_offset_taper_deg=5,
        ),
        "ttcalx_rfi": peel_ttcalx_rfi,
        "ttcalx_rfi_reg": lambda: peel_ttcalx_rfi(suffix="ttcalx_rfi_reg", reg=(2, 5)),
    }

    run_modes = sys.argv[1:] if len(sys.argv) > 1 else list(modes)
    unknown = set(run_modes) - set(modes)
    if unknown:
        raise ValueError(f"Unknown modes {unknown}. Options are {list(modes)}.")
    print(f"Running modes: {run_modes}", flush=True)

    if any(mode not in ("ttcalx_rfi", "ttcalx_rfi_reg") for mode in run_modes):
        # Horizon source finding, not needed by the ttcalx_rfi modes
        source_azimuths, source_fluxes, source_fwhms = get_horizon_sources(fits_path)
        brightest_ind = np.argmax(source_fluxes)
        use_source_azimuths = source_azimuths[[brightest_ind]]
        use_source_fluxes = source_fluxes[[brightest_ind]]
        use_source_fwhms = source_fwhms[[brightest_ind]]
        print(
            f"Found {len(source_fluxes)} horizon sources in {(time.time() - start) / 60.0:.1f} "
            f"minutes. Peeling brightest only: azimuth {use_source_azimuths[0]:.2f} deg, "
            f"flux {use_source_fluxes[0]:.1f} Jy, FWHM {use_source_fwhms[0]:.2f} deg.",
            flush=True,
        )

    for mode in run_modes:
        peel_func = modes[mode]
        mode_start = time.time()
        output_name = f"{output_root}_{mode}"
        try:
            data_peeled = peel_func()
            if data_peeled is not None:
                data_peeled.write_ms(f"{output_name}.ms", fix_autos=True, clobber=True)
                del data_peeled
            print(
                f"{mode}: peeling completed in {(time.time() - mode_start) / 60.0:.1f} minutes.",
                flush=True,
            )
            image_start = time.time()
            LWA_calibrate.image_data(output_name, f"{output_name}.ms")
            print(
                f"{mode}: imaging completed in {(time.time() - image_start) / 60.0:.1f} minutes.",
                flush=True,
            )
        except Exception:
            print(f"{mode} FAILED:", flush=True)
            traceback.print_exc()

    print(
        f"All modes finished in {(time.time() - start) / 60.0:.1f} minutes.", flush=True
    )
