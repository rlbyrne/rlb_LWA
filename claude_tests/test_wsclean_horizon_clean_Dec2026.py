"""Test cleaning horizon sources with WSClean.

A fits mask restricts cleaning to a ring just inside the horizon: elevations
between min_elevation_deg and max_elevation_deg. The images are SIN
projections centered on zenith, so a pixel's distance from the image center in
direction cosines is r = cos(elevation), the horizon is r = 1, and the mask is
cos(max_elevation_deg) < r < cos(min_elevation_deg).

The mask cannot extend to the horizon or beyond it, because WSClean's
prediction is not consistent with its imaging there. Predicting visibilities
from a model image of single 1 Jy pixels and re-imaging them returns 1.00
Jy/beam at elevations of 5.6 deg and above, 1.2-1.4 at 2.8-3.6 deg, 3.6 at 2.1
deg, 5.4 at 0.9 deg, 7.1 just outside the horizon, and 1.9 at r = 1.08. A
major iteration over-subtracts by this factor times mgain, so the clean
diverges where the product exceeds 2: the residual peak changes sign and grows
at each major iteration. This happened with the mask r > cos(10 deg)
(everything below 10 deg elevation plus everything outside the horizon), and
more slowly with min_elevation_deg = 2 and mgain = 0.8. Set
include_outside_horizon to True to reproduce the divergence.

Three modes are run, each cleaning its images independently:
    integrated    one image from all times and frequency channels
    per_time      one image per time step (WSClean -intervals-out)
    per_channel   one image per frequency channel (WSClean -channels-out,
                  without -join-channels)

Outputs are fits files in output_dir, named {mode}[-tNNNN][-NNNN]-{type}.fits
where type is dirty, image (restored), residual, model, or psf. The per_channel
mode also produces MFS images, which are the averages of the per-channel
images. The mask is saved to output_dir/horizon_clean_mask.fits.

The measurement set is not modified (-no-update-model-required).

Run in environment py311. Mode names may be given as command-line arguments
to run a subset of the modes.
"""

import os
import subprocess
import sys
import time
import traceback

import numpy as np
from astropy.io import fits
from casacore.tables import table

data_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled.ms"
output_dir = (
    "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_horizon_clean"
)
mask_path = f"{output_dir}/horizon_clean_mask.fits"
wsclean_script = "/opt/bin/wsclean"

# Mask: clean between these elevations. Cleaning closer to the horizon or
# outside it diverges (see docstring).
min_elevation_deg = 4.0
max_elevation_deg = 10.0
include_outside_horizon = False  # If True, clean everything below max_elevation_deg

# Imaging settings, matching LWA_calibrate.image_data
size = 4096
scale_deg = 0.03125
weight = "briggs 0"
taper_inner_tukey = 30
multiscale_scale_bias = 0.8

# Cleaning settings
niter = 20000  # Max minor iterations per image
nmiter = 10  # Max major iterations per image
mgain = 0.6  # Low, for stability near the horizon (see docstring)
# Components found down to auto_mask sigma define the auto-mask (within the
# fits mask); those positions are then cleaned down to auto_threshold sigma.
# These are shallower than the LWA_calibrate.image_data defaults (3 and 0.5)
# because the noise estimate is uncertain at the horizon, where the background
# is high and varies quickly. -local-rms is used for the same reason.
auto_mask = 5
auto_threshold = 2
threads = 16
mem_percent = 30


def make_horizon_mask():
    # Mask value 1 where cleaning is allowed. The header is minimal: WSClean
    # requires only that the mask dimensions match the image.
    pixel_rad = np.radians(scale_deg)
    center_pixel = size // 2  # WSClean puts the phase center at this 0-indexed pixel
    y, x = np.indices((size, size))
    radius = np.hypot(x - center_pixel, y - center_pixel) * pixel_rad
    mask = radius > np.cos(np.radians(max_elevation_deg))
    if not include_outside_horizon:
        mask &= radius < np.cos(np.radians(min_elevation_deg))
    header = fits.Header()
    header["BUNIT"] = "mask"
    header["COMMENT"] = (
        "1: cleaning allowed; 0: not allowed. See test_wsclean_horizon_clean_Dec2026.py"
    )
    fits.writeto(
        mask_path,
        mask.astype(np.float32).reshape(1, 1, size, size),
        header,
        overwrite=True,
    )
    print(
        f"Mask saved to {mask_path}: {100 * np.mean(mask):.1f}% of the image "
        "can be cleaned.",
        flush=True,
    )


def run_wsclean(name, extra_args=[]):
    subprocess.run(
        [
            wsclean_script,
            "-j",
            str(threads),
            "-mem",
            str(mem_percent),
            "-pol",
            "I",
            "-size",
            str(size),
            str(size),
            "-scale",
            str(scale_deg),
            "-weight",
            *weight.split(),
            "-taper-inner-tukey",
            str(taper_inner_tukey),
            "-multiscale",
            "-multiscale-scale-bias",
            str(multiscale_scale_bias),
            "-niter",
            str(niter),
            "-nmiter",
            str(nmiter),
            "-mgain",
            str(mgain),
            "-fits-mask",
            mask_path,
            "-auto-mask",
            str(auto_mask),
            "-auto-threshold",
            str(auto_threshold),
            "-local-rms",
            "-no-update-model-required",
            *extra_args,
            "-name",
            f"{output_dir}/{name}",
            data_path,
        ],
        check=True,
    )


if __name__ == "__main__":

    start = time.time()
    os.makedirs(output_dir, exist_ok=True)

    main_table = table(data_path, ack=False)
    Ntimes = len(np.unique(main_table.getcol("TIME")))
    main_table.close()
    spw_table = table(f"{data_path}/SPECTRAL_WINDOW", ack=False)
    Nfreqs = np.squeeze(spw_table.getcol("CHAN_FREQ")).size
    spw_table.close()
    print(f"Data has {Ntimes} time steps and {Nfreqs} frequency channels.", flush=True)

    modes = {
        "integrated": lambda: run_wsclean("integrated", ["-no-reorder"]),
        "per_time": lambda: run_wsclean(
            "per_time", ["-no-reorder", "-intervals-out", str(Ntimes)]
        ),
        # Without -join-channels each channel is cleaned independently. The
        # data are reordered (WSClean's default for channel imaging) into
        # temporary files in output_dir.
        "per_channel": lambda: run_wsclean(
            "per_channel", ["-channels-out", str(Nfreqs), "-temp-dir", output_dir]
        ),
    }
    run_modes = sys.argv[1:] if len(sys.argv) > 1 else list(modes)
    unknown = set(run_modes) - set(modes)
    if unknown:
        raise ValueError(f"Unknown modes {unknown}. Options are {list(modes)}.")
    print(f"Running modes: {run_modes}", flush=True)

    make_horizon_mask()

    for mode in run_modes:
        mode_start = time.time()
        try:
            modes[mode]()
            print(
                f"{mode}: completed in {(time.time() - mode_start) / 60.0:.1f} minutes.",
                flush=True,
            )
        except Exception:
            print(f"{mode} FAILED:", flush=True)
            traceback.print_exc()

    print(f"All modes finished in {(time.time() - start) / 60.0:.1f} minutes.", flush=True)
