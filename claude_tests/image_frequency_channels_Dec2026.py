# Image frequency channels of a measurement set separately with WSClean, using the
# default parameters of LWA_calibrate.image_data (Stokes I dirty images) unless
# the weighting or polarization is overridden below.
# Writes <image_name>-<channel>-image.fits for each channel (plus
# <image_name>-MFS-image.fits when all channels are imaged). The images are
# plotted in notebooks/plot_fhd_uvf_cubes_Dec2026.ipynb.
#
# Run in environment py311. Takes about 15 seconds per channel (80 minutes for
# 295 channels) and writes two 64 MB files per channel (dirty and image).

import inspect
import os
import subprocess
import time

from casacore import tables

import LWA_calibrate

obs_name = "20260419_055641-055832_44MHz_selfcal_peeled"
ms_path = f"/lustre/21cmpipe/2026-04-19/{obs_name}.ms"
image_dir = "/fast/rbyrne/pipeline_tmp/wsclean_channel_images"
refresh_images = False  # Rerun WSClean even if the channel images exist
# WSClean memory limit in GB. This replaces image_data's "-mem 30" (30% of system
# memory, 151 GB), which fails with std::bad_alloc for single-channel images when
# that much memory is not free.
abs_mem_gb = 20

# Imaging runs: (image name, weight, pol, channels). None for weight or pol uses
# the LWA_calibrate.image_data default ("briggs 0", "I"); None for channels
# images every channel.
runs = [
    # Standard parameters, all channels
    (f"{image_dir}/{obs_name}", None, None, None),
    # Natural weighting, XX, for comparison with the FHD uvf cubes
    (f"{image_dir}/{obs_name}_natural_XX", "natural", "XX", [100]),
]


def image_frequency_channels(
    ms_path,
    image_name,
    weight=None,
    pol=None,
    channels=None,
    refresh_images=False,
    abs_mem_gb=20,
):
    """
    Image frequency channels of a measurement set separately with WSClean.

    Parameters
    ----------
    ms_path : str
        Path to the measurement set.
    image_name : str
        Output prefix. Channel images are <image_name>-<channel>-image.fits,
        with the channel number zero-padded to four digits.
    weight : str or None
        WSClean weighting, e.g. "natural" or "briggs 0". None uses the default
        of LWA_calibrate.image_data.
    pol : str or None
        Polarization, e.g. "I" or "XX". None uses the default of
        LWA_calibrate.image_data.
    channels : list of int or None
        Channels to image, each in its own WSClean run. None images every
        channel in one run.
    refresh_images : bool
        If False, channels whose images exist are not imaged again.
    abs_mem_gb : float
        WSClean memory limit in GB.

    Returns
    -------
    image_paths : list of str
        Paths of the channel images.
    """
    # Default arguments of LWA_calibrate.image_data
    params = {
        name: param.default
        for name, param in inspect.signature(LWA_calibrate.image_data).parameters.items()
        if param.default is not inspect.Parameter.empty
    }
    if weight is None:
        weight = params["weight"]
    if pol is None:
        pol = params["pol"]
    # Same command as LWA_calibrate.image_data, apart from the memory limit
    base_command = [
        params["wsclean_script"],
        "-pol",
        pol,
        "-multiscale",
        "-multiscale-scale-bias",
        str(params["multiscale_scale_bias"]),
        "-size",
        str(params["size"]),
        str(params["size"]),
        "-scale",
        str(params["scale"]),
        "-niter",
        str(params["niter"]),
        "-mgain",
        str(params["mgain"]),
        "-weight",
        *weight.split(),
        "-no-update-model-required",
        "-abs-mem",
        str(abs_mem_gb),
        "-horizon-mask",
        params["horizon_mask"],
        "-auto-threshold",
        str(params["auto_threshold"]),
        "-auto-mask",
        str(params["auto_mask"]),
        "-taper-inner-tukey",
        str(params["taper_inner_tukey"]),
        "-local-rms",
        "-no-reorder",
    ]

    if channels is None:  # Image every channel in one run
        with tables.table(f"{ms_path}/SPECTRAL_WINDOW", ack=False) as spw_table:
            n_freq = spw_table.getcol("CHAN_FREQ").shape[1]
        image_paths = [f"{image_name}-{chan:04d}-image.fits" for chan in range(n_freq)]
        commands = [
            base_command + ["-channels-out", str(n_freq), "-name", image_name, ms_path]
        ]
    else:  # Image each requested channel in its own run
        image_paths = [f"{image_name}-{chan:04d}-image.fits" for chan in channels]
        commands = [
            base_command
            + [
                "-channel-range",
                str(chan),
                str(chan + 1),
                "-name",
                f"{image_name}-{chan:04d}",
                ms_path,
            ]
            for chan, path in zip(channels, image_paths)
            if refresh_images or not os.path.isfile(path)
        ]
    if not refresh_images and all(os.path.isfile(path) for path in image_paths):
        print(f"All {len(image_paths)} channel images of {image_name} exist. Skipping imaging.")
        return image_paths

    os.makedirs(os.path.dirname(image_name), exist_ok=True)
    log_path = f"{image_name}_wsclean.log"
    print(f"Imaging {len(image_paths)} channels of {ms_path}; WSClean output in {log_path}")
    start_time = time.time()
    with open(log_path, "w") as log_file:
        for command in commands:
            subprocess.run(command, check=True, stdout=log_file, stderr=subprocess.STDOUT)
    print(f"Imaging completed in {(time.time() - start_time) / 60.0:.1f} minutes.")
    return image_paths


if __name__ == "__main__":
    for image_name, weight, pol, channels in runs:
        image_frequency_channels(
            ms_path,
            image_name,
            weight=weight,
            pol=pol,
            channels=channels,
            refresh_images=refresh_images,
            abs_mem_gb=abs_mem_gb,
        )
