"""Image the model that was subtracted by the single-source amplitude-only
TTCal peel of test_ttcal_amp_only_save_gains_Dec2026.py.

The model visibilities of the peeled horizon source with no gains applied are
the same as for the regularized peel, so they are taken from the measurement
set written by test_ttcal_peel_model_image_Dec2026.py
({reg_output_name}_source_model.ms). The amplitude-only peeling gains are
applied to them, V_ij = J_i C_ij J_j^H, and the result is saved as
{output_name}_gain_applied_model.ms and imaged with LWA_calibrate.image_data
(dirty image, same settings as the other tests). The dirty images of the
model without and with the gains are then plotted side by side.

The gain-applied model is what the peel subtracted from the data, so its dirty
image should match the difference of the dirty images before and after
peeling.

Run in environment py311.
"""

import shutil
import subprocess
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from casacore.tables import table

import LWA_calibrate

root = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_horizon_peeled"
reg_output_name = f"{root}_ttcaly_reg"
output_name = f"{root}_ttcaly_amp"
gains_path = f"{output_name}_gains.npz"
model_ms_path = f"{reg_output_name}_source_model.ms"  # Model with no gains applied
corrupted_ms_path = f"{output_name}_gain_applied_model.ms"
plot_path = f"{output_name}_gain_applied_model-dirty.png"
# Compass azimuth and elevation of the peeled source in the model image (deg)
source_az_deg = 317.0
source_el_deg = 0.9

if __name__ == "__main__":

    start = time.time()

    with np.load(gains_path) as gains_file:
        gains = gains_file["gains"]  # (Ntimes, Nsources, Nants, Nfreqs, 2, 2)
        gains_mjd = gains_file["mjd"]
        gains_source_names = gains_file["source_names"]
    if gains.shape[1] != 1:
        raise ValueError("This script supports a single peeled source.")
    print(f"Gains source: {gains_source_names[0]}", flush=True)

    shutil.rmtree(corrupted_ms_path, ignore_errors=True)
    subprocess.run(["cp", "-r", model_ms_path, corrupted_ms_path], check=True)

    corrupted_table = table(corrupted_ms_path, readonly=False, ack=False)
    time_array = corrupted_table.getcol("TIME")
    ant1 = corrupted_table.getcol("ANTENNA1")
    ant2 = corrupted_table.getcol("ANTENNA2")
    unique_times = np.unique(time_array)
    if (
        len(unique_times) != len(gains_mjd)
        or np.max(np.abs(unique_times / 86400.0 - gains_mjd)) > 1e-6
    ):
        raise ValueError("Time steps of the data and the gains file do not match.")
    for time_ind, time_val in enumerate(unique_times):
        rows = np.where(time_array == time_val)[0]
        time_table = corrupted_table.selectrows(rows)
        model = time_table.getcol("DATA")  # (Nbls, Nfreqs, 4), pols xx, xy, yx, yy
        autos = ant1[rows] == ant2[rows]
        # Apply the gains, V_ij = J_i C_ij J_j^H
        jones1 = gains[time_ind, 0, ant1[rows]]  # (Nbls, Nfreqs, 2, 2)
        jones2 = gains[time_ind, 0, ant2[rows]]
        coherency = model.reshape(model.shape[0], model.shape[1], 2, 2)
        corrupted = np.einsum(
            "bfik,bfkl,bfjl->bfij", jones1, coherency, np.conj(jones2), optimize=True
        ).reshape(model.shape)
        corrupted[autos] = 0
        time_table.putcol("DATA", corrupted.astype(np.complex64))
        print(f"Time step {time_ind}: gain-applied model saved.", flush=True)
    corrupted_table.close()
    print(
        f"Measurement set written at {(time.time() - start) / 60.0:.1f} minutes.",
        flush=True,
    )

    LWA_calibrate.image_data(corrupted_ms_path[: -len(".ms")], corrupted_ms_path)

    # Plot the dirty images of the model without and with the gains
    header = fits.getheader(f"{corrupted_ms_path[: -len('.ms')]}-dirty.fits")
    images = {
        "Model, no gains": np.squeeze(
            fits.getdata(f"{model_ms_path[: -len('.ms')]}-dirty.fits")
        ),
        "Model with amplitude-only gains": np.squeeze(
            fits.getdata(f"{corrupted_ms_path[: -len('.ms')]}-dirty.fits")
        ),
    }
    pixel_rad = np.radians(np.abs(header["CDELT2"]))
    x_center = header["CRPIX1"] - 1
    y_center = header["CRPIX2"] - 1
    horizon_radius = 1 / pixel_rad
    az = np.radians(source_az_deg)
    el = np.radians(source_el_deg)
    x_source = x_center - np.cos(el) * np.sin(az) / pixel_rad
    y_source = y_center + np.cos(el) * np.cos(az) / pixel_rad
    theta = np.linspace(0, 2 * np.pi, 400)
    zoom_halfwidth = 200  # pixels
    fig, axes = plt.subplots(2, 3, figsize=(21, 12.5))
    for row, (title, image) in enumerate(images.items()):
        peak_ind = np.unravel_index(np.argmax(image), image.shape)
        print(
            f"{title}: peak {np.max(image):.1f} Jy/beam at x {peak_ind[1]}, "
            f"y {peak_ind[0]}; min {np.min(image):.1f} Jy/beam; value at the "
            f"source {image[int(round(y_source)), int(round(x_source))]:.1f} Jy/beam.",
            flush=True,
        )
        for col, (color_limit, zoom) in enumerate([(20, False), (2, False), (300, True)]):
            ax = axes[row, col]
            plot = ax.imshow(
                image,
                origin="lower",
                cmap="RdBu_r",
                vmin=-color_limit,
                vmax=color_limit,
                interpolation="nearest",
            )
            ax.plot(
                x_center + horizon_radius * np.cos(theta),
                y_center + horizon_radius * np.sin(theta),
                "k-",
                lw=0.6,
            )
            if zoom:
                ax.set_xlim(x_source - zoom_halfwidth, x_source + zoom_halfwidth)
                ax.set_ylim(y_source - zoom_halfwidth, y_source + zoom_halfwidth)
                ax.set_title(f"{title}: zoom on the source")
            else:
                ax.plot(x_source, y_source, "o", mfc="none", mec="k", ms=14)
                ax.set_title(f"{title}: color range +/-{color_limit} Jy/beam")
            ax.set_xlabel("x (pixels)")
            ax.set_ylabel("y (pixels)")
            fig.colorbar(plot, ax=ax, label="Jy/beam", shrink=0.85)
    fig.suptitle(
        "Dirty images of the single-source peel model "
        "(black circle: horizon; open circle: peeled source)"
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=110)
    print(f"Plot saved to {plot_path}")
    print(f"Finished in {(time.time() - start) / 60.0:.1f} minutes.", flush=True)
