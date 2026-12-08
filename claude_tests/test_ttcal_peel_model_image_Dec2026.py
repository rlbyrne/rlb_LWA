"""Image the model that was subtracted by the single-source regularized TTCal
peel of test_ttcal_reg_save_gains_Dec2026.py.

Steps:
1. The model visibilities of the peeled horizon source, with no gains applied,
   are regenerated with TTCalY (the same near-field model the peel used) for
   each time step.
2. The peeling gains saved by test_ttcal_reg_save_gains_Dec2026.py are applied
   to the model: V_ij = J_i C_ij J_j^H.
3. Both are saved as measurement sets (copies of the input data with the DATA
   column replaced) and imaged with LWA_calibrate.image_data (dirty images,
   same settings as the other tests):
       {output_name}_source_model.ms           model, no gains applied
       {output_name}_gain_applied_model.ms     model with the peeling gains

The gain-applied model is what the peel subtracted from the data, so its dirty
image should match the difference of the dirty images before and after
peeling.

The source is re-derived from the image (brightest horizon source) exactly as
in test_ttcal_reg_save_gains_Dec2026.py. The output flags are those of the
input data; the few (time step, channel) pairs that flag_sparse_channels
flagged before peeling are not flagged here.

Run in environment py311.
"""

import os
import shutil
import subprocess
import time
import types

import numpy as np
from casacore.tables import table

import LWA_calibrate
from peel_horizon_sources import get_horizon_sources, write_ttcalx_horizon_source_json

data_path = "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled.ms"
fits_path = (
    "/fast/rbyrne/pipeline_tmp/20260419_055641-055832_44MHz_selfcal_peeled-dirty.fits"
)
output_name = (
    "/fast/rbyrne/pipeline_tmp/"
    "20260419_055641-055832_44MHz_selfcal_horizon_peeled_ttcaly_reg"
)
gains_path = f"{output_name}_gains.npz"
tmp_dir = "/fast/rbyrne/pipeline_tmp/ttcaly_model_tmp"
julia_path = "/opt/devel/nkosogor/nkosogor/julia-1.10.4/bin/julia"
ttcal_path = "/opt/devel/rbyrne/TTCalY"

# Writes the model of every emitter in the source file, summed, to the DATA
# column of each single-time-step ms file
julia_script = """
include(joinpath(ARGS[1], "src", "TTCalX.jl"))
using .TTCalX
set_verbosity(:quiet)
init_pycasacore()
sources = read_gpu_sources(ARGS[2])
for ms in ARGS[3:end]
    vis, _, meta, bl, nrows = read_ms_fast(ms; gpu=true, column="DATA")
    mjd = ms_mjd(ms)
    geometric_uvw!(meta, mjd)
    model = GPUVisibilities(meta.Nbase, meta.Nfreq; gpu=true)
    for source in sources
        gpu_genvis!(model, meta, source, meta.phase_center_ra, meta.phase_center_dec, 0.0)
    end
    model.flags .= vis.flags
    write_ms_fast!(ms, model, bl, nrows; column="DATA")
    println("Model written to ", ms)
end
"""

if __name__ == "__main__":

    start = time.time()

    # Source model: the brightest horizon source, as in the peeling test
    source_azimuths, source_fluxes, _ = get_horizon_sources(fits_path)
    brightest_ind = np.argmax(source_fluxes)
    use_source_azimuths = source_azimuths[[brightest_ind]]
    use_source_fluxes = source_fluxes[[brightest_ind]]
    print(
        f"Source: azimuth {use_source_azimuths[0]:.2f} deg, "
        f"flux {use_source_fluxes[0]:.1f} Jy.",
        flush=True,
    )

    os.makedirs(tmp_dir, exist_ok=True)
    source_json_path = os.path.join(tmp_dir, "horizon_sources.json")
    # write_ttcalx_horizon_source_json needs only the telescope location and
    # the frequencies. They are read from the ms tables because reading the
    # file with pyuvdata is slow. The array center is the median antenna
    # position; the emitter is 1e9 m away, so the difference from pyuvdata's
    # telescope location changes its direction by less than 1e-6 deg.
    antenna_table = table(f"{data_path}/ANTENNA", ack=False)
    array_center = np.median(antenna_table.getcol("POSITION"), axis=0)
    antenna_table.close()
    spw_table = table(f"{data_path}/SPECTRAL_WINDOW", ack=False)
    freq_array = np.squeeze(spw_table.getcol("CHAN_FREQ"))
    spw_table.close()
    uv_metadata = types.SimpleNamespace(
        telescope_location=array_center, freq_array=freq_array
    )
    write_ttcalx_horizon_source_json(
        uv_metadata, use_source_azimuths, use_source_fluxes, source_json_path
    )

    with np.load(gains_path) as gains_file:
        gains = gains_file["gains"]  # (Ntimes, Nsources, Nants, Nfreqs, 2, 2)
        gains_mjd = gains_file["mjd"]
        gains_source_names = gains_file["source_names"]
    if gains.shape[1] != 1:
        raise ValueError("This script supports a single peeled source.")
    print(f"Gains source: {gains_source_names[0]}", flush=True)

    # Split the input data into single-time-step ms files (TTCalY processes
    # one time step per file)
    main_table = table(data_path, ack=False)
    time_array = main_table.getcol("TIME")
    ant1 = main_table.getcol("ANTENNA1")
    ant2 = main_table.getcol("ANTENNA2")
    if not np.all(ant1 <= ant2):
        raise ValueError("Expected ANTENNA1 <= ANTENNA2 for all baselines.")
    unique_times = np.unique(time_array)
    if len(unique_times) != len(gains_mjd) or np.max(
        np.abs(unique_times / 86400.0 - gains_mjd)
    ) > 1e-6:
        raise ValueError("Time steps of the data and the gains file do not match.")
    time_ms_paths = []
    for time_ind, time_val in enumerate(unique_times):
        time_ms_path = os.path.join(tmp_dir, f"time{time_ind}.ms")
        shutil.rmtree(time_ms_path, ignore_errors=True)
        rows = np.where(time_array == time_val)[0]
        main_table.selectrows(rows).copy(time_ms_path, deep=True).close()
        time_ms_paths.append(time_ms_path)
    main_table.close()
    print(
        f"Split into {len(time_ms_paths)} time steps in "
        f"{(time.time() - start) / 60.0:.1f} minutes.",
        flush=True,
    )

    # Generate the model visibilities with TTCalY
    julia_script_path = os.path.join(tmp_dir, "write_source_model.jl")
    with open(julia_script_path, "w") as f:
        f.write(julia_script)
    julia_env = os.environ.copy()
    julia_env["JULIA_DEPOT_PATH"] = (
        f"/tmp/julia_{os.environ.get('USER', 'user')}:/opt/devel/nkosogor/nkosogor/julia_depot"
    )
    subprocess.run(
        [
            julia_path,
            f"--project={ttcal_path}",
            julia_script_path,
            ttcal_path,
            source_json_path,
            *time_ms_paths,
        ],
        check=True,
        env=julia_env,
    )
    print(
        f"Model generated at {(time.time() - start) / 60.0:.1f} minutes.", flush=True
    )

    # Output files: copies of the input data with the DATA column replaced
    model_ms_path = f"{output_name}_source_model.ms"
    corrupted_ms_path = f"{output_name}_gain_applied_model.ms"
    for filepath in [model_ms_path, corrupted_ms_path]:
        shutil.rmtree(filepath, ignore_errors=True)
        subprocess.run(["cp", "-r", data_path, filepath], check=True)

    model_table = table(model_ms_path, readonly=False, ack=False)
    corrupted_table = table(corrupted_ms_path, readonly=False, ack=False)
    for time_ind, time_val in enumerate(unique_times):
        rows = np.where(time_array == time_val)[0]  # Row order of the split file
        time_table = table(time_ms_paths[time_ind], ack=False)
        model = time_table.getcol("DATA")  # (Nbls, Nfreqs, 4), pols xx, xy, yx, yy
        time_table.close()
        if model.shape[0] != len(rows):
            raise ValueError("Unexpected number of rows in the split file.")
        autos = ant1[rows] == ant2[rows]
        model[autos] = 0  # TTCalY does not model the autocorrelations

        # Apply the gains, V_ij = J_i C_ij J_j^H
        jones1 = gains[time_ind, 0, ant1[rows]]  # (Nbls, Nfreqs, 2, 2)
        jones2 = gains[time_ind, 0, ant2[rows]]
        coherency = model.reshape(model.shape[0], model.shape[1], 2, 2)
        corrupted = np.einsum(
            "bfik,bfkl,bfjl->bfij", jones1, coherency, np.conj(jones2), optimize=True
        ).reshape(model.shape)
        corrupted[autos] = 0

        model_table.selectrows(rows).putcol("DATA", model.astype(np.complex64))
        corrupted_table.selectrows(rows).putcol(
            "DATA", corrupted.astype(np.complex64)
        )
        print(f"Time step {time_ind}: model and gain-applied model saved.", flush=True)
    model_table.close()
    corrupted_table.close()

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"Measurement sets written at {(time.time() - start) / 60.0:.1f} minutes.",
        flush=True,
    )

    # Image
    for filepath in [model_ms_path, corrupted_ms_path]:
        LWA_calibrate.image_data(filepath[: -len(".ms")], filepath)
    print(f"Finished in {(time.time() - start) / 60.0:.1f} minutes.", flush=True)
