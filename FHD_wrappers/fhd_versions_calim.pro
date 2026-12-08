pro fhd_versions_calim
  except=!except
  !except=0
  heap_gc
  set_plot, 'z'  ;use the Z buffer so plotting works without an X display

  args = Command_Line_Args(count=nargs)
  output_directory = args[0]
  version = args[1]
  vis_file_list = args[2]

  ;output_directory = '/fast/rbyrne/fhd_outputs'
  ;version = 'rlb_process_LWA_Jan2026'
  ;vis_file_list = '/fast/rbyrne/20260127_120020_32MHz.uvfits'

  case version of

    'rlb_image_LWA_May2024': begin
        recalculate_all = 1
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/home/rbyrne/rlb_LWA/LWAbeam_2015.fits'
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 4
        image_filter_fn = "filter_uv_natural"
        split_ps_export = 0  ;do not attempt even-odd splitting, required when only one time step is present
        save_uvf = 1
        beam_nfreq_avg = 1  ;do not average beam
    end

    'rlb_image_LWA_v2_branch_May2024': begin
        recalculate_all = 1
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/home/rbyrne/rlb_LWA/LWAbeam_2015.fits'
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 4
        image_filter_fn = "filter_uv_natural"
        split_ps_export = 0  ;do not attempt even-odd splitting, required when only one time step is present
        save_uvf = 1
        beam_nfreq_avg = 1  ;do not average beam
    end

    'rlb_LWA_model_diffuse_Jul2024': begin
      recalculate_all = 1
      instrument = 'lwa'
      import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
      calibrate_visibilities = 0
      return_cal_visibilities = 0
      model_visibilities = 1
      diffuse_model = "/fast/rbyrne/skymodels/ovro_lwa_sky_map_46.992MHz_nside512.skyh5"
      diffuse_units_kelvin = 1
      model_catalog_file_path = '/fast/rbyrne/skymodels/Gasperin2020_sources_plus_48MHz.skyh5'
      n_pol = 2
      ;snapshot_healpix_export = 0
      image_filter_fn = "filter_uv_optimal"
      split_ps_export = 0  ;do not attempt even-odd splitting, required when only one time step is present
      save_uvf = 1
    end

    'rlb_process_LWA_Sept2024': begin
        recalculate_all = 1
        instrument = 'lwa'
        ;import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_avg_41to82_MROsoil_efields.fits'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        kernel_window = 'Blackman-Harris^2'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
    end

    'rlb_process_LWA_old_beam_Nov2024': begin
        recalculate_all = 1
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/home/rbyrne/rlb_LWA/LWAbeam_2015.fits'
        kernel_window = 'Blackman-Harris^2'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
    end

    'rlb_process_LWA_uvbeam_support_branch_Dec2024': begin
        recalculate_all = 1
        instrument = 'lwa'
        ;import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_avg_41to82_MROsoil_efields.fits'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        kernel_window = 'Blackman-Harris^2'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
    end

    'rlb_process_LWA_Jan2025': begin
        recalculate_all = 1
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        kernel_window = 'Blackman-Harris^2'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
    end

    'rlb_process_LWA_highres_beam_Jan2025': begin
        recalculate_all = 1
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        kernel_window = 'Blackman-Harris^2'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1  ;average beam
    end

    'rlb_vincent_sims_Apr2025': begin
      recalculate_all = 1
      instrument = 'lwa'
      import_pyuvdata_beam_filepath = '/lustre/rbyrne/vincent_sims/airy_efield_10m.fits'
      calibrate_visibilities = 0
      return_cal_visibilities = 0
      model_visibilities = 0
      n_pol = 2
      ;snapshot_healpix_export = 0
      image_filter_fn = "filter_uv_optimal"
      split_ps_export = 0  ;do not attempt even-odd splitting, required when only one time step is present
      save_uvf = 1
      ps_nfreq_avg = 1  ;do not average in frequency
      n_avg = 1  ;do not average in frequency
    end

    'rlb_process_LWA_Jan2026': begin
        recalculate_all = 0
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
    end

    'rlb_process_LWA_uvbeam_support_branch_Feb2026': begin
        recalculate_all = 0
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
    end

    'rlb_process_LWA_real_beam_Feb2026': begin
        recalculate_all = 0
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields_abs_value.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
    end

    'rlb_process_LWA_all_ones_Feb2026': begin
        recalculate_all = 0
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
        image_filter_fn = "filter_uv_natural"
    end

    'rlb_process_LWA_natural_weighting_Feb2026': begin
        recalculate_all = 0
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
        image_filter_fn = "filter_uv_natural"
    end

    'rlb_process_LWA_Apr2026': begin
        recalculate_all = 0
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
        image_filter_fn = "filter_uv_natural"
        ps_nfreq_avg = 1  ;do not average in frequency (Healpix cubes)
        n_avg = 1  ;do not average in frequency (uvf cubes)
    end

    'rlb_process_LWA_modified_kernel_Apr2026': begin
        recalculate_all = 0
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
        image_filter_fn = "filter_uv_natural"
        ps_nfreq_avg = 1  ;do not average in frequency (Healpix cubes)
        n_avg = 1  ;do not average in frequency (uvf cubes)
        kernel_window = "Blackman-Harris^2"
    end

    'rlb_process_LWA_freq_avg_Apr2026': begin
        recalculate_all = 0
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
        image_filter_fn = "filter_uv_natural"
        ps_nfreq_avg = 2
        n_avg = 2
    end

    'rlb_process_LWA_per_freq_beam_Apr2026': begin
        recalculate_all = 0
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/lustre/rbyrne/LWA_10to100_MROsoil_efields.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1  ;average beam
        image_filter_fn = "filter_uv_natural"
        ps_nfreq_avg = 1  ;do not average in frequency (Healpix cubes)
        n_avg = 1  ;do not average in frequency (uvf cubes)
    end

    'rlb_process_LWA_Jun2026': begin
        recalculate_all = 1
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/fast/rbyrne/OVRO_LWA_MROsoil_updatedheight.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
        image_filter_fn = "filter_uv_natural"
        ps_nfreq_avg = 1
        n_avg = 1
    end

    'rlb_process_LWA_modified_kernel_Jun2026': begin
        recalculate_all = 1
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/fast/rbyrne/OVRO_LWA_MROsoil_updatedheight.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
        image_filter_fn = "filter_uv_natural"
        ps_nfreq_avg = 1
        n_avg = 1
        kernel_window = "Blackman-Harris^2"
        snapshot_healpix_export = 1
    end

    'rlb_modified_kernel_freq_avg_Aug2026': begin
        recalculate_all = 1
        instrument = 'lwa'
        import_pyuvdata_beam_filepath = '/fast/rbyrne/OVRO_LWA_MROsoil_updatedheight.fits'
        restrict_hpx_inds = 0
        snapshot_healpix_export = 1
        calibrate_visibilities = 0
        return_cal_visibilities = 0
        model_visibilities = 0
        n_pol = 2
        save_uvf = 1
        beam_nfreq_avg = 1728  ;average beam
        image_filter_fn = "filter_uv_natural"
        ps_nfreq_avg = 2
        n_avg = 2
        kernel_window = "Blackman-Harris^2"
    end

  endcase

  undefine, uvfits_subversion, uvfits_version

  fhd_file_list=fhd_path_setup(vis_file_list,version=version,output_directory=output_directory)
  healpix_path=fhd_path_setup(output_dir=output_directory,subdir='Healpix',output_filename='Combined_obs',version=version)

  ; Set global defaults and bundle all the variables into a structure.
  ; Any keywords set on the command line or in the top-level wrapper will supercede these defaults
  eor_wrapper_defaults,extra
  fhd_depreciation_test, _Extra=extra

  print,""
  print,"Keywords set in wrapper:"
  print,structure_to_text(extra)
  print,""

  general_obs,_Extra=extra

end
