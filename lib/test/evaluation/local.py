from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.
    settings.prj_dir = '/data/guoyuanzhi/ODTrack-main'
    settings.save_dir = '/data/guoyuanzhi/ODTrack-main'
    settings.davis_dir = ''
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.lasher_path = '/data/LasHeR/'
    settings.lashertestingSet_path ='/data/LasHeR/'
    settings.rgbt210_path = '/data1/Datasets/Tracking/RGBT210'
    settings.rgbt234_path = '/data1/Datasets/Tracking/RGBT234'
    settings.tn_packed_results_path = ''
    settings.tpl_path = ''
    settings.youtubevos_dir = ''




    return settings

