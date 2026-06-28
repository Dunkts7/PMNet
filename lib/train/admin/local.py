class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = '/data/guoyuanzhi/ODTrack-main'    # Base directory for saving network checkpoints.
        self.tensorboard_dir = '/data/guoyuanzhi/ODTrack-main/tensorboard'    # Directory for tensorboard files.
        self.pretrained_networks = '/home/luandong/guoyuanzhi/pretrained_networks'
        self.got10k_val_dir = '/data/guoyuanzhi/ODTrack-main/data/got10k/val'
        self.lasot_lmdb_dir = '/data/guoyuanzhi/ODTrack-main/data/lasot_lmdb'
        self.got10k_lmdb_dir = '/data/guoyuanzhi/ODTrack-main/data/got10k_lmdb'
        self.trackingnet_lmdb_dir = '/data/guoyuanzhi/ODTrack-main/data/trackingnet_lmdb'
        self.coco_lmdb_dir = '/data/guoyuanzhi/ODTrack-main/data/coco_lmdb'
        self.coco_dir = '/data/guoyuanzhi/ODTrack-main/data/coco'
        self.lasot_dir = '/data/guoyuanzhi/ODTrack-main/data/lasot'
        self.got10k_dir = '/data/guoyuanzhi/ODTrack-main/data/got10k/train'
        self.trackingnet_dir = '/data/guoyuanzhi/ODTrack-main/data/trackingnet'
        self.depthtrack_dir = '/data/guoyuanzhi/ODTrack-main/data/depthtrack/train'
        self.lasher_dir = '/data/LasHeR/'
        self.lasher_trainingset_dir = '/data/LasHeR/'
        self.lasher_testingset_dir = '/data/LasHeR/'
        self.visevent_dir = '/data/guoyuanzhi/ODTrack-main/data/visevent/train'
        self.rgbtel_dir='/data1/Code/wenmai/data/rgbtel'
