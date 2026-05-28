class Config(object):
    def __init__(self):
        # datasets
        self.dataset = 'SMD'
        # model configs
        # SMD has 38 channels per machine (the upstream ts_datasets docstring
        # saying "33" is a known OmniAnomaly documentation mistake).
        self.input_channels = 38
        self.hidden_size = 128
        self.num_layers = 3
        self.project_channels = 128
        self.tre_lambda = 1
        self.sea_lambda = 1
        self.shap_lambda = 1

        self.dropout = 0.45
        self.window_size = 128
        self.time_step = 32

        # training configs
        self.num_epoch = 50
        self.freeze_length_epoch = 10
        self.change_center_epoch = 10
        self.center_eps = 1
        self.omega1 = 1
        self.omega2 = 0.4

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.lr = 1e-4
        self.weight = 5e-3

        # data parameters
        self.drop_last = False
        self.batch_size = 512

        # Anomaly Detection parameters
        self.nu = 0.01
        # Anomaly quantile of fixed threshold
        self.detect_nu = 0.0005
        # Methods for determining thresholds ("fix","floating","one-anomaly")
        self.threshold_determine = 'floating'
        # Specify model objective ("one-class" or "soft-boundary")
        self.objective = 'one-class'

        self.augmentation = augmentations()


class augmentations(object):
    def __init__(self):
        self.scale_ratio = 0.8
        self.jitter_ratio = 0.2
