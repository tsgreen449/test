class Config(object):
    def __init__(self):
        self.dataset = 'SMD'
        # Model configs
        # SMD has 38 channels per machine (the upstream ts_datasets docstring
        # saying "33" is a known OmniAnomaly documentation mistake).
        self.input_c = 38
        self.bottleneck_ratio = 0.1
        self.bottleneck_k_min = 8

        self.window_size = 128
        self.time_step = 32

        # training configs
        self.num_epoch = 30
        self.tre_lambda = 1.0
        self.sea_lambda = 1.0
        self.shap_lambda = 1.0

        # test configs
        self.ignore_dims = 0
        self.select_pos = 'mid'

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.lr = 1e-3
        self.weight = 0

        # data parameters
        self.drop_last = True
        self.batch_size = 256

        # Anomaly quantile of fixed threshold
        self.detect_nu = 0.001
        # Methods for determining thresholds ("direct","fix","floating","one-anomaly")
        self.threshold_determine = 'floating'
