class Config(object):
    def __init__(self):
        self.dataset = 'SWaT'
        # Model configs
        self.input_c = 51
        # LinearAE bottleneck: k = max(k_min, round(ratio * S * F)),
        # clamped to k <= S * F - 1.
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
        # A few SWaT channels are constant on the training set, so their
        # per-feature IQR normalisation is degenerate; zero them out at
        # score time (matches the SHUE config).
        self.ignore_dims = [10, 28]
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
