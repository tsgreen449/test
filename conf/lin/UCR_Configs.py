class Config(object):
    def __init__(self):
        self.dataset = 'UCR'
        # Model configs
        self.input_c = 1
        self.bottleneck_ratio = 0.1
        self.bottleneck_k_min = 8

        self.window_size = 64
        self.time_step = 16

        # training configs
        self.num_epoch = 30
        self.tre_lambda = 1.0
        self.sea_lambda = 1.0
        self.shap_lambda = 1.0

        # test configs
        self.ignore_dims = 0
        self.select_pos = 'tail'

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.lr = 1e-3
        self.weight = 0

        # data parameters
        # Keep the last incomplete batch: a few UCR sub-tasks have too
        # few windows to form a full batch.
        self.drop_last = False
        self.batch_size = 64

        # Anomaly quantile of fixed threshold
        self.detect_nu = 0.001
        # Methods for determining thresholds ("direct","fix","floating","one-anomaly")
        self.threshold_determine = 'one-anomaly'
