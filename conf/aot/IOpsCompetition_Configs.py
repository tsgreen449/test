class Config(object):
    def __init__(self):
        # datasets
        self.dataset = 'IOpsCompetition'
        # model configs
        self.input_c = 1
        self.output_c = 1
        self.train_anormly_ratio = 0.5
        self.test_anormly_ratio = 0.1
        self.k = 3

        self.window_size = 100
        self.time_step = 100

        # training configs
        self.num_epoch = 3
        self.tre_lambda = 1
        self.sea_lambda = 1
        self.shap_lambda = 1

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.lr = 1e-4
        self.weight = 0

        # data parameters
        self.drop_last = True
        self.batch_size = 32

        # Anomaly quantile of fixed threshold
        self.detect_nu = 0.0015
        # Methods for determining thresholds ("direct","fix","floating","one-anomaly")
        self.threshold_determine = 'floating'


