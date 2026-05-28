class Config(object):
    def __init__(self):
        # datasets
        self.dataset = 'IOpsCompetition'
        # model configs
        self.input_c = 1
        self.output_c = 1
        self.dim_model = 128
        self.dim_hidden_fc = 256
        self.head_num = 4
        self.encode_layer_num = 1
        self.dropout = 0.1

        
        self.window_size = 64
        self.time_step = 16

        # training configs
        self.num_epoch = 30
        self.alpha = 1
        self.tre_lambda = 1.5
        self.sea_lambda = 10.0
        self.shap_lambda = 1.0
        self.seed = 6

        # test configs
        self.ignore_dims = 0
        self.select_pos = 'tail'

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.lr = 1e-3
        self.weight = 0

        # data parameters
        self.drop_last = True
        self.batch_size = 64

        # Anomaly quantile of fixed threshold
        self.detect_nu = 0.0015
        # Methods for determining thresholds ("direct","fix","floating","one-anomaly")
        self.threshold_determine = 'floating'


