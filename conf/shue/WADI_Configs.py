class Config(object):
    def __init__(self):
        # datasets
        self.dataset = 'WADI'
        # model configs
        self.input_c = 127
        self.output_c = 127
        self.dim_model = 256
        self.dim_hidden_fc = 512
        self.head_num = 4
        self.encode_layer_num = 2
        self.dropout = 0.1

        
        self.window_size = 128
        self.time_step = 32

        # training configs
        self.num_epoch = 30
        self.alpha = 0.75
        self.tre_lambda = 3.0
        self.sea_lambda = 1.0
        self.shap_lambda = 45.0
        self.seed = 10

        # test configs
        self.ignore_dims = 0
        self.select_pos = 'tail'

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.lr = 1e-4
        self.weight = 0

        # data parameters
        self.drop_last = True
        self.batch_size = 64

        # Anomaly quantile of fixed threshold
        self.detect_nu = 0.001
        # Methods for determining thresholds ("direct","fix","floating","one-anomaly")
        self.threshold_determine = 'floating'



