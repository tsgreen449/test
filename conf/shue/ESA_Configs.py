class Config(object):
    def __init__(self):
        # datasets
        self.dataset = 'ESA'
        # model configs
        self.input_c = 6
        self.output_c = 6
        self.dim_model = 256
        self.dim_hidden_fc = 512
        self.head_num = 4
        self.encode_layer_num = 2
        self.dropout = 0.1

        
        self.window_size = 256
        self.time_step = 256

        # training configs
        self.num_epoch = 30
        self.alpha = 0.75
        self.tre_lambda = 35.0
        self.sea_lambda = 5.0
        self.shap_lambda = 1.0
        self.seed = 6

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



