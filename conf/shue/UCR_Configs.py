class Config(object):
    def __init__(self):
        # datasets
        self.dataset = 'UCR'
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
        self.tre_lambda = 0.1
        self.sea_lambda = 0.85
        self.shap_lambda = 0.1
        self.seed = 4

        # test configs
        self.ignore_dims = 0
        self.select_pos = 'tail'

        # optimizer parameters
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.lr = 1e-4
        self.weight = 0

        # data parameters
        # Keep the last incomplete batch: a few UCR sub-tasks have too
        # few windows to form a full batch, and upstream divides by
        # len(data_loader).
        self.drop_last = False
        self.batch_size = 64

        # Anomaly quantile of fixed threshold
        self.detect_nu = 0.001
        # Methods for determining thresholds ("direct","fix","floating","one-anomaly")
        self.threshold_determine = 'one-anomaly'



