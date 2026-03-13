"""

Few-shot prototype training args for JoinABLe.

"""

from args import args_common


def get_parser():
    parser = args_common.get_parser()
    parser.set_defaults(batch_size=1, exp_dir="results_fewshot")
    parser.add_argument(
        "--pre_net",
        type=str,
        default="mlp",
        choices=("mlp", "cnn"),
        help="Type of network to use in the pre-net.",
    )
    parser.add_argument(
        "--hidden",
        type=int,
        default=384,
        help="Number of hidden units.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.0001,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Dropout rate.",
    )
    parser.add_argument(
        "--mpn",
        type=str,
        choices=("gat", "gatv2"),
        default="gatv2",
        help="Message passing network to use.",
    )
    parser.add_argument(
        "--post_net",
        type=str,
        choices=("mm", "mlp"),
        default="mlp",
        help="Post network method.",
    )
    parser.add_argument(
        "--max_node_count",
        type=int,
        default=950,
        help="Restrict data to graph pairs with under this number of nodes. Set to 0 to disable.",
    )
    parser.add_argument(
        "--train_label_scheme",
        type=str,
        default="Joint",
        help="Labels to use for training as a string separated by commas.",
    )
    parser.add_argument(
        "--test_label_scheme",
        type=str,
        default="Joint,JointEquivalent",
        help="Labels to use for evaluation as a string separated by commas.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=2.6E-06,
        help="Threshold to use for accuracy and IoU calculation.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        choices=("bce", "mle", "focal"),
        default="mle",
        help="Loss to use.",
    )
    parser.add_argument(
        "--reduction",
        type=str,
        choices=("sum", "mean"),
        default="mean",
        help="Loss reduction to use.",
    )
    parser.add_argument(
        "--pos_weight",
        type=float,
        default=200.0,
        help="Positive class weight for BCE loss.",
    )
    parser.add_argument(
        "--input_features",
        type=str,
        default="entity_types,length,face_reversed,edge_reversed",
        help="Input features to use as a string separated by commas.",
    )
    parser.add_argument(
        "--joinable_checkpoint",
        type=str,
        default=None,
        help="Optional Stage 1 JoinABLe checkpoint used to initialize the full backbone.",
    )
    parser.add_argument(
        "--pretrained_encoder_checkpoint",
        type=str,
        default=None,
        help="Optional encoder checkpoint used when a full JoinABLe checkpoint is not provided.",
    )
    parser.add_argument(
        "--support_shot",
        type=int,
        default=1,
        help="Number of support examples to keep after query-aware retrieval.",
    )
    parser.add_argument(
        "--support_retrieval_mode",
        type=str,
        default="global_topk",
        choices=("local_pool", "global_topk"),
        help="How to retrieve supports: from a sampled local pool or globally from all same-type supports.",
    )
    parser.add_argument(
        "--support_candidate_pool_size",
        type=int,
        default=8,
        help="Number of same-type support candidates to sample before query-aware top-k selection in local-pool mode.",
    )
    parser.add_argument(
        "--support_weight_temperature",
        type=float,
        default=0.25,
        help="Softmax temperature used to weight retrieved support prototypes by query similarity.",
    )
    parser.add_argument(
        "--query_interface_topk",
        type=int,
        default=8,
        help="How many top query candidate pairs to pool into the local interface summary for support retrieval.",
    )
    parser.add_argument(
        "--support_limit",
        type=int,
        default=0,
        help="Optional limit for the support dataset.",
    )
    parser.add_argument(
        "--support_split_train",
        type=str,
        default="same",
        choices=("same", "train", "val", "test", "mix_test"),
        help="Support split to use while training.",
    )
    parser.add_argument(
        "--support_split_eval",
        type=str,
        default="train",
        choices=("same", "train", "val", "test", "mix_test"),
        help="Support split to use during validation/test.",
    )
    parser.add_argument(
        "--prototype_scale",
        type=float,
        default=1.0,
        help="Initial weight applied to the prototype similarity logit.",
    )
    parser.add_argument(
        "--aux_loss_weight",
        type=float,
        default=0.5,
        help="Weight for auxiliary base-model losses on query/support samples.",
    )
    parser.add_argument(
        "--metric_loss_weight",
        type=float,
        default=0.1,
        help="Weight for prototype metric regularization.",
    )
    parser.add_argument(
        "--prototype_margin",
        type=float,
        default=0.2,
        help="Margin used in the prototype metric loss.",
    )
    parser.add_argument(
        "--hard_negative_count",
        type=int,
        default=64,
        help="How many hard negatives to use in the prototype metric loss.",
    )
    parser.add_argument(
        "--joint_types",
        type=str,
        default=None,
        help="Optional comma separated list of joint types to keep, e.g. RigidJointType,RevoluteJointType.",
    )
    parser.add_argument(
        "--freeze_joinable_backbone",
        action="store_true",
        default=False,
        help="Freeze the pretrained JoinABLe backbone and train only the prototype head.",
    )
    parser.add_argument(
        "--eval_edge_chunk_size",
        type=int,
        default=32768,
        help="Chunk size for edge-wise scoring during validation and test. Set to 0 to disable chunking.",
    )
    parser.add_argument(
        "--save_every_epoch",
        action="store_true",
        default=False,
        help="Save an epoch checkpoint every epoch in addition to best/last.",
    )
    return parser


def get_args():
    parser = get_parser()
    return args_common.get_args(parser)
