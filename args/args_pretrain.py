"""

JoinABLe masked self-supervised pretraining args

"""

from args import args_common, args_train


def get_parser():
    """Return the pretraining args parser."""
    parser = args_train.get_parser()
    parser.set_defaults(
        exp_dir="results_pretrain",
        exp_name="masked_pretrain",
        input_features="points,normals,tangents,trimming_mask,entity_types,area,length,face_reversed,edge_reversed,convexity,dihedral_angle,radius",
        train_label_scheme="Joint",
        test_label_scheme="Joint,JointEquivalent",
        max_node_count=0,
    )
    parser.add_argument(
        "--mask_ratio",
        type=float,
        default=0.35,
        help="Ratio of face/edge nodes to mask independently in each body graph."
    )
    parser.add_argument(
        "--decoder_hidden",
        type=int,
        default=0,
        help="Hidden size of the reconstruction decoder. Set to 0 to reuse the encoder hidden size."
    )
    return parser


def get_args():
    """Return the pretraining args."""
    parser = get_parser()
    return args_common.get_args(parser)
