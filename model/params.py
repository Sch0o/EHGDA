import argparse
import math
import os
from datetime import datetime

curr_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.dirname(curr_path)


def get_args():
    curr_time = datetime.now().strftime("%Y%m%d-%H%M")
    parser = argparse.ArgumentParser(description="hyperparameters")
    parser.add_argument('--seed', default=42, type=int, help="random seed for training")
    parser.add_argument('--algo_name', default='PPO', type=str, help="name of algorithm")
    parser.add_argument('--critic_mode', default='single', choices=['single', 'dual'],
                        help="single: original PPO; dual: minimum-value GAE and two critic losses")
    parser.add_argument('--log_diagnostics', action='store_true',
                        help="save per-episode critic and PPO diagnostics without changing updates")
    parser.add_argument('--env_name', default='JSP-static', type=str, help="name of environment")
    parser.add_argument('--edge_mode', default='enhanced', choices=['enhanced', 'raw'],
                        help="enhanced: use EE-HGNN; raw: keep the original edge features")
    parser.add_argument('--om_mode', default='attention', choices=['attention', 'concat'],
                        help="attention: use OM-DA; concat: send concatenated features directly to the actor")
    parser.add_argument('--deleted_op_features', default='zero', choices=['zero', 'keep'],
                        help="zero: mask deleted operation features before HGNN; keep: retain them")
    parser.add_argument('--n_envs', default=1, type=int, help="numbers of environments")
    parser.add_argument('--n_sample', default=300, type=int, help="num of sample points")
    parser.add_argument('--n_episodes', default=1000, type=int, help="max episodes of training")
    parser.add_argument('--n_epoches', default=4, type=int, help="PPO update epochs")
    parser.add_argument('--n_instance', default=20, type=int, help="training instances per environment batch")
    parser.add_argument('--n_test_instance', default=100, type=int, help="number of test instances")
    parser.add_argument('--job_num', default=10, type=int,
                        help="number of jobs in generated training instances")
    parser.add_argument('--machine_num', default=5, type=int,
                        help="number of machines in generated training instances")
    parser.add_argument('--validation_interval', default=20, type=int,
                        help="validate and consider saving a checkpoint every N episodes")
    parser.add_argument('--instance_refresh_interval', default=20, type=int,
                        help="regenerate the training instance batch every N episodes")

    parser.add_argument('--model_name', default=None)
    parser.add_argument('--data_path', default=None)
    parser.add_argument('--result_path', default=None)


    parser.add_argument('--model_path', default=None, type=str)

    parser.add_argument('--device', default='cuda', type=str, help="cpu")
    parser.add_argument('--batch_size', default=1000, type=int, help="batch size")

    parser.add_argument('--gamma', default=1, type=float, help="discounted factor")
    parser.add_argument('--lmbda', default=0.98, type=float, help="GAE lambda")
    parser.add_argument('--lr', default=3e-4, type=float, help="learning rate")
    parser.add_argument('--lr_schedule', default='constant', choices=['constant', 'cosine'],
                        help="learning-rate schedule applied once per training episode")
    parser.add_argument('--min_lr', default=3e-5, type=float,
                        help="minimum learning rate used by the cosine schedule")

    parser.add_argument('--op_features_dim', default=9, type=int, help="op feature dim")
    parser.add_argument('--machine_features_dim', default=6, type=int, help="machines feature dim")
    parser.add_argument('--job_features_dim', default=5, type=int, help="jobs feature dim")
    parser.add_argument('--edge_features_dim', default=4, type=int, help="edge feature dim")
    parser.add_argument('--gnn_hidden_dim', default=16, type=int, help="number of machines")
    parser.add_argument('--gnn_output_dim', default=16, type=int, help="number of machines")

    parser.add_argument('--gnn_layer_num', default=2, type=int, help="gnn_layer_num")
    parser.add_argument('--clip_epsilon', default=0.2, type=float, help="clip epsilon")
    parser.add_argument('--ent_coef', default=0.01, type=float, help="ent coefficient")
    parser.add_argument('--value_loss_coef', default=0.5, type=float,
                        help="coefficient on the summed critic MSE losses (single: one head, dual: two heads)")
    parser.add_argument('--ent_schedule', default='constant', choices=['constant', 'linear'],
                        help="entropy-coefficient schedule applied across training episodes")
    parser.add_argument('--min_ent_coef', default=0.001, type=float,
                        help="final entropy coefficient used by the linear schedule")
    parser.add_argument('--max_grad_norm', default=0.0, type=float,
                        help="maximum gradient norm; values <= 0 disable gradient clipping")
    parser.add_argument('--ac_hidden_dim', default=64, type=int, help="actor_hidden_num")
    parser.add_argument('--mlp_hidden_dim', default=128, type=int, help="actor_hidden_num")


    args = parser.parse_args()
    if not math.isfinite(args.value_loss_coef) or args.value_loss_coef < 0:
        parser.error('--value_loss_coef must be finite and non-negative')
    args._data_path_is_default = args.data_path is None
    args._result_path_is_default = args.result_path is None
    if args.model_name is None:
        args.model_name = f'{args.algo_name}-{args.env_name}-{curr_time}'
    if args.data_path is None:
        args.data_path = os.path.join(
            curr_path, 'outputs', args.env_name, args.algo_name, curr_time, 'training_data'
        )
    if args.result_path is None:
        args.result_path = os.path.join(
            curr_path, 'outputs', args.env_name, args.algo_name, curr_time, 'results'
        )
    if args.model_path is None:
        args.model_path = os.path.join(
            parent_path, 'model', 'params', f'{args.algo_name}-{args.env_name}'
        )
    return args
