import os
import json
import csv
import sys
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent
REPO_DIR = MODEL_DIR.parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(MODEL_DIR))

from tqdm import tqdm
from env.JSSP_env import *
from params import *
from model import SchooLoom
from util.utils import *


DIAGNOSTIC_FIELDS = [
    'episode', 'critic1_mse', 'critic2_mse', 'critic_disagreement_mae',
    'grad_norm_pre_clip_mean', 'grad_norm_pre_clip_max',
    'approx_kl', 'clip_fraction', 'optimizer_steps', 'sample_visits',
]


def create_diagnostics_log(path):
    with open(path, 'x', newline='', encoding='utf-8') as handle:
        csv.DictWriter(handle, fieldnames=DIAGNOSTIC_FIELDS).writeheader()


def append_diagnostics(path, episode, diagnostics):
    with open(path, 'a', newline='', encoding='utf-8') as handle:
        csv.DictWriter(handle, fieldnames=DIAGNOSTIC_FIELDS).writerow(
            {'episode': episode, **diagnostics})


def get_data_folder(j, m):
    if m == 5:
        return str(j) + '05'
    else:
        return str(j) + str(m)


def test_hurink(model, deleted_op_features='zero'):
    valid_i_e = read_all_instances('', name='hurink_e')
    valid_i_r = read_all_instances('', name='hurink_r')
    valid_i_v = read_all_instances('', name='hurink_v')

    valid = [valid_i_e, valid_i_r, valid_i_v]
    name = ['hurink_e', 'hurink_r', 'hurink_v']

    for v_id in range(3):
        makespans = []
        for i in range(len(valid[v_id])):
            env = FJSPEnv(valid[v_id][i], deleted_op_features)
            obs = env.reset()
            for _ in range(env.op_num):
                action = model.predict(obs)
                obs, reward, done = env.step(action)
            makespans.extend(env.getMakeSpan().tolist())
        print(name[v_id], np.mean(makespans))


def test_brandimarte(model, deleted_op_features='zero'):
    instances = read_all_instances('', name='brandimarte')
    name2 = ['mk{:02d}'.format(i) for i in range(1, 16)]
    name = name2
    makespans = []
    for i in range(2):
        instance = read_instance(name[i])
        env = FJSPEnv([instance], deleted_op_features)
        obs = env.reset()
        for _ in range(env.op_num):
            action = model.predict(obs)
            obs, reward, done = env.step(action)
        makespans.extend(env.getMakeSpan().tolist())
    print('brandimare', makespans)
    print('brandimare_avg', np.mean(makespans))


def test_dataset_instances(model, name='SD1', folder='1005', deleted_op_features='zero'):
    valid_instances = read_all_instances(folder, name=name, classification=True)
    makespans = []

    for i in range(len(valid_instances)):
        env = FJSPEnv(valid_instances[i], deleted_op_features)
        obs = env.reset()
        for _ in range(env.op_num):
            action = model.predict(obs)
            obs, reward, done = env.step(action)
        makespans.extend(env.getMakeSpan().tolist())
    print("our model", np.mean(makespans))


def heuristic_select_action(env):
    batch_size = env.batch_size
    j_num = env.job_num
    m_num = env.machine_num

    j_remaining_time = env.job_remaining_time.clone()
    j_remaining_time[env.job_mask] = 0
    j_ids = torch.argmax(j_remaining_time, dim=1)

    batch_indices = torch.arange(batch_size, device=env.select_mask.device)
    invalid_machines = env.select_mask[batch_indices, j_ids]
    masked_m_time = env.m_available_time.clone()
    masked_m_time[invalid_machines] = float('inf')
    m_ids = torch.argmin(masked_m_time, dim=1)

    action = j_ids * m_num + m_ids
    return action


def get_heuristic_makespan(env):
    obs = env.reset()
    for _ in range(env.op_num):
        action = heuristic_select_action(env)
        _, _, done = env.step(action)
    env.heuristic_makespan = env.makeSpan

if __name__ == '__main__':
    os.chdir(MODEL_DIR)
    torch.set_default_dtype(torch.float32)
    model_file_path = ''

    cfg = get_args()
    set_seed(cfg.seed)
    model_tags = {
        ('enhanced', 'attention'): 'full',
        ('raw', 'attention'): 'no-ee_om-da',
        ('enhanced', 'concat'): 'ee_no-om-da',
        ('raw', 'concat'): 'no-ee_no-om-da',
    }
    cfg.model_name = cfg.model_name + '-' + model_tags[(cfg.edge_mode, cfg.om_mode)]
    if cfg.critic_mode == 'dual':
        cfg.model_name = cfg.model_name + '-dual-critic'
    if cfg.value_loss_coef != 0.5:
        value_coef_tag = f'{cfg.value_loss_coef:g}'.replace('.', 'p')
        cfg.model_name = cfg.model_name + f'-value-coef-{value_coef_tag}'
    if cfg.deleted_op_features == 'keep':
        cfg.model_name = cfg.model_name + '-keep-deleted'
    if cfg.lr_schedule == 'cosine':
        cfg.model_name = cfg.model_name + '-cosine-lr'
    if cfg.ent_schedule == 'linear':
        cfg.model_name = cfg.model_name + '-linear-entropy'
    if cfg.max_grad_norm > 0:
        grad_clip_tag = f'{cfg.max_grad_norm:g}'.replace('.', 'p')
        cfg.model_name = cfg.model_name + f'-grad-clip-{grad_clip_tag}'
    if cfg.instance_refresh_interval != 20:
        cfg.model_name = cfg.model_name + f'-refresh-{cfg.instance_refresh_interval}'
    cfg.model_name = cfg.model_name + f'-seed-{cfg.seed}'
    if cfg._data_path_is_default:
        output_base = os.path.dirname(os.path.dirname(cfg.data_path))
        cfg.data_path = os.path.join(output_base, cfg.model_name, 'training_data')
    if cfg._result_path_is_default:
        output_base = os.path.dirname(os.path.dirname(cfg.result_path))
        cfg.result_path = os.path.join(output_base, cfg.model_name, 'results')
    cfg.device = 'cuda'
    if cfg.device == 'cuda':
        torch.set_default_device('cuda')

    os.makedirs(cfg.data_path, exist_ok=True)
    diagnostics_path = os.path.join(cfg.data_path, 'training_diagnostics.csv')
    if cfg.log_diagnostics:
        create_diagnostics_log(diagnostics_path)
    with open(os.path.join(cfg.data_path, 'run_config.json'), 'w', encoding='utf-8') as config_file:
        json.dump(vars(cfg), config_file, indent=2)

    model = SchooLoom(cfg)

    valid_dataset = 'dev_SD1'
    same_flag = False
    j_num = cfg.job_num
    m_num = cfg.machine_num
    folder_name = get_data_folder(j_num, m_num)

    makespans = []
    rewards = []
    total_reward = 0
    min_makespan = 100000
    makespan = 0
    ep_makespan_mean = 0
    lr_history = []
    ent_coef_history = []

    train_instances = make_fixed_size_instances(j_num, m_num, cfg.n_instance, same_flag)
    valid_instances = read_all_instances(folder_name, valid_dataset, classification=True)
    train_env = FJSPEnv(train_instances, cfg.deleted_op_features)
    valid_envs = [FJSPEnv(instances, cfg.deleted_op_features) for instances in valid_instances]
    with tqdm(total=cfg.n_episodes, desc="Training Progress", unit="ep", ncols=120, position=0) as progress_bar:
        for ep in range(cfg.n_episodes):
            episode_lr = model.ppo.get_learning_rate()
            episode_ent_coef = model.ppo.get_entropy_coefficient()
            reward, loss = model.train(train_env)
            if cfg.log_diagnostics:
                append_diagnostics(diagnostics_path, ep + 1, model.ppo.last_update_diagnostics)
            lr_history.append(episode_lr)
            ent_coef_history.append(episode_ent_coef)

            if (ep + 1) % cfg.validation_interval == 0:
                model.ppo.policy.eval()
                valid_makespan = []
                with torch.inference_mode():
                    for valid_env in valid_envs:
                        obs = valid_env.reset()
                        for _ in range(valid_env.op_num):
                            action = model.predict(obs)
                            obs, _, _ = valid_env.step(action)
                        valid_makespan.extend(valid_env.getMakeSpan().detach().cpu().tolist())
                makespan = np.mean(valid_makespan)
                makespans.append(makespan)

                if ep > 5:
                    ep_makespan_mean = sum(makespans[-5:]) / 5

                if makespan < min_makespan:
                    model_file_path = os.path.join(cfg.model_path, cfg.model_name + '_' + str(j_num) + '_' + str(m_num))
                    model.save(model_file_path)
                min_makespan = min(min_makespan, makespan)

            if (ep + 1) % cfg.instance_refresh_interval == 0:
                train_instances = make_fixed_size_instances(j_num, m_num, cfg.n_instance, same_flag)
                train_env = FJSPEnv(train_instances, cfg.deleted_op_features)

            progress_bar.update(1)
            progress_bar.set_postfix({
                'Makespan': makespan,
                'Avg Makespan': f"{ep_makespan_mean:.1f}",
                'Best': f"{min_makespan:.1f}",
                'LR': f"{episode_lr:.2e}",
                'Ent': f"{episode_ent_coef:.3e}",
            }, refresh=False)

    make_dir(cfg.result_path, cfg.model_path, cfg.data_path)
    pd.DataFrame({
        'episode': np.arange(1, len(lr_history) + 1),
        'learning_rate': lr_history,
    }).to_csv(os.path.join(cfg.data_path, 'learning_rate.csv'), index=False)
    pd.DataFrame({
        'episode': np.arange(1, len(ent_coef_history) + 1),
        'entropy_coefficient': ent_coef_history,
    }).to_csv(os.path.join(cfg.data_path, 'entropy_coefficient.csv'), index=False)
    plot_makespans(makespans, cfg, tag='train', instance='train_instance')

    model.load(model_file_path)
    test_dataset_instances(model, 'SD1', folder_name, cfg.deleted_op_features)
