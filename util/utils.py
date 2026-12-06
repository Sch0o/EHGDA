import os
from random import random
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
from util.machine import Job, Machine
import random
import seaborn as sns
from pathlib import Path
import torch


def read_all_instances(folder_path, name='SD1', num=1000, classification=True):
    if name == 'SD1':
        folder_path = os.path.join('..', 'data', 'SD1', folder_path)
    elif name == 'dev_SD1':
        folder_path = os.path.join('..', 'data', 'data_dev', 'SD1', folder_path)
    elif name == 'dev_SD2':
        folder_path = os.path.join('..', 'data', 'data_dev', 'SD2', folder_path)
    elif name == 'brandimarte':
        folder_path = os.path.join('..', 'data', 'brandimarte')
    elif name == 'hurink_e':
        folder_path = os.path.join('..', 'data', 'hurink', 'edata')
    elif name == 'hurink_r':
        folder_path = os.path.join('..', 'data', 'hurink', 'rdata')
    elif name == 'hurink_v':
        folder_path = os.path.join('..', 'data', 'hurink', 'vdata')
    elif name == 'SD2':
        folder_path = os.path.join('..', 'data', 'SD2', folder_path)

    special_folder = ['SD1', 'SD2', 'dev_SD1', 'dev_SD2']

    instance_list = []

    if not os.path.exists(folder_path):
        print(f"错误：文件夹 {folder_path} 不存在")
        return instance_list

    file_list = sorted(os.listdir(folder_path))

    count = 0
    op_nums = []
    for file_name in file_list:
        if file_name.endswith('.fjs') or file_name.endswith('.txt'):
            file_path = os.path.join(folder_path, file_name)
            try:
                with open(file_path, 'r') as f:
                    lines = f.readlines()
                    header = lines[0].strip().split()
                    job_num = int(header[0])
                    machine_num = int(header[1])

                    jobs = []
                    machines = []

                    op_num = 0
                    for job_id, line in enumerate(lines[1:job_num + 1]):
                        tokens = list(map(int, line.strip().split()))
                        op_count = tokens[0]
                        ptr = 1
                        process_times = []
                        arranges = []
                        for _ in range(op_count):
                            machine_count = tokens[ptr]
                            ptr += 1
                            process_time = []
                            arrange = []
                            for _ in range(machine_count):
                                if name in special_folder:
                                    machine = tokens[ptr] - 1
                                else:
                                    machine = tokens[ptr]
                                time = tokens[ptr + 1]
                                process_time.append(time)
                                arrange.append(machine)
                                ptr += 2
                            process_times.append(process_time)
                            arranges.append(arrange)
                        jobs.append(Job(job_id, process_times, arranges, op_num))
                        op_num += op_count

                    for m in range(machine_num):
                        machines.append(Machine(m))

                    instance = {
                        'job_num': job_num,
                        'machine_num': machine_num,
                        'jobs': jobs,
                        'machines': machines,
                        'op_num': op_num
                    }
                    op_nums.append(op_num)
                    instance_list.append(instance)
            except Exception as e:
                print(f"读取文件 {file_name} 时出错：{str(e)}")

        count = count + 1
        if count == num:
            break
    if classification:
        instance_list = group_instances_by_op_num(instance_list)
    return instance_list


def group_instances_by_op_num(instances):
    groups = {}
    for instance in instances:
        key = (instance['op_num'], instance['job_num'], instance['machine_num'])

        if key not in groups:
            groups[key] = []

        groups[key].append(instance)

    return list(groups.values())


def show_gantt(start_time, process_time, machine_arrange, op_appertain):
    unique_machines = sorted(set(machine_arrange))
    machine_to_idx = {m: i for i, m in enumerate(unique_machines)}

    unique_jobs = sorted(set(op_appertain))
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple',
              'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan']
    job_to_color = {job: colors[i % len(colors)] for i, job in enumerate(unique_jobs)}

    plt.figure(figsize=(12, 8))

    for i in range(len(start_time)):
        s = start_time[i]
        p = process_time[i]
        m = machine_arrange[i]
        job_idx = op_appertain[i]

        y_pos = machine_to_idx[m]
        color = job_to_color[job_idx]

        plt.barh(y=y_pos, width=p, left=s, height=0.8, color=color, edgecolor='black')

        label = f'J{job_idx + 1}'
        plt.text(
            x=s + p / 2,
            y=y_pos,
            s=label,
            ha='center',
            va='center',
            color='white',
            fontsize=8,
            fontweight='bold'
        )

    plt.yticks(
        ticks=range(len(unique_machines)),
        labels=[f'M{m}' for m in unique_machines]
    )

    plt.xlabel('Time')
    plt.ylabel('Machine')
    plt.title('Production Gantt Chart')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def plot_rewards(rewards, plot_cfg, tag='train', instance=''):
    sns.set()
    plt.figure()

    df = pd.DataFrame({
        'step': np.arange(1, len(rewards) + 1),
        'reward': np.array(rewards)
    })

    plt.title("reward curve on {} of {} for {}".format(
        plot_cfg.device, plot_cfg.algo_name, instance))
    plt.xlabel('epsiodes')
    plt.ylabel('Reward')
    sns.lineplot(data=df, x='step', y='reward')

    df.to_csv(os.path.join(plot_cfg.data_path, 'reward_df.csv'))
    sns.lineplot(data=df, x='step', y='reward')
    result_path = os.path.join(plot_cfg.result_path, "{}_reward_curve".format(tag))
    plt.savefig(result_path)
    plt.show()


def plot_makespans(makespans, plot_cfg, tag='train', instance='', ma_window=10):
    sns.set()
    plt.figure()

    df = pd.DataFrame({
        'step': np.arange(1, len(makespans) + 1),
        'makespan': np.array(makespans)
    })

    df['moving_average'] = df['makespan'].rolling(window=ma_window, min_periods=1).mean()

    plt.title("makespan curve on {} of {} for {}".format(
        plot_cfg.device, plot_cfg.algo_name, instance))
    plt.xlabel('episodes')
    plt.ylabel('Makespan')

    sns.lineplot(data=df, x='step', y='makespan', alpha=0.3, label='Original')
    sns.lineplot(data=df, x='step', y='moving_average', label=f'Moving Average (window={ma_window})')

    df.to_csv(os.path.join(plot_cfg.data_path, 'makespan_df.csv'))

    result_path = os.path.join(plot_cfg.result_path, "{}_makespans_curve".format(tag))
    plt.savefig(result_path)


def make_dir(*paths):
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def make_fixed_size_instance(job_num, machine_num):
    if machine_num == 5:
        op_nums = [random.randint(4, 6) for _ in range(job_num)]
    elif machine_num == 6:
        op_nums = [random.randint(5, 7) for _ in range(job_num)]
    elif machine_num == 10:
        op_nums = [random.randint(8, 12) for _ in range(job_num)]

    jobs = []
    machines = []
    all_op_nums = 0
    for j_id in range(job_num):
        all_op_arrange = []
        all_op_pt = []
        for op_id in range(op_nums[j_id]):
            M_ij = np.random.randint(1, machine_num)

            arranges = np.random.choice(machine_num, M_ij, replace=False).tolist()

            base_time = np.random.randint(1, 21)

            process_times = [base_time]
            for _ in range(1, M_ij):
                bias = 4
                min_time = max(1, base_time - bias)
                max_time = min(20, base_time + bias)
                if min_time > max_time:
                    time = base_time
                else:
                    time = np.random.randint(min_time, max_time + 1)
                process_times.append(time)

            all_op_arrange.append(arranges)
            all_op_pt.append(process_times)
        jobs.append(Job(j_id, all_op_pt, all_op_arrange, all_op_nums))
        all_op_nums += op_nums[j_id]

    for m in range(machine_num):
        machines.append(Machine(m))
    instance = {'job_num': job_num, 'machine_num': machine_num, 'jobs': jobs, 'machines': machines,
                'op_num': np.sum(op_nums)}
    return instance


def make_fixed_size_instances(job_num, machine_num, instance_num, same=False):
    min_op = 0
    max_op = 0
    if machine_num == 5:
        min_op, max_op = 4, 6
    elif machine_num == 6:
        min_op, max_op = 5, 7
    elif machine_num == 10:
        min_op, max_op = 8, 12

    if same:
        op_nums = [machine_num for _ in range(job_num)]
        time_ub = 99
    else:
        op_nums = [random.randint(min_op, max_op) for _ in range(job_num)]
        time_ub = 20

    all_op_num = sum(op_nums)
    instances = []

    for inst_idx in range(instance_num):
        jobs = []
        machines = []
        total_ops_counted = 0

        for j_id in range(job_num):
            all_op_arrange = []
            all_op_pt = []
            for op_id in range(op_nums[j_id]):
                M_ij = random.randint(1, machine_num)
                arranges = np.random.choice(machine_num, M_ij, replace=False).tolist()

                base_time = random.randint(1, time_ub)
                process_times = []

                for _ in range(0, M_ij):
                    min_time = max(1, round(base_time * 0.8))
                    max_time = min(time_ub, round(base_time * 1.2))
                    time = np.random.randint(min_time, max_time + 1)
                    process_times.append(time)

                all_op_arrange.append(arranges)
                all_op_pt.append(process_times)

            jobs.append(Job(j_id, all_op_pt, all_op_arrange, total_ops_counted))
            total_ops_counted += op_nums[j_id]

        for m in range(machine_num):
            machines.append(Machine(m))

        instance = {
            'job_num': job_num,
            'machine_num': machine_num,
            'jobs': jobs,
            'machines': machines,
            'op_num': all_op_num,
            'op_nums': op_nums
        }
        instances.append(instance)

    return instances


def load_instance_data(instance, op_num):
    job_num = instance['job_num']
    m_num = instance['machine_num']
    jobs = instance['jobs']

    op_proc_time = torch.zeros((op_num, m_num))
    op_m_adj = torch.zeros((op_num, m_num))
    j_first_op = torch.zeros(job_num, dtype=torch.long)
    op_pre = torch.zeros((op_num, op_num), dtype=torch.long)
    op_appertain = torch.zeros(op_num, dtype=torch.long)
    op_nums = torch.zeros(job_num, dtype=torch.long)
    op_mask = torch.zeros((op_num, 3), dtype=torch.long)
    op_accumulate = torch.zeros((op_num, op_num), dtype=torch.float)
    op_id = torch.zeros(op_num, dtype=torch.float)
    op_position_in_job = torch.zeros(op_num, dtype=torch.long)

    for j in jobs:
        j_first_op[j.id] = j.first_op
        op_nums[j.id] = j.op_num
        for i in range(j.op_num):
            op_position_in_job[j.first_op + i] = i
            for k in range(i + 1):
                op_accumulate[j.first_op + k][i + j.first_op] = 1
            op_id[j.first_op + i] = i
            cur_op = j.first_op + i
            op_appertain[cur_op] = j.id
            for index, m_id in enumerate(j.arranges[i]):
                op_m_adj[cur_op][m_id] = 1
                op_proc_time[cur_op][m_id] = j.process_times[i][index]
    j_last_op = j_first_op + op_nums - 1

    op_mask[j_first_op, 0] = 1
    op_mask[j_last_op, 2] = 1

    return [op_proc_time, op_m_adj, j_first_op, op_appertain, op_nums, j_last_op, op_mask, op_accumulate,
            op_position_in_job]


def load_instance_data_fixed(instance, op_num, max_op_num):
    job_num = instance['job_num']
    m_num = instance['machine_num']
    jobs = instance['jobs']
    bias = max_op_num - op_num

    op_proc_time = torch.zeros((max_op_num, m_num))
    op_m_adj = torch.zeros((max_op_num, m_num))
    j_first_op = torch.zeros(job_num, dtype=torch.long)
    op_appertain = torch.zeros(max_op_num, dtype=torch.long)
    op_nums = torch.zeros(job_num, dtype=torch.long)
    op_mask = torch.zeros((max_op_num, 3), dtype=torch.long)
    op_accumulate = torch.zeros((max_op_num, max_op_num), dtype=torch.float)
    op_id = torch.zeros(max_op_num, dtype=torch.float)
    op_position_in_job = torch.zeros(max_op_num, dtype=torch.long)

    for j in jobs:
        j_first_op[j.id] = j.first_op
        op_nums[j.id] = j.op_num
        for i in range(j.op_num):
            op_position_in_job[j.first_op + i] = i
            for k in range(i + 1):
                op_accumulate[j.first_op + k][i + j.first_op] = 1
            op_id[j.first_op + i] = i
            cur_op = j.first_op + i
            op_appertain[cur_op] = j.id
            for index, m_id in enumerate(j.arranges[i]):
                op_m_adj[cur_op][m_id] = 1
                op_proc_time[cur_op][m_id] = j.process_times[i][index]
    j_last_op = j_first_op + op_nums - 1

    op_mask[j_first_op, 0] = 1
    op_mask[j_last_op, 2] = 1
    if bias > 0:
        op_mask[-bias:] = 1

    op_same_job_adj = op_appertain.unsqueeze(0) == op_appertain.unsqueeze(1)
    return [op_proc_time, op_m_adj, j_first_op, op_appertain, op_nums, j_last_op, op_mask, op_accumulate,
            op_same_job_adj, op_position_in_job]


def read_instance(instance_name):
    if instance_name[0] == 'm':
        file_path = os.path.join('..', 'data', 'brandimarte', instance_name + '.txt')
    else:
        file_path = os.path.join('..', 'data', 'brandimarte', instance_name + '.txt')
    with open(file_path, 'r') as f:
        lines = f.readlines()
        header = lines[0].strip().split()
        job_num = int(header[0])
        machine_num = int(header[1])

        jobs = []
        machines = []

        op_num = 0
        for job_id, line in enumerate(lines[1:job_num + 1]):
            tokens = list(map(int, line.strip().split()))
            op_count = tokens[0]
            ptr = 1
            process_times = []
            arranges = []
            for _ in range(op_count):
                machine_count = tokens[ptr]
                ptr += 1
                process_time = []
                arrange = []
                for _ in range(machine_count):
                    machine = tokens[ptr]
                    time = tokens[ptr + 1]
                    process_time.append(time)
                    arrange.append(machine)
                    ptr += 2
                process_times.append(process_time)
                arranges.append(arrange)
            jobs.append(Job(job_id, process_times, arranges, op_num))
            op_num += op_count

        for m in range(machine_num):
            machines.append(Machine(m))

        instance = {'job_num': job_num, 'machine_num': machine_num, 'jobs': jobs, 'machines': machines,
                    'op_num': op_num}

        return instance


def PDR(state, pdr_id):
    j_id = None
    m_id = None
    last_op_ct, op_remaining, op_pt, op_arrange, successor_op_pt, m_ct, job_mask, idle_machines = state

    valid_job_ids = [idx for idx, masked in enumerate(job_mask) if not masked]

    if pdr_id == 0:
        min_ct = min(last_op_ct[j] for j in valid_job_ids)
        candidate_jobs = [j for j in valid_job_ids if last_op_ct[j] == min_ct]
        j_id = min(candidate_jobs)

        max_ct = max(m_ct) + 1
        for m_index in (op_arrange[j_id]):
            if m_ct[m_index] < max_ct and idle_machines[m_index]:
                m_id = m_index
    elif pdr_id == 1:
        max_remaining = max(op_remaining[j] for j in valid_job_ids)
        candidate_jobs = [j for j in valid_job_ids if op_remaining[j] == max_remaining]
        j_id = min(candidate_jobs)

        max_ct = max(m_ct) + 1
        for m_index in (op_arrange[j_id]):
            if m_ct[m_index] < max_ct and idle_machines[m_index]:
                m_id = m_index

    elif pdr_id == 2:
        max_pt = 1e6
        for j in valid_job_ids:
            for i in range(len(op_pt[j])):
                if op_pt[j][i] < max_pt and idle_machines[op_arrange[j][i]]:
                    j_id = j
                    m_id = op_arrange[j][i]


    elif pdr_id == 3:
        max_work = max(successor_op_pt[j] for j in valid_job_ids)
        candidate_jobs = [j for j in valid_job_ids if successor_op_pt[j] == max_work]
        j_id = min(candidate_jobs)

        max_ct = max(m_ct) + 1
        for m_index in (op_arrange[j_id]):
            if m_ct[m_index] < max_ct and idle_machines[m_index]:
                m_id = m_index

    if j_id is None or m_id is None:
        print("error!")

    return j_id, m_id


def norm_op_features(op_features, deleted_op):
    batch_size, op_num, feat_num = op_features.shape

    delete_mask = deleted_op
    all_deleted_mask = delete_mask.all(dim=1)
    valid_mask = ~delete_mask.unsqueeze(-1)

    masked_features = op_features.clone()
    masked_features[~valid_mask.expand_as(op_features)] = float('inf')
    min_vals = masked_features.min(dim=1, keepdim=True)[0]

    masked_features = op_features.clone()
    masked_features[~valid_mask.expand_as(op_features)] = -float('inf')
    max_vals = masked_features.max(dim=1, keepdim=True)[0]

    denominator = max_vals - min_vals + 1e-8
    op_features_normalized = (op_features - min_vals) / denominator

    delete_mask_expanded = delete_mask.unsqueeze(-1).expand_as(op_features)
    op_features_normalized[delete_mask_expanded] = 0.0

    for i in range(batch_size):
        if all_deleted_mask[i]:
            op_features_normalized[i] = 0.0

    return op_features_normalized


def standard_op_features(op_features, deleted_op, deleted_op_features='zero'):
    if deleted_op_features not in {'zero', 'keep'}:
        raise ValueError("deleted_op_features must be either 'zero' or 'keep'.")

    batch_size, op_num, feat_num = op_features.shape
    delete_mask = deleted_op
    original_op_features = op_features.clone()
    op_features = op_features.clone()
    op_features[delete_mask] = 0

    num_delete_nodes = delete_mask.sum(dim=1, keepdim=True)
    num_left_nodes = (op_num - num_delete_nodes).clamp_min(1)

    mean_fea = op_features.sum(dim=1) / num_left_nodes
    mean_fea = mean_fea.unsqueeze(1)

    temp = op_features.clone()
    delete_mask_expanded = delete_mask.unsqueeze(-1).expand_as(op_features)

    mean_fea_expanded = mean_fea.expand_as(temp)
    temp[delete_mask_expanded] = mean_fea_expanded[delete_mask_expanded]

    var_fea = ((temp - mean_fea) ** 2).sum(dim=1) / num_left_nodes
    std_fea = torch.sqrt(var_fea + 1e-8)

    features_to_normalize = (
        original_op_features if deleted_op_features == 'keep' else op_features
    )
    op_features_normalized = (features_to_normalize - mean_fea) / std_fea.unsqueeze(1)
    if deleted_op_features == 'zero':
        op_features_normalized[delete_mask] = 0

    op_features_normalized[delete_mask.all(dim=1)] = 0

    return op_features_normalized




def standard_machine_features(machine_features):
    batch_size, machine_num, feat_num = machine_features.shape

    mean_vals = machine_features.mean(dim=1, keepdim=True)
    std_vals = machine_features.std(dim=1, keepdim=True)

    normalized_features = (machine_features - mean_vals) / (std_vals + 1e-8)

    return normalized_features


def norm_machine_features(machine_features):
    batch_size, machine_num, feat_num = machine_features.shape

    min_vals = machine_features.min(dim=1, keepdim=True)[0]
    max_vals = machine_features.max(dim=1, keepdim=True)[0]

    denominator = max_vals - min_vals + 1e-8
    normalized_features = (machine_features - min_vals) / denominator

    return normalized_features


def standard_features(combo_feat):
    mean = combo_feat.mean(dim=(1, 2), keepdim=True)
    std = combo_feat.std(dim=(1, 2), keepdim=True)

    eps = 1e-8
    normalized = (combo_feat - mean) / (std + eps)

    return normalized


def norm_features(combo_feat):
    min_vals = combo_feat.min(dim=-1, keepdim=True)[0]
    max_vals = combo_feat.max(dim=-1, keepdim=True)[0]

    eps = 1e-8
    range_vals = max_vals - min_vals + eps

    normalized = (combo_feat - min_vals) / range_vals

    return normalized


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
