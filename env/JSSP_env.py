from dataclasses import dataclass

import torch

from util.utils import *


@dataclass
class EnvState:
    op_feat: torch.Tensor = None

    machine_feat: torch.Tensor = None

    edge_feat: torch.Tensor = None

    op_m_adj: torch.Tensor = None

    op_proc_time: torch.Tensor = None

    candidate: torch.Tensor = None

    op_mask: torch.Tensor = None

    select_mask: torch.Tensor = None

    def to(self, device):
        self.op_feat = self.op_feat.to(device)
        self.machine_feat = self.machine_feat.to(device)
        self.edge_feat = self.edge_feat.to(device)
        self.op_m_adj = self.op_m_adj.to(device)
        self.candidate = self.candidate.to(device)
        self.select_mask = self.select_mask.to(device)
        self._device = device
        return self


class FJSPEnv:
    def __init__(self, instances, deleted_op_features='zero'):
        super().__init__()

        if deleted_op_features not in {'zero', 'keep'}:
            raise ValueError("deleted_op_features must be either 'zero' or 'keep'.")
        self.deleted_op_features = deleted_op_features

        self.instances = instances
        self.batch_size = len(instances)
        self.batch_idxes = torch.arange(self.batch_size)
        self.job_num = self.instances[0]['job_num']
        self.machine_num = self.instances[0]['machine_num']
        self.op_num = self.instances[0]['op_num']
        if any(instance['op_num'] != self.op_num for instance in self.instances):
            raise ValueError('All instances in one FJSPEnv batch must have the same operation count.')
        self.op_indices = torch.arange(self.op_num).unsqueeze(0)
        self.heuristic_makespan = 0

        data_num = 9
        tensors = [[] for _ in range(data_num)]
        for i in range(self.batch_size):
            load_data = load_instance_data(instances[i], self.op_num)
            for j in range(data_num):
                tensors[j].append(load_data[j])

        self.op_proc_times = torch.stack(tensors[0], dim=0)
        self.op_m_adj = torch.stack(tensors[1], dim=0)
        self.j_first_op = torch.stack(tensors[2], dim=0)
        self.op_appertain = torch.stack(tensors[3], dim=0)
        self.op_nums = torch.stack(tensors[4], dim=0)
        self.j_last_op = torch.stack(tensors[5], dim=0)
        self.op_mask = torch.stack(tensors[6], dim=0)
        self.op_accumulate = torch.stack(tensors[7], dim=0)
        self.op_pos_in_j = torch.stack(tensors[8], dim=0)

        self.j_current_op = self.j_first_op.clone()
        self.done = torch.zeros(self.batch_size, dtype=torch.bool)
        self.current_time = torch.zeros(self.batch_size, dtype=torch.float)

        self.min_vals = self.op_proc_times.view(self.op_proc_times.size(0), -1).min(dim=1, keepdim=True)[0]
        self.max_vals = self.op_proc_times.view(self.op_proc_times.size(0), -1).max(dim=1, keepdim=True)[0]
        self.ranges = self.max_vals - self.min_vals
        min_vals = self.min_vals.view(-1, 1, 1)
        ranges = self.ranges.view(-1, 1, 1)
        self.op_proc_times = (self.op_proc_times - min_vals) / ranges

        self.op_nei_m_num = torch.sum(self.op_m_adj, dim=2)
        self.op_done = torch.zeros((self.batch_size, self.op_num), dtype=torch.float)
        self.avg_op_proc_time = torch.sum(self.op_proc_times, dim=2).div(self.op_nei_m_num[:, :] + 1e-9)
        self.op_pt_lb = self.op_proc_times.masked_fill(self.op_proc_times == 0, float('inf')).min(dim=-1)[0]
        self.min_op_pt = torch.min(self.op_pt_lb, dim=1)[0]
        self.op_pt_ub = self.op_proc_times.max(dim=-1)[0]
        self.op_span = self.op_pt_ub - self.op_pt_lb
        self.op_end_t_lb = torch.bmm(self.op_pt_lb.unsqueeze(1), self.op_accumulate).squeeze(1)
        self.job_end_t_lb = self.op_end_t_lb.gather(dim=1, index=self.j_last_op)
        self.op_start_time_lb = self.op_end_t_lb - self.op_pt_lb
        self.op_end_time = torch.bmm(self.avg_op_proc_time.unsqueeze(1), self.op_accumulate).squeeze(1)
        self.job_end_time_j_level = self.op_end_time.gather(dim=1, index=self.j_last_op)
        self.job_end_time = self.job_end_time_j_level.gather(1, self.op_appertain)
        self.op_start_time = self.op_end_time - self.avg_op_proc_time
        self.op_unscheduled_num = self.op_nums.gather(1, self.op_appertain)
        self.op_waiting_time = torch.zeros((self.batch_size, self.op_num), dtype=torch.float)
        self.deleted_op = torch.full((self.batch_size, self.op_num), dtype=torch.bool, fill_value=False)
        self.op_waiting_time = torch.zeros((self.batch_size, self.op_num), dtype=torch.float)

        total_times = torch.sum(self.op_proc_times, dim=1)
        self.m_nei_op_num = torch.sum(self.op_m_adj, dim=1)
        self.m_op_avg_times = torch.where(self.m_nei_op_num > 0, total_times / self.m_nei_op_num, torch.tensor(0.0))
        self.m_available_time = torch.zeros((self.batch_size, self.machine_num), dtype=torch.float)
        self.m_utilization = torch.zeros((self.batch_size, self.machine_num), dtype=torch.float)

        self.processing_job = torch.full((self.batch_size, self.job_num), dtype=torch.bool, fill_value=False)
        self.finished_job = torch.full((self.batch_size, self.job_num), dtype=torch.bool, fill_value=False)
        self.processing_machine = torch.full((self.batch_size, self.machine_num), dtype=torch.bool, fill_value=False)
        self.job_mask = torch.full((self.batch_size, self.job_num), dtype=torch.bool, fill_value=False)

        self.step_count = 0

        self.old_op_mask = self.op_mask.clone()
        self.old_op_m_adj = self.op_m_adj.clone()
        self.old_op_proc_time = self.op_proc_times.clone()
        self.old_op_pt_lb = self.op_pt_lb.clone()

        self.select_mask = None

    def reset(self):
        self.op_m_adj = self.old_op_m_adj.clone()
        self.op_proc_times = self.old_op_proc_time.clone()
        self.op_mask = self.old_op_mask.clone()
        self.op_pos = self.op_pos_in_j.clone()
        self.step_count = 0

        self.j_current_op = self.j_first_op.clone()
        self.done = torch.zeros(self.batch_size, dtype=torch.bool)
        self.current_time = torch.zeros(self.batch_size, dtype=torch.float)
        self.deleted_op = torch.full((self.batch_size, self.op_num), dtype=torch.bool, fill_value=False)

        self.op_nei_m_num = torch.sum(self.op_m_adj, dim=2)
        self.op_done = torch.zeros((self.batch_size, self.op_num), dtype=torch.float)
        self.avg_op_proc_time = torch.sum(self.op_proc_times, dim=2).div(self.op_nei_m_num[:, :] + 1e-9)
        self.op_pt_lb = self.old_op_pt_lb.clone()
        self.op_end_t_lb = torch.bmm(self.op_pt_lb.unsqueeze(1), self.op_accumulate).squeeze(1)
        self.job_end_t_lb = self.op_end_t_lb.gather(dim=1, index=self.j_last_op)
        self.op_start_time_lb = self.op_end_t_lb - self.op_pt_lb
        self.op_end_time = torch.bmm(self.avg_op_proc_time.unsqueeze(1), self.op_accumulate).squeeze(1)
        self.job_end_time_j_level = self.op_end_time.gather(dim=1, index=self.j_last_op)
        self.job_end_time = self.job_end_time_j_level.gather(1, self.op_appertain)
        self.job_remaining_time = self.job_end_time_j_level.clone()
        self.op_start_time = self.op_end_time - self.avg_op_proc_time
        self.op_unscheduled_num = self.op_nums.gather(1, self.op_appertain)
        self.op_nums_op_level = self.op_nums.gather(1, self.op_appertain)
        self.op_waiting_time = torch.zeros((self.batch_size, self.op_num), dtype=torch.float)

        self.job_mask = torch.full((self.batch_size, self.job_num), dtype=torch.bool, fill_value=False)
        self.processing_machine = torch.full((self.batch_size, self.machine_num), dtype=torch.bool, fill_value=False)
        self.processing_job = torch.full((self.batch_size, self.job_num), dtype=torch.bool, fill_value=False)
        self.finished_job = torch.full((self.batch_size, self.job_num), dtype=torch.bool, fill_value=False)

        self.candidate_ready = torch.ones((self.batch_size, self.job_num), dtype=torch.bool)
        self.candidate_free_time = torch.zeros((self.batch_size, self.job_num), dtype=torch.float)

        self.m_nei_op_num = torch.sum(self.op_m_adj, dim=1)
        self.m_available_time = torch.zeros((self.batch_size, self.machine_num), dtype=torch.float)
        self.m_utilization = torch.zeros((self.batch_size, self.machine_num), dtype=torch.float)

        self.m_work_time = torch.zeros((self.batch_size, self.machine_num), dtype=torch.float)
        self.m_last_j = torch.zeros((self.batch_size, self.machine_num), dtype=torch.long)

        self.makeSpan = torch.max(self.job_end_t_lb, dim=1)[0]

        self.j_ready_time = torch.zeros((self.batch_size, self.job_num), dtype=torch.float)

        return self.get_state()

    def step(self, action):
        self.step_count += 1

        self.allocate_op(action)

        self.to_next_state()
        state = self.get_state()

        old_makespan = self.makeSpan
        agent_makespan = torch.max(self.job_end_t_lb, dim=1)[0]
        absolute_reward = old_makespan - agent_makespan

        reward = absolute_reward

        self.makeSpan = agent_makespan
        return state, reward, self.done

    def allocate_op(self, action):

        j_id = action // self.machine_num
        m_id = action % self.machine_num

        op_id = self.j_current_op[self.batch_idxes, j_id]

        self.candidate_ready[self.batch_idxes, j_id] = False
        self.candidate_free_time[self.batch_idxes, j_id] = 0
        self.job_remaining_time[self.batch_idxes, j_id] -= self.avg_op_proc_time[self.batch_idxes, op_id]

        remain_op_m_adj = torch.zeros((self.batch_size, self.machine_num), dtype=torch.float)
        remain_op_m_adj[self.batch_idxes, m_id] = 1
        self.op_m_adj[self.batch_idxes, op_id] = remain_op_m_adj[self.batch_idxes, :]

        process_time = self.op_proc_times[self.batch_idxes, op_id, m_id]

        self.j_ready_time[self.batch_idxes, j_id] = self.current_time[self.batch_idxes] + process_time
        self.op_done[self.batch_idxes, op_id] = 1
        self.op_nei_m_num[self.batch_idxes, op_id] = 1
        self.avg_op_proc_time[self.batch_idxes, op_id] = process_time
        self.op_pt_lb[self.batch_idxes, op_id] = process_time

        first_op = self.j_first_op[self.batch_idxes, j_id]
        last_op = self.j_last_op[self.batch_idxes, j_id]
        job_range_mask = (self.op_indices >= first_op.unsqueeze(1)) & (
            self.op_indices <= last_op.unsqueeze(1)
        )
        self.op_unscheduled_num -= job_range_mask.to(self.op_unscheduled_num.dtype)
        self.op_pos -= job_range_mask.to(self.op_pos.dtype)

        remaining_op_mask = (self.op_indices >= op_id.unsqueeze(1)) & (
            self.op_indices <= last_op.unsqueeze(1)
        )
        time_bias_lb = self.op_start_time_lb[self.batch_idxes, op_id] - self.current_time
        self.op_start_time_lb -= remaining_op_mask.to(self.op_start_time_lb.dtype) * time_bias_lb.unsqueeze(1)
        self.op_start_time_lb[self.batch_idxes, op_id] = self.current_time

        self.op_end_time[self.batch_idxes] = self.op_start_time[self.batch_idxes] + self.avg_op_proc_time[
            self.batch_idxes]
        self.job_end_time_j_level = self.op_end_time[self.batch_idxes].gather(dim=1,
                                                                              index=self.j_last_op[self.batch_idxes])
        self.job_end_time[self.batch_idxes] = self.job_end_time_j_level.gather(1, self.op_appertain[self.batch_idxes])

        self.op_end_t_lb[self.batch_idxes] = self.op_start_time_lb[self.batch_idxes] + self.op_pt_lb[self.batch_idxes]
        self.job_end_t_lb = self.op_end_t_lb[self.batch_idxes].gather(dim=1, index=self.j_last_op[self.batch_idxes])

        undone_mask = ~self.deleted_op
        undone_mask_expanded = undone_mask.unsqueeze(-1)
        masked_adj = self.op_m_adj * undone_mask_expanded
        self.m_nei_op_num = torch.sum(masked_adj, dim=1)

        self.m_available_time[self.batch_idxes, m_id] = self.current_time[self.batch_idxes] + process_time
        self.m_last_j[self.batch_idxes, m_id] = j_id

        self.processing_machine[self.batch_idxes, m_id] = True
        self.processing_job[self.batch_idxes, j_id] = True
        self.j_current_op[self.batch_idxes, j_id] += 1

    def get_state(self):
        j_current_op = torch.clamp(self.j_current_op, max=self.j_last_op)

        op_waiting_t = torch.zeros((self.batch_size, self.op_num), dtype=torch.float)
        batch_indices = self.batch_idxes.unsqueeze(1).expand(-1, self.job_num)
        op_waiting_t[batch_indices, j_current_op] = self.candidate_free_time[self.batch_idxes]
        op_nei_m_num = self.op_nei_m_num / self.machine_num
        job_remaining_time = self.job_remaining_time.gather(1, self.op_appertain)

        op_features = torch.cat([
            self.op_done.unsqueeze(-1),
            self.op_end_t_lb.unsqueeze(-1),
            self.op_pt_lb.unsqueeze(-1),
            self.op_span.unsqueeze(-1),
            op_nei_m_num.unsqueeze(-1),
            self.avg_op_proc_time.unsqueeze(-1),
            self.op_unscheduled_num.unsqueeze(-1),
            job_remaining_time.unsqueeze(-1),
            op_waiting_t.unsqueeze(-1),
        ], dim=2)
        op_features = standard_op_features(
            op_features, self.deleted_op, self.deleted_op_features
        )

        potential_idle_time = self.current_time.unsqueeze(1) - self.m_available_time
        m_idle_time = potential_idle_time.masked_fill(self.processing_machine, 0.0)

        indices = j_current_op.unsqueeze(-1).expand(-1, -1, self.op_m_adj.size(-1))
        job_m_adj = torch.gather(self.op_m_adj, 1, indices)
        m_nei_op_num_candidate = torch.sum(job_m_adj, dim=1)
        m_remaining_proc_t = torch.clamp_min(
            self.m_available_time - self.current_time.unsqueeze(1), 0.0
        )
        m_features = torch.cat([
            self.processing_machine.unsqueeze(-1),
            self.m_nei_op_num.unsqueeze(-1),
            m_nei_op_num_candidate.unsqueeze(-1),
            self.m_available_time.unsqueeze(-1),
            m_remaining_proc_t.unsqueeze(-1),
            m_idle_time.unsqueeze(-1),
        ], dim=2)
        machine_features = standard_machine_features(m_features)

        processing_machine_expanded = self.processing_machine.unsqueeze(1).expand_as(self.op_m_adj)
        op_m_adj = self.op_m_adj > 0.5
        machine_mask = ~op_m_adj | processing_machine_expanded

        self.machine_mask = machine_mask[self.batch_idxes.unsqueeze(1), j_current_op]

        object_mask = torch.zeros_like(self.op_mask, dtype=torch.bool)
        object_mask[:, :, 2] = self.deleted_op
        object_mask[:, 1:, 0] = self.deleted_op[:, :-1]
        self.op_mask = self.op_mask | object_mask

        c_op_pt = self.op_proc_times.gather(dim=1, index=indices)
        max_m_pt = torch.max(c_op_pt, dim=1)[0]
        max_op_pt = torch.max(c_op_pt, dim=2)[0]

        ratio_op_max = c_op_pt / (max_op_pt.unsqueeze(-1) + 1e-8)
        ratio_machine_max = c_op_pt / (max_m_pt.unsqueeze(1) + 1e-8)
        ratio_p_j_rt = c_op_pt / (self.job_remaining_time.unsqueeze(-1) + 1e-8)

        edge_feat = torch.cat([
            c_op_pt.unsqueeze(-1),
            ratio_op_max.unsqueeze(-1),
            ratio_machine_max.unsqueeze(-1),
            ratio_p_j_rt.unsqueeze(-1),
        ], dim=-1)

        undone_mask_expanded = (~self.deleted_op).unsqueeze(-1)
        masked_adj = self.op_m_adj * undone_mask_expanded

        job_mask_expanded = self.job_mask.unsqueeze(-1).expand(-1, -1, self.machine_num)
        self.select_mask = job_mask_expanded | self.machine_mask

        return EnvState(
            op_feat=op_features,
            machine_feat=machine_features,
            edge_feat=edge_feat,
            op_m_adj=masked_adj,
            op_proc_time=self.op_proc_times,
            select_mask=self.select_mask,
            candidate=j_current_op,
            op_mask=self.op_mask,
        )

    def to_next_state(self):

        need_to_next_time = self.update_job_mask()
        while need_to_next_time.any():
            batch_idxes = need_to_next_time.nonzero(as_tuple=True)[0]
            m_a_t = torch.where(self.m_available_time[batch_idxes] > self.current_time[batch_idxes, None],
                                self.m_available_time[batch_idxes], 10000)
            min_a_t = torch.min(m_a_t, dim=1)[0]

            machines = torch.where(
                (torch.abs(m_a_t - min_a_t[:, None]) < 0.001) & (self.processing_machine[batch_idxes]), True, False)

            time_bias = torch.zeros(self.batch_size, dtype=torch.float)
            time_bias[batch_idxes] = min_a_t - self.current_time[batch_idxes]
            expanded_time_bias = time_bias.view(-1, 1).expand_as(self.m_work_time)
            self.m_work_time[self.processing_machine] += expanded_time_bias[self.processing_machine]

            self.current_time[batch_idxes] = min_a_t

            global_machines_mask = torch.zeros_like(self.processing_machine, dtype=torch.bool)
            global_machines_mask[batch_idxes] = machines
            self.processing_machine[global_machines_mask] = False
            self.candidate_free_time += self.candidate_ready.float() * time_bias.unsqueeze(1)

            valid_batch_idx, valid_machine_idx = torch.where(global_machines_mask)
            job_indices = self.m_last_j[valid_batch_idx, valid_machine_idx]

            self.processing_job[valid_batch_idx, job_indices] = False
            self.candidate_ready[valid_batch_idx, job_indices] = True

            j_current_op = self.j_current_op[valid_batch_idx, job_indices]
            j_last_op = self.j_last_op[valid_batch_idx, job_indices]
            self.finished_job[valid_batch_idx, job_indices] = j_current_op > j_last_op

            valid_op_indices = j_current_op - 1
            op_mask = valid_op_indices >= 0
            if op_mask.any():
                self.deleted_op[valid_batch_idx[op_mask], valid_op_indices[op_mask]] = True

            self.done[batch_idxes] = self.finished_job[batch_idxes].all(dim=1)

            need_to_next_time = self.update_job_mask()

    def update_job_mask(self):
        j_current_op = torch.where(self.j_current_op > self.j_last_op, self.j_last_op, self.j_current_op)
        op_proc_time = self.op_proc_times.gather(1,
                                                 j_current_op.unsqueeze(-1).expand(-1, -1, self.op_proc_times.size(2)))

        idle_m = ~ self.processing_machine.unsqueeze(1).expand_as(op_proc_time)
        idle_j = ~ (self.processing_job | self.finished_job)[:, :, None].expand_as(op_proc_time)

        eligible_j = torch.where(op_proc_time > 0, idle_m & idle_j, False)
        self.job_mask = ~(eligible_j.any(dim=-1))
        need_schedule = self.job_mask.all(dim=1) & ~self.done

        return need_schedule

    def getMakeSpan(self):
        realMakeSpan = self.makeSpan * self.ranges.view(-1) + self.min_vals.view(-1)
        return realMakeSpan

    def whatIfHeuristic(self):

        op_start_time_lb = self.op_start_time_lb.clone()
        op_pt_lb = self.op_pt_lb.clone()

        j_remaining_time = self.job_remaining_time.clone()
        j_remaining_time[self.job_mask] = 0
        j_id = torch.argmax(j_remaining_time, dim=1)

        batch_indices = torch.arange(self.batch_size, device=self.select_mask.device)
        invalid_machines = self.select_mask[batch_indices, j_id]
        masked_m_time = self.m_available_time.clone()
        masked_m_time[invalid_machines] = float('inf')
        m_id = torch.argmin(masked_m_time, dim=1)

        op_id = self.j_current_op[batch_indices, j_id]

        process_time = self.op_proc_times[self.batch_idxes, op_id, m_id]
        op_pt_lb[self.batch_idxes, op_id] = process_time

        last_op = self.j_last_op[self.batch_idxes, j_id]

        for i in range(self.batch_idxes.size(0)):
            time_bias_lb = op_start_time_lb[i][op_id[i]] - self.current_time[i]
            estimate_time = op_start_time_lb[i, op_id[i]:last_op[i] + 1]
            op_start_time_lb[i, op_id[i]:last_op[i] + 1] = estimate_time - time_bias_lb
            op_start_time_lb[i, op_id[i]] = self.current_time[i]

        op_end_t_lb = op_start_time_lb + op_pt_lb
        heuristic_job_end_t_lb = op_end_t_lb[self.batch_idxes].gather(dim=1, index=self.j_last_op[self.batch_idxes])

        return torch.max(heuristic_job_end_t_lb, dim=1)[0]
