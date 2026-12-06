import numpy as np
import torch
import copy

from torch import nn
import torch.nn.functional as F
from env.JSSP_env import EnvState

from torch.utils.data import BatchSampler, SubsetRandomSampler
from hgnn import MultiLayerGNN


def batch_state(state, index):
    new_state = EnvState()
    new_state.op_feat = state.op_feat[index]
    new_state.machine_feat = state.machine_feat[index]
    new_state.edge_feat = state.edge_feat[index]
    new_state.op_m_adj = state.op_m_adj[index]
    new_state.candidate = state.candidate[index]
    new_state.select_mask = state.select_mask[index]
    new_state.op_mask = state.op_mask[index]
    return new_state


class RolloutBuffer:
    def __init__(self, cfg):
        self.device = cfg.device

        self.actions = []
        self.dones = []
        self.rewards = []
        self.logprobs = []
        self.values = []

        self.op_feat = []
        self.machine_feat = []
        self.edge_feat = []
        self.op_m_adj = []
        self.candidate = []
        self.op_mask = []
        self.select_mask = []

        self.gamma = cfg.gamma
        self.lmbda = cfg.lmbda

    def clear(self):
        del self.logprobs[:]
        del self.actions[:]
        del self.dones[:]
        del self.rewards[:]
        del self.values[:]

        del self.op_feat[:]
        del self.machine_feat[:]
        del self.edge_feat[:]
        del self.op_m_adj[:]
        del self.candidate[:]
        del self.select_mask[:]
        del self.op_mask[:]

    def store(self, state, action, logprob, reward, done, value):
        self.op_feat.append(state.op_feat)
        self.machine_feat.append(state.machine_feat)
        self.edge_feat.append(state.edge_feat)
        self.op_m_adj.append(state.op_m_adj)
        self.candidate.append(state.candidate)
        self.select_mask.append(state.select_mask)
        self.op_mask.append(state.op_mask)

        self.logprobs.append(logprob)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done.clone())
        self.values.append(value)

    def get(self):
        state = EnvState()
        state.op_feat = torch.stack(self.op_feat, dim=0).transpose(0, 1).flatten(0, 1)
        state.machine_feat = torch.stack(self.machine_feat, dim=0).transpose(0, 1).flatten(0, 1)
        state.edge_feat = torch.stack(self.edge_feat, dim=0).transpose(0, 1).flatten(0, 1)
        state.op_m_adj = torch.stack(self.op_m_adj, dim=0).transpose(0, 1).flatten(0, 1)
        state.candidate = torch.stack(self.candidate, dim=0).transpose(0, 1).flatten(0, 1)
        state.select_mask = torch.stack(self.select_mask, dim=0).transpose(0, 1).flatten(0, 1)
        state.op_mask = torch.stack(self.op_mask, dim=0).transpose(0, 1).flatten(0, 1)

        actions = torch.stack(self.actions, dim=0).transpose(0, 1).flatten(0, 1)
        logprobs = torch.stack(self.logprobs, dim=0).transpose(0, 1).flatten(0, 1)

        return state, actions, logprobs

    @torch.no_grad()
    def get_gae_advantage(self):
        dones = torch.stack(self.dones, dim=0).float()
        values = torch.stack(self.values, dim=0)
        next_values = torch.cat([values[1:, :], torch.zeros_like(values[:1, :])], dim=0)
        rewards = torch.stack(self.rewards, dim=0)

        td_deltas = rewards + self.gamma * next_values * (1 - dones) - values

        advantages = torch.zeros_like(rewards)
        advantage = torch.zeros(rewards.shape[1])

        for t in reversed(range(len(rewards))):
            advantage = td_deltas[t] + self.gamma * self.lmbda * advantage
            advantages[t] = advantage

        advantages = advantages.transpose(0, 1)
        v_target = advantages + values.transpose(0, 1)
        advantages = (advantages - advantages.mean(dim=1, keepdim=True)) / (advantages.std(dim=1, keepdim=True) + 1e-8)

        return advantages.flatten(0, 1), v_target.flatten(0, 1)


class ACMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.f1 = nn.Linear(input_dim, hidden_dim)
        self.f2 = nn.Linear(hidden_dim, hidden_dim)
        self.f3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.relu(self.f1(x))
        x = F.relu(self.f2(x))
        return self.f3(x)


class Actor(nn.Module):
    def __init__(self, input_dim, mlp_hidden_dim):
        super(Actor, self).__init__()

        self.actor = ACMLP(input_dim, mlp_hidden_dim, 1)

    def forward(self, x, mask):
        batch_size = x.size(0)
        scores = self.actor(x).squeeze(-1)
        scores = scores.masked_fill(mask, float('-inf'))
        flat_scores = scores.view(batch_size, -1)
        pi = F.softmax(flat_scores, dim=-1)
        return pi


class Critic(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.f1 = nn.Linear(input_dim, hidden_dim)
        self.f2 = nn.Linear(hidden_dim, hidden_dim)
        self.f3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, state):
        x = F.relu(self.f1(state))
        x = F.relu(self.f2(x))
        return self.f3(x)


class HeteroGnn_AC(nn.Module):
    def __init__(self, cfg):
        super(HeteroGnn_AC, self).__init__()
        self.device = cfg.device
        self.hgnn = MultiLayerGNN(cfg).to(cfg.device)
        self.actor = Actor(self.hgnn.actor_input_dim, cfg.ac_hidden_dim).to(cfg.device)
        self.critic = ACMLP(cfg.gnn_output_dim * 2, cfg.ac_hidden_dim, 1).to(cfg.device)
        self.critic_mode = getattr(cfg, 'critic_mode', 'single')
        if self.critic_mode not in {'single', 'dual'}:
            raise ValueError("critic_mode must be 'single' or 'dual'.")
        if self.critic_mode == 'dual':
            device = torch.device(cfg.device)
            devices = []
            if device.type == 'cuda':
                devices = [device.index if device.index is not None else torch.cuda.current_device()]
            with torch.random.fork_rng(devices=devices):
                self.critic2 = ACMLP(cfg.gnn_output_dim * 2, cfg.ac_hidden_dim, 1).to(cfg.device)

    def act(self, state):
        with torch.no_grad():
            op_feat, machine_feat, edge_feat, op_m_adj, candidate, select_mask, op_mask = self.read_state(
                state)
            x, _ = self.hgnn(op_m_adj, op_feat, machine_feat, edge_feat, op_mask, candidate)
            pi = self.actor(x, select_mask)
            return pi

    def evaluate(self, state, action=None, return_critic_values=False):
        op_feat, machine_feat, edge_feat, op_m_adj, candidate, select_mask, op_mask = self.read_state(
            state)

        x, global_features = self.hgnn(op_m_adj, op_feat, machine_feat, edge_feat, op_mask, candidate)
        pi = self.actor(x, select_mask)
        dist = torch.distributions.Categorical(pi)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action)

        v = self.critic(global_features)
        if self.critic_mode == 'dual':
            critic_values = torch.cat((v, self.critic2(global_features)), dim=-1)
            v = critic_values.min(dim=-1, keepdim=True).values
        else:
            critic_values = v

        values = critic_values if return_critic_values else v.squeeze(-1)
        return action, logprob, values, dist

    def read_state(self, state):
        if not state.op_feat.is_cuda:
            state = state.to(self.device)
        return (
            state.op_feat, state.machine_feat, state.edge_feat, state.op_m_adj, state.candidate,
            state.select_mask, state.op_mask
        )


class PPO:
    def __init__(self, cfg):
        self.value_loss_coef = getattr(cfg, 'value_loss_coef', 0.5)
        if not np.isfinite(self.value_loss_coef) or self.value_loss_coef < 0:
            raise ValueError('value_loss_coef must be finite and non-negative.')
        self.policy = HeteroGnn_AC(cfg).to(cfg.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.log_diagnostics = getattr(cfg, 'log_diagnostics', False)
        self.last_update_diagnostics = None
        self.last_minibatch_diagnostics = None
        self.lr_schedule = getattr(cfg, 'lr_schedule', 'constant')
        self.initial_lr = cfg.lr
        self.min_lr = getattr(cfg, 'min_lr', 3e-5)
        if self.lr_schedule == 'cosine':
            if self.min_lr < 0 or self.min_lr > self.initial_lr:
                raise ValueError('min_lr must satisfy 0 <= min_lr <= lr for cosine scheduling.')
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=cfg.n_episodes,
                eta_min=self.min_lr,
            )
        else:
            self.scheduler = None
        self.buffer = RolloutBuffer(cfg)
        self.epochs = cfg.n_epoches
        self.batch_size = cfg.batch_size
        self.clip_epsilon = cfg.clip_epsilon
        self.ent_schedule = getattr(cfg, 'ent_schedule', 'constant')
        self.initial_ent_coef = cfg.ent_coef
        self.min_ent_coef = getattr(cfg, 'min_ent_coef', 0.001)
        self.ent_coef = self.initial_ent_coef
        self.total_episode_updates = cfg.n_episodes
        self.episode_update_index = 0
        if self.ent_schedule == 'linear':
            if self.min_ent_coef < 0 or self.min_ent_coef > self.initial_ent_coef:
                raise ValueError(
                    'min_ent_coef must satisfy 0 <= min_ent_coef <= ent_coef '
                    'for linear scheduling.'
                )
        self.max_grad_norm = getattr(cfg, 'max_grad_norm', 0.0)
        if self.max_grad_norm < 0:
            raise ValueError('max_grad_norm must be non-negative; use 0 to disable clipping.')

    def update(self):
        self._set_entropy_coefficient()
        state, actions, logprobs = self.buffer.get()

        advantages, v_target = self.buffer.get_gae_advantage()

        losses = []
        diagnostic_sums = {}
        gradient_norms = []
        sample_visits = 0
        for _ in range(self.epochs):
            for index in BatchSampler(SubsetRandomSampler(range(len(actions))), batch_size=self.batch_size,
                                      drop_last=False):
                loss = self.learn(batch_state(state, index), actions[index],
                                  logprobs[index], advantages[index], v_target[index])

                losses.append(loss.detach())
                if self.log_diagnostics:
                    count = len(index)
                    sample_visits += count
                    for key, value in self.last_minibatch_diagnostics.items():
                        if key == 'grad_norm_pre_clip':
                            gradient_norms.append(value)
                        else:
                            diagnostic_sums[key] = diagnostic_sums.get(key, 0) + value * count
        if self.log_diagnostics:
            self.last_update_diagnostics = {
                key: (value / sample_visits).item() for key, value in diagnostic_sums.items()
            }
            norms = torch.stack(gradient_norms)
            self.last_update_diagnostics.update({
                'grad_norm_pre_clip_mean': norms.mean().item(),
                'grad_norm_pre_clip_max': norms.max().item(),
                'optimizer_steps': len(gradient_norms),
                'sample_visits': sample_visits,
            })
        self.buffer.clear()
        if self.scheduler is not None:
            self.scheduler.step()
        self.episode_update_index += 1
        return torch.stack(losses).mean().item()

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']

    def _set_entropy_coefficient(self):
        if self.ent_schedule != 'linear':
            return
        denominator = max(self.total_episode_updates - 1, 1)
        progress = min(self.episode_update_index / denominator, 1.0)
        self.ent_coef = (
            self.initial_ent_coef
            + progress * (self.min_ent_coef - self.initial_ent_coef)
        )

    def get_entropy_coefficient(self):
        self._set_entropy_coefficient()
        return self.ent_coef

    def learn(self, state, actions, logprobs, advantages, v_target):
        _, new_logprobs, values, dist = self.policy.evaluate(
            state, actions, return_critic_values=True)
        advantages = advantages.detach()
        logprobs = logprobs.detach()
        v_target = v_target.detach()

        ratios = torch.exp(new_logprobs - logprobs)
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        entropy = dist.entropy().mean()
        policy_loss = -torch.min(surr1, surr2).mean() - self.ent_coef * entropy.clone()

        value_loss = F.mse_loss(values[:, 0], v_target)
        critic1_loss = value_loss
        if self.policy.critic_mode == 'dual':
            critic2_loss = F.mse_loss(values[:, 1], v_target)
            value_loss = value_loss + critic2_loss

        loss = policy_loss + self.value_loss_coef * value_loss

        self.optimizer.zero_grad()
        loss.backward()
        if self.log_diagnostics:
            with torch.no_grad():
                log_ratio = new_logprobs.detach() - logprobs
                grads = [p.grad.detach() for p in self.policy.parameters() if p.grad is not None]
                self.last_minibatch_diagnostics = {
                    'critic1_mse': critic1_loss.detach(),
                    'approx_kl': ((ratios.detach() - 1) - log_ratio).mean(),
                    'clip_fraction': ((ratios.detach() - 1).abs() > self.clip_epsilon).float().mean(),
                    'grad_norm_pre_clip': torch.stack([g.norm(2) for g in grads]).norm(2),
                }
                if self.policy.critic_mode == 'dual':
                    self.last_minibatch_diagnostics.update({
                        'critic2_mse': critic2_loss.detach(),
                        'critic_disagreement_mae': (values[:, 0] - values[:, 1]).abs().mean().detach(),
                    })
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(),
                max_norm=self.max_grad_norm,
            )
        self.optimizer.step()

        return loss
