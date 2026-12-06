import torch

from util.utils import *
from actor_critic import PPO


class SchooLoom:
    def __init__(self, cfg):
        self.ppo = PPO(cfg)
        self.device = cfg.device

    def predict(self, state, strategy='greedy'):
        with torch.no_grad():
            pi = self.ppo.policy.act(state)
            if strategy == 'greedy':
                action = pi.argmax(dim=1)
            else:
                dist = torch.distributions.Categorical(pi)
                action = dist.sample()
        return action

    def select_action(self, state):
        with torch.no_grad():
            action, logprob, v, _ = self.ppo.policy.evaluate(state)
        return action, logprob, v

    def update(self):
        loss = self.ppo.update()
        return loss

    def train(self, env):
        self.ppo.policy.train()
        state = env.reset()
        all_reward = -env.makeSpan.clone()
        for _ in range(env.op_num):
            action, logprob, value = self.select_action(state)
            next_state, reward, done = env.step(action)

            self.ppo.buffer.store(state, action, logprob, reward, done, value)
            state = next_state

            all_reward += reward

        loss = self.update()

        return torch.mean(all_reward).item(), loss

    def save(self, path):
        torch.save({
            'model': self.ppo.policy.state_dict(),
            'architecture': {
                'critic_mode': self.ppo.policy.critic_mode,
                'edge_mode': self.ppo.policy.hgnn.edge_mode,
                'om_mode': self.ppo.policy.hgnn.om_mode,
                'op_pooling': self.ppo.policy.hgnn.op_pooling,
                'deleted_op_features': self.ppo.policy.hgnn.deleted_op_features,
                'combo_input_dim': self.ppo.policy.hgnn.combo_input_dim,
                'actor_input_dim': self.ppo.policy.hgnn.actor_input_dim,
            },
            'training': {
                'lr_schedule': self.ppo.lr_schedule,
                'initial_lr': self.ppo.initial_lr,
                'min_lr': self.ppo.min_lr,
                'current_lr': self.ppo.get_learning_rate(),
                'ent_coef': self.ppo.ent_coef,
                'ent_schedule': self.ppo.ent_schedule,
                'initial_ent_coef': self.ppo.initial_ent_coef,
                'min_ent_coef': self.ppo.min_ent_coef,
                'max_grad_norm': self.ppo.max_grad_norm,
            },
        }, path)

    def load(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f'Model file {path} not found!')
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        weights = checkpoint['model']
        inferred_mode = 'dual' if any(k.startswith('critic2.') for k in weights) else 'single'
        saved_mode = checkpoint.get('architecture', {}).get('critic_mode', inferred_mode)
        if saved_mode != inferred_mode:
            raise ValueError('Checkpoint critic metadata does not match its weights.')
        if saved_mode != self.ppo.policy.critic_mode:
            raise ValueError(
                f'Checkpoint uses {saved_mode} critics, but the model uses '
                f'{self.ppo.policy.critic_mode}. Set --critic_mode {saved_mode}.')
        self.ppo.policy.load_state_dict(checkpoint['model'])


if __name__ == '__main__':
    obs = [[[1, 1, 1, 1], [0, 0, 0, 0]],
           [[2, 2, 2, 2], [0, 0, 0, 0]]]
