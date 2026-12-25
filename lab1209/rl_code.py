import os, time, math, pickle
import numpy as np
from collections import defaultdict
from ple.games.flappybird import FlappyBird
from ple import PLE

MIN_EXPLORING_RATE = 0.01
MIN_LEARNING_RATE = 0.5
BUCKET_RANGE_PER_FEATURE = {
    'next_next_pipe_bottom_y': 40,
    'next_next_pipe_dist_to_player': 512,
    'next_next_pipe_top_y': 40,
    'next_pipe_bottom_y': 20,
    'next_pipe_dist_to_player': 20,
    'next_pipe_top_y': 20,
    'player_vel': 4,
    'player_y': 16,
}
RELATIVE_Y = ('next_next_pipe_bottom_y', 'next_next_pipe_top_y', 'next_pipe_bottom_y', 'next_pipe_top_y')


def make_env(seed):
    # libpng prints a harmless "iCCP: known incorrect sRGB profile" warning for each sprite;
    # silence the C-level stderr while the game loads its images
    import sys
    sys.stderr.flush()
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        game = FlappyBird()
        env = PLE(game, fps=30, display_screen=False, rng=np.random.RandomState(seed))
        env.init()
        env.reset_game()
    finally:
        os.dup2(saved, 2)
        os.close(saved); os.close(devnull)
    return game, env


class Agent:
    """Tabular agent from the lab (same discretisation, epsilon-greedy, rate schedule)."""

    def __init__(self, bucket_range_per_feature, num_action, t=0, discount_factor=0.99, seed=0):
        self.update_parameters(t)
        self.q_table = defaultdict(lambda: np.zeros(num_action))
        self.discount_factor = discount_factor
        self.num_action = num_action
        self.bucket_range_per_feature = bucket_range_per_feature
        self.keys = sorted(bucket_range_per_feature)
        self.rng = np.random.RandomState(seed)

    def select_action(self, state):
        state_idx = self.get_state_idx(state)
        if self.rng.rand() < self.exploring_rate:
            return self.rng.choice(self.num_action)
        return int(np.argmax(self.q_table[state_idx]))

    def get_state_idx(self, state):
        # same as the lab's version (pipe y relative to the bird, sorted keys, bucketing),
        # without the per-step deepcopy
        py = state['player_y']
        return tuple(int((state[k] - py if k in RELATIVE_Y else state[k]) / self.bucket_range_per_feature[k])
                     for k in self.keys)

    def update_parameters(self, episode):
        self.exploring_rate = max(MIN_EXPLORING_RATE, min(0.5, 0.99 ** (episode / 30)))
        self.learning_rate = max(MIN_LEARNING_RATE, min(0.5, 0.99 ** (episode / 30)))

    def shutdown_explore(self):
        self.exploring_rate = 0


class QLearningAgent(Agent):
    def update_policy(self, state, action, reward, state_prime, action_prime=None):
        # off-policy target: best action in s'
        s, s2 = self.get_state_idx(state), self.get_state_idx(state_prime)
        best_q = np.max(self.q_table[s2])
        self.q_table[s][action] += self.learning_rate * (
            reward + self.discount_factor * best_q - self.q_table[s][action])


class SarsaAgent(Agent):
    def update_policy(self, state, action, reward, state_prime, action_prime):
        # on-policy target: the action a' the (epsilon-greedy) policy actually takes in s'
        s, s2 = self.get_state_idx(state), self.get_state_idx(state_prime)
        next_q = self.q_table[s2][action_prime]
        self.q_table[s][action] += self.learning_rate * (
            reward + self.discount_factor * next_q - self.q_table[s][action])


AGENTS = {'Q-learning': QLearningAgent, 'SARSA': SarsaAgent}


def train(algo, seed, num_episode=40000, print_every_episode=500, max_steps=10000, log_dir=None):
    np.random.seed(seed)
    game, env = make_env(seed)
    actions = env.getActionSet()
    agent = AGENTS[algo](BUCKET_RANGE_PER_FEATURE, len(actions), seed=seed)
    log = dict(episode=[], reward_per_epoch=[], lifetime_per_epoch=[], exploring_rates=[], learning_rates=[],
               train_lifetime=[], train_reward=[])
    blk_t, blk_r = [], []
    logf = open(os.path.join(log_dir, f'{algo}_{seed}.log'), 'w') if log_dir else None
    t_start = time.time()
    for episode in range(num_episode):
        env.reset_game()
        greedy = episode % print_every_episode == 0
        if greedy:  # as in the lab: every 500 episodes, act greedily to see the performance
            agent.shutdown_explore()
        state = game.getGameState()
        action = agent.select_action(state)
        cum_reward, t = 0, 0
        while not env.game_over() and t < max_steps:
            reward = env.act(actions[action])
            cum_reward += reward
            state_prime = game.getGameState()
            if algo == 'SARSA':
                # SARSA: pick a' with the current policy first, the update bootstraps from Q(s', a')
                action_prime = agent.select_action(state_prime)
                agent.update_policy(state, action, reward, state_prime, action_prime)
            else:
                # Q-learning (lab order): update with max_a' Q(s', a'), then choose the next action
                agent.update_policy(state, action, reward, state_prime)
                action_prime = agent.select_action(state_prime)
            state, action = state_prime, action_prime
            t += 1
        agent.update_parameters(episode)
        if greedy:
            log['episode'].append(episode)
            log['reward_per_epoch'].append(cum_reward)
            log['lifetime_per_epoch'].append(t)
            log['exploring_rates'].append(agent.exploring_rate)
            log['learning_rates'].append(agent.learning_rate)
            if blk_t:
                log['train_lifetime'].append(float(np.mean(blk_t)))
                log['train_reward'].append(float(np.mean(blk_r)))
            blk_t, blk_r = [], []
            if logf:
                logf.write(f'{episode} greedy_t={t} reward={cum_reward} '
                           f'train_mean_t={log["train_lifetime"][-1] if log["train_lifetime"] else 0:.1f} '
                           f'elapsed={time.time() - t_start:.0f}s\n')
                logf.flush()
        else:
            blk_t.append(t)
            blk_r.append(cum_reward)
    log['train_lifetime'].append(float(np.mean(blk_t)))
    log['train_reward'].append(float(np.mean(blk_r)))
    log['seconds'] = time.time() - t_start
    log['q_table'] = dict(agent.q_table)
    return log
