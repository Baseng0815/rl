#!/usr/bin/env python3

import gymnasium as gym
from tqdm import tqdm
import rl
import time

experience_buffer_size = 1000
action_hold = 1
epsilon = 0.05
discount_rate = 0.99
batch_size = 32
epochs_per_step = 1
copy_period = 100

num_envs = 1
num_episodes = 10000

envs = gym.make_vec('CartPole-v1', num_envs=num_envs, vectorization_mode='sync', render_mode=None)

agent = rl.VanillaDQNAgentWrapper(experience_buffer_size, action_hold, epsilon,
                                  discount_rate, batch_size, epochs_per_step,
                                  copy_period)

# train
obs, infos = envs.reset(seed=42)

# for all environments
cum_episodes = 0
cum_reward = 0
print(f"Training agent for {num_episodes} episodes...")
while cum_episodes < num_episodes:
    actions = agent.next_actions(obs)

    next_obs, rewards, terminates, truncates, infos = envs.step(actions)
    prev_cum_episodes = cum_episodes
    cum_episodes += sum(terminates)
    cum_reward += sum(rewards)
    if prev_cum_episodes != cum_episodes:
        print(f"Progress: {cum_episodes}/{num_episodes} episodes ({cum_episodes/num_episodes*100}%, avg. reward {cum_reward // cum_episodes})")

    agent.update(obs, actions, rewards, terminates, next_obs)
    obs = next_obs

# evaluate
print(f"Evaluating agent...")
envs = gym.make_vec('CartPole-v1', num_envs=1, vectorization_mode='sync', render_mode='human')
obs, infos = envs.reset(seed=42)
cum_reward = 0
cum_episodes = 0
episode_reward = 0
while True:
    actions = agent.next_actions(obs)
    obs, reward, terminates, _, _ = envs.step(actions)
    episode_reward += reward[0]
    if terminates:
        cum_reward += episode_reward
        cum_episodes += 1
        print(f"Episode reward: {episode_reward} (avg. {cum_reward // cum_episodes})")
        episode_reward = 0
