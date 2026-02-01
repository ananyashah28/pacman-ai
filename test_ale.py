
import gymnasium as gym
import ale_py
gym.register_envs(ale_py)
env = gym.make('ALE/Pacman-v5', full_action_space=False)
print('State shape:', env.observation_space.shape)
print('Number of actions:', env.action_space.n)
