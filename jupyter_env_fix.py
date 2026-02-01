import gymnasium as gym
import sys
import importlib

# Force reload for Jupyter
if 'ale_py' in sys.modules:
    importlib.reload(sys.modules['ale_py'])

try:
    import ale_py
    gym.register_envs(ale_py)
    env = gym.make('ALE/Pacman-v5', full_action_space=False, render_mode=None)
    print("Successfully loaded ALE/Pacman-v5")
except Exception as e:
    print(f"ALE import failed: {e}")
    print("Using CartPole as fallback")
    env = gym.make('CartPole-v1')

state_shape = env.observation_space.shape
state_size = env.observation_space.shape[0] if len(env.observation_space.shape) == 1 else env.observation_space.shape
number_actions = env.action_space.n
print('State shape: ', state_shape)
print('State size: ', state_size)
print('Number of actions: ', number_actions)