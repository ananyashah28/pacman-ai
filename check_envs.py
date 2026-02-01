import gymnasium as gym
import ale_py

# Register ALE environments
gym.register_envs(ale_py)

# Check available environments
all_envs = gym.envs.registry.keys()
pacman_envs = [env for env in all_envs if 'pacman' in env.lower() or 'ms_pacman' in env.lower()]

print("Available Pac-Man environments:")
for env in pacman_envs:
    print(f"  {env}")

# Try to create one
if pacman_envs:
    try:
        env = gym.make(pacman_envs[0])
        print(f"\nSuccessfully created: {pacman_envs[0]}")
        print(f"Action space: {env.action_space}")
        print(f"Observation space: {env.observation_space}")
    except Exception as e:
        print(f"Error creating {pacman_envs[0]}: {e}")
else:
    print("No Pac-Man environments found")