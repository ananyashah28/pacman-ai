# Deep Convolutional Q-Learning for Pac-Man

# Part 0 - Installing the required packages and importing the libraries

# Installing Gymnasium

# !pip install gymnasium
# !pip install "gymnasium[atari, accept-rom-license]"
# !apt-get install -y swig
# !pip install gymnasium[box2d]

# Importing the libraries

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
from torch.utils.data import DataLoader, TensorDataset

# Part 1 - Building the AI

# Creating the architecture of the Neural Network

class Network(nn.Module):

  def __init__(self, action_size, input_shape, seed = 42):
    super(Network, self).__init__()
    self.seed = torch.manual_seed(seed)
    
    # Check if input is image (3D) or vector (1D)
    if len(input_shape) == 3:  # Image input (H, W, C)
      self.conv1 = nn.Conv2d(3, 32, kernel_size = 8, stride = 4)
      self.bn1 = nn.BatchNorm2d(32)
      self.conv2 = nn.Conv2d(32, 64, kernel_size = 4, stride = 2)
      self.bn2 = nn.BatchNorm2d(64)
      self.conv3 = nn.Conv2d(64, 64, kernel_size = 3, stride = 1)
      self.bn3 = nn.BatchNorm2d(64)
      self.conv4 = nn.Conv2d(64, 128, kernel_size = 3, stride = 1)
      self.bn4 = nn.BatchNorm2d(128)
      self.fc1 = nn.Linear(10 * 10 * 128, 512)
      self.fc2 = nn.Linear(512, 256)
      self.fc3 = nn.Linear(256, action_size)
      self.is_conv = True
    else:  # Vector input
      self.fc1 = nn.Linear(input_shape[0], 128)
      self.fc2 = nn.Linear(128, 128)
      self.fc3 = nn.Linear(128, action_size)
      self.is_conv = False

  def forward(self, state):
    if self.is_conv:
      x = F.relu(self.bn1(self.conv1(state)))
      x = F.relu(self.bn2(self.conv2(x)))
      x = F.relu(self.bn3(self.conv3(x)))
      x = F.relu(self.bn4(self.conv4(x)))
      x = x.view(x.size(0), -1)
      x = F.relu(self.fc1(x))
      x = F.relu(self.fc2(x))
      return self.fc3(x)
    else:
      x = F.relu(self.fc1(state))
      x = F.relu(self.fc2(x))
      return self.fc3(x)

# Part 2 - Training the AI

# Setting up the environment

import gymnasium as gym
import ale_py

# Register ALE environments
gym.register_envs(ale_py)

# Try Pac-Man variants in order of preference
env_variants = [
    'ALE/Pacman-v5',
    'ALE/MsPacman-v5', 
    'MsPacman-v4',
    'MsPacmanNoFrameskip-v4',
    'MsPacman-v0',
    'MsPacmanNoFrameskip-v0'
]

env = None
for env_name in env_variants:
    try:
        env = gym.make(env_name, full_action_space=False)
        print(f"Successfully loaded: {env_name}")
        break
    except Exception as e:
        print(f"Failed to load {env_name}: {e}")
        continue

if env is None:
    raise RuntimeError("Could not load any Pac-Man environment variant")

state_shape = env.observation_space.shape
state_size = env.observation_space.shape[0] if len(env.observation_space.shape) == 1 else env.observation_space.shape
number_actions = env.action_space.n
print('State shape: ', state_shape)
print('State size: ', state_size)
print('Number of actions: ', number_actions)

# Initializing the hyperparameters

learning_rate = 5e-4
minibatch_size = 64
discount_factor = 0.99

# Preprocessing the frames

try:
    from PIL import Image
    from torchvision import transforms
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("PIL not available, using numpy preprocessing")

def preprocess_frame(frame):
    if PIL_AVAILABLE:
        frame = Image.fromarray(frame)
        preprocess = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
        return preprocess(frame).unsqueeze(0)
    else:
        # Keep RGB channels for CNN
        frame = np.transpose(frame, (2, 0, 1))  # HWC to CHW
        frame = np.array([np.resize(frame[i], (128, 128)) for i in range(3)])
        frame = frame / 255.0
        return torch.FloatTensor(frame).unsqueeze(0)

# Implementing the DCQN class

class Agent():

  def __init__(self, action_size, state_shape):
    self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    self.action_size = action_size
    self.state_shape = state_shape
    self.local_qnetwork = Network(action_size, state_shape).to(self.device)
    self.target_qnetwork = Network(action_size, state_shape).to(self.device)
    self.optimizer = optim.Adam(self.local_qnetwork.parameters(), lr = learning_rate)
    self.memory = deque(maxlen = 10000)
    self.is_image = len(state_shape) == 3

  def step(self, state, action, reward, next_state, done):
    if self.is_image:
      state = preprocess_frame(state)
      next_state = preprocess_frame(next_state)
    else:
      state = torch.FloatTensor(state).unsqueeze(0)
      next_state = torch.FloatTensor(next_state).unsqueeze(0)
    
    self.memory.append((state, action, reward, next_state, done))
    if len(self.memory) > minibatch_size:
      experiences = random.sample(self.memory, k = minibatch_size)
      self.learn(experiences, discount_factor)

  def act(self, state, epsilon = 0.):
    if self.is_image:
      state = preprocess_frame(state).to(self.device)
    else:
      state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
    
    self.local_qnetwork.eval()
    with torch.no_grad():
      action_values = self.local_qnetwork(state)
    self.local_qnetwork.train()
    if random.random() > epsilon:
      return np.argmax(action_values.cpu().data.numpy())
    else:
      return random.choice(np.arange(self.action_size))

  def learn(self, experiences, discount_factor):
    states, actions, rewards, next_states, dones = zip(*experiences)
    
    if self.is_image:
      states = torch.cat(states).float().to(self.device)
      next_states = torch.cat(next_states).float().to(self.device)
    else:
      states = torch.cat(states).float().to(self.device)
      next_states = torch.cat(next_states).float().to(self.device)
    
    actions = torch.from_numpy(np.vstack(actions)).long().to(self.device)
    rewards = torch.from_numpy(np.vstack(rewards)).float().to(self.device)
    dones = torch.from_numpy(np.vstack(dones).astype(np.uint8)).float().to(self.device)
    
    next_q_targets = self.target_qnetwork(next_states).detach().max(1)[0].unsqueeze(1)
    q_targets = rewards + discount_factor * next_q_targets * (1 - dones)
    q_expected = self.local_qnetwork(states).gather(1, actions)
    loss = F.mse_loss(q_expected, q_targets)
    self.optimizer.zero_grad()
    loss.backward()
    self.optimizer.step()

# Initializing the DCQN agent

agent = Agent(number_actions, state_shape)

# Training the DCQN agent

number_episodes = 2000
maximum_number_timesteps_per_episode = 10000
epsilon_starting_value  = 1.0
epsilon_ending_value  = 0.01
epsilon_decay_value  = 0.995
epsilon = epsilon_starting_value
scores_on_100_episodes = deque(maxlen = 100)

for episode in range(1, number_episodes + 1):
  state, _ = env.reset()
  score = 0
  for t in range(maximum_number_timesteps_per_episode):
    action = agent.act(state, epsilon)
    next_state, reward, done, _, _ = env.step(action)
    agent.step(state, action, reward, next_state, done)
    state = next_state
    score += reward
    if done:
      break
  scores_on_100_episodes.append(score)
  epsilon = max(epsilon_ending_value, epsilon_decay_value * epsilon)
  print('\rEpisode {}\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)), end = "")
  if episode % 100 == 0:
    print('\rEpisode {}\tAverage Score: {:.2f}'.format(episode, np.mean(scores_on_100_episodes)))
  if np.mean(scores_on_100_episodes) >= 500.0:
    print('\nEnvironment solved in {:d} episodes!\tAverage Score: {:.2f}'.format(episode - 100, np.mean(scores_on_100_episodes)))
    torch.save(agent.local_qnetwork.state_dict(), 'checkpoint.pth')
    break

# Part 3 - Visualizing the results

print("Training completed!")
print(f"Final average score: {np.mean(scores_on_100_episodes):.2f}")

# Optional: Save the trained model
torch.save(agent.local_qnetwork.state_dict(), 'pacman_model.pth')
print("Model saved as 'pacman_model.pth'")