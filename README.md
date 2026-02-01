# Deep Convolutional Q-Learning for Pac-Man

This project implements Deep Convolutional Q-Learning for playing Pac-Man using Gymnasium environments.

## Dependencies

Install the required packages:

```bash
# Install Gymnasium with Atari support
pip install gymnasium[accept-rom-license,atari]

# Install Box2D support
pip install gymnasium[box2d]

# Install SWIG (required for Box2D)
apt-get update && apt-get install -y swig
```

## Required Packages

- `gymnasium` - OpenAI Gym environments
- `gymnasium[atari]` - Atari game environments including Pac-Man
- `gymnasium[box2d]` - Box2D physics environments
- `autorom[accept-rom-license]` - Atari ROM management
- `ale-py` - Arcade Learning Environment
- `swig` - Simplified Wrapper and Interface Generator (for Box2D compilation)

## Pac-Man Environment

This environment is part of the Atari environments.

**Make:**
```python
gymnasium.make("ALE/Pacman-v5")
```

**Action Space:** Discrete(5)  
**Observation Space:** Box(0, 255, (250, 160, 3), uint8)

### Description
A classic arcade game. Move Pac Man around a maze collecting food and avoiding ghosts- unless you eat a Power Pellet, then you can eat the ghosts too!

### Actions
Pac-Man has the action space of Discrete(5):

| Value | Meaning |
|-------|--------|
| 0     | NOOP   |
| 1     | UP     |
| 2     | RIGHT  |
| 3     | LEFT   |
| 4     | DOWN   |

### Observations
Atari environments have three possible observation types:
- `obs_type="rgb"` → observation_space=Box(0, 255, (210, 160, 3), np.uint8)
- `obs_type="ram"` → observation_space=Box(0, 255, (128,), np.uint8)
- `obs_type="grayscale"` → Box(0, 255, (210, 160), np.uint8)

### Variants

| Env-id | obs_type | frameskip | repeat_action_probability |
|--------|----------|-----------|---------------------------|
| MsPacman-v0 | rgb | (2, 5) | 0.25 |
| MsPacmanNoFrameskip-v0 | rgb | 1 | 0.25 |
| MsPacman-v4 | rgb | (2, 5) | 0.00 |
| MsPacmanNoFrameskip-v4 | rgb | 1 | 0.00 |
| ALE/MsPacman-v5 | rgb | 4 | 0.25 |
| ALE/Pacman-v5 | rgb | 4 | 0.25 |

### Difficulty and Modes
- **Available Modes:** [0, ..., 7] (Default: 0)
- **Available Difficulties:** [0, 1] (Default: 0)

### Version History
- **v5:** Stickiness was added back and stochastic frame-skipping was removed. The environments are now in the "ALE" namespace.
- **v4:** Stickiness of actions was removed
- **v0:** Initial versions release