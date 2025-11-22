import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.renderer import render_craftax_pixels
import torch
import torch.nn as nn
from train import QNetwork, flatten_obs

# --- Environment setup ---
env_name = "Craftax-Classic-Symbolic-v1"
env = make_craftax_env_from_name(env_name, auto_reset=True)
rng = jax.random.PRNGKey(42)
rng, rng_reset = jax.random.split(rng)
env_params = env.default_params
obs, state = env.reset(rng_reset, env_params)

# Use flatten_obs to get correct dimension
obs_flat = flatten_obs(obs)
obs_dim = obs_flat.shape[0]
action_dim = env.action_space(env_params).n

print(f"Observation dim: {obs_dim}, Action dim: {action_dim}")

# --- Load trained Q-network ---
q_net = QNetwork(obs_dim, action_dim)
try:
    q_net.load_state_dict(torch.load("craftax_qnet.pth"))
    print("Loaded weights from craftax_qnet.pth")
except FileNotFoundError:
    print("Warning: craftax_qnet.pth not found. Using random weights.")

q_net.eval()  # inference mode

num_steps = 1000
step_fn = jax.jit(env.step)

total_reward = 0.0
episode_rewards = []

print("Starting test run...")

for i in range(num_steps):
    rng, rng_step = jax.random.split(rng)
    
    obs_flat = flatten_obs(obs)
    obs_tensor = torch.tensor(obs_flat, dtype=torch.float32).unsqueeze(0)

    # Select action greedily (no epsilon)
    with torch.no_grad():
        action = torch.argmax(q_net(obs_tensor)).item()

    obs, state, reward, done, info = step_fn(rng_step, state, action, env_params)
    
    # Convert JAX types
    reward = float(reward)
    done = bool(done)
    
    total_reward += reward

    if done:
        print(f"Episode finished at step {i+1} with reward {total_reward:.2f}")
        episode_rewards.append(total_reward)
        total_reward = 0.0
        # No manual reset needed with auto_reset=True

print(f"Test run completed! Average reward: {np.mean(episode_rewards) if episode_rewards else 0.0:.2f}")
