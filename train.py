import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import imageio
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.renderer import render_craftax_pixels

import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )
    
    def forward(self, x):
        return self.fc(x)


render_image = False

def flatten_obs(obs):
    """
    Recursively flatten Craftax observation (dict, list, tuple, array, scalar) into 1D float32 NumPy array.
    Works correctly with JAX 0-d arrays.
    """
    import numpy as np
    import jax.numpy as jnp

    # Convert JAX arrays to NumPy
    if isinstance(obs, jnp.ndarray):
        obs = np.array(obs)

    if isinstance(obs, dict):
        return np.concatenate([flatten_obs(v) for v in obs.values()])
    elif isinstance(obs, (list, tuple)):
        return np.concatenate([flatten_obs(v) for v in obs])
    elif isinstance(obs, np.ndarray):
        if obs.ndim == 0:
            # scalar 0-dim array
            return np.array([obs.item()], dtype=np.float32)
        else:
            return obs.astype(np.float32).ravel()
    else:
        # scalar
        return np.array([float(obs)], dtype=np.float32)



def run_demo():
    print("Initializing Craftax environment...")
    # Create the environment
    # We'll use the symbolic version for this demo as it returns structured observations
    # You can also use "Craftax-Classic-Pixels-v1" for pixel observations
    env_name = "Craftax-Classic-Symbolic-v1"
    env = make_craftax_env_from_name(env_name, auto_reset=True)
    
    print(f"Environment {env_name} created.")
    
    # Check devices
    print("JAX devices:", jax.devices())
    
    # Initialize RNG
    rng = jax.random.PRNGKey(0)
    rng, rng_reset = jax.random.split(rng)
    
    # Reset the environment
    env_params = env.default_params
    obs, state = env.reset(rng_reset, env_params)
    def get_obs_dim(obs):
        def count_elements(o):
            if isinstance(o, dict):
                return sum(count_elements(v) for v in o.values())
            elif isinstance(o, (list, tuple, np.ndarray, jnp.ndarray)):
                return sum(count_elements(v) for v in o)
            else:
                return 1
        return count_elements(obs)

    # obs_dim = get_obs_dim(obs)

    # print("Observation flattened size:", obs_dim)

    print("Initial observation shape:", obs.shape)
    print("Action space:", env.action_space(env_params).n)
    

    num_steps = 500000
    frames = []
    print("JIT Compilation...")
    # step_fn = jax.jit(env.step)
    
    # JIT compile the render function
    if render_image: 
        render_fn = jax.jit(lambda s: render_craftax_pixels(s, block_pixel_size=16))
    # Run a few steps

    print("Initialize model")

    obs_flat = flatten_obs(obs) 
    obs_dim = obs_flat.shape[0]
    action_dim = env.action_space(env_params).n
    q_net = QNetwork(obs_dim, action_dim)
    # Compute target Q-values using next_obs
    target_net = QNetwork(obs_dim, action_dim)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = optim.Adam(q_net.parameters(), lr=1e-3)
    criterion = nn.MSELoss()


    replay_buffer = deque(maxlen=50000)
    epsilon = 1.0
    epsilon_decay = 0.9995
    epsilon_min = 0.05
    gamma = 0.99  # discount factor
    batch_size = 32  # or 64, depending on memory

    print("\nRunning simulation loop...")

    for i in range(num_steps):
        rng, rng_step = jax.random.split(rng)
    
        obs_tensor = torch.tensor(obs_flat, dtype=torch.float32).unsqueeze(0)



        if random.random() < epsilon:
            action = env.action_space(env_params).sample(rng_step)  # random
            # Convert JAX array to Python int
            if hasattr(action, 'item'):
                action = int(action)
        else:
            with torch.no_grad():
                action = torch.argmax(q_net(obs_tensor)).item()


        # Step the environment
        obs, state, reward, done, info = env.step(rng_step, state, action, env_params)
        


        # Convert JAX outputs to standard Python/NumPy types
        reward = float(reward)
        done = 1.0 if done else 0.0
        obs_np = np.array(obs)                 # JAX -> NumPy
        
        next_obs_flat = flatten_obs(obs_np)    # flatten
        next_obs_tensor = torch.tensor(next_obs_flat, dtype=torch.float32).unsqueeze(0)
        replay_buffer.append((obs_flat, action, reward, next_obs_flat, done))
        obs_flat = next_obs_flat

        # Decay epsilon
        epsilon = max(epsilon_min, epsilon * epsilon_decay)


        if (i + 1) % 10 == 0:
            print(f"Step {i+1}: Action={action}, Reward={reward:.4f}, Done={done}")
        if i % 500 == 0:
            target_net.load_state_dict(q_net.state_dict())
        # Every step or every N steps:
        if len(replay_buffer) >= batch_size:
            batch = random.sample(replay_buffer, batch_size)
            obs_batch, action_batch, reward_batch, next_obs_batch, done_batch = map(np.array, zip(*batch))
            # Convert to tensors and compute Q-loss on the batch
            obs_batch_tensor = torch.tensor(obs_batch, dtype=torch.float32)       # shape [batch_size, obs_dim]
            next_obs_batch_tensor = torch.tensor(next_obs_batch, dtype=torch.float32)
            action_batch_tensor = torch.tensor(action_batch, dtype=torch.long)    # shape [batch_size]
            reward_batch_tensor = torch.tensor(reward_batch, dtype=torch.float32)
            done_batch_tensor = torch.tensor(done_batch, dtype=torch.float32)

            # Compute current Q-values for the taken actions
            q_values_batch = q_net(obs_batch_tensor)                               # shape [batch_size, action_dim]
            q_values_taken = q_values_batch.gather(1, action_batch_tensor.unsqueeze(1)).squeeze(1)


            target_net.eval()
            with torch.no_grad():
                next_q_values_batch = target_net(next_obs_batch_tensor)                # shape [batch_size, action_dim]
                max_next_q_values = next_q_values_batch.max(1)[0]                 # max over actions
                target_q_values = reward_batch_tensor + gamma * max_next_q_values * (1 - done_batch_tensor)

            # Compute loss
            loss = criterion(q_values_taken, target_q_values)

            # Gradient step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Render the current state
        # The render function usually returns an RGB array
        if render_image:
            rgb_array = render_fn(state)
            
            # Convert to numpy and uint8 for imageio
            frame = np.array(rgb_array).astype(np.uint8)
            frames.append(frame)
            
            if i == 0:
                print(f"Render output shape: {rgb_array.shape}")
                # Save the first frame as an image
                plt.imsave("craftax_demo_frame.png", frame)
                print("Saved first frame to 'craftax_demo_frame.png'")

    if render_image:
        print(f"Saving video with {len(frames)} frames...")
        imageio.mimsave('craftax_demo.mp4', frames, fps=10)
        print("Saved video to 'craftax_demo.mp4'")

    torch.save(q_net.state_dict(), "craftax_qnet.pth")
    print("Saved Q-network weights to 'craftax_qnet.pth'")

if __name__ == "__main__":
    run_demo()
