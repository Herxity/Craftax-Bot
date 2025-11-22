import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256,  512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )

    def forward(self, x):
        return self.fc(x)

def flatten_obs_batch(obs):
    """
    Flattens a batch of observations (pytree) into a 2D JAX array (batch_size, flat_dim).
    """
    leaves, _ = jax.tree_util.tree_flatten(obs)
    # Assuming all leaves have the same batch dimension at axis 0
    batch_size = leaves[0].shape[0]
    # Reshape each leaf to (batch_size, -1)
    flat_leaves = [jnp.reshape(l, (batch_size, -1)) for l in leaves]
    return jnp.concatenate(flat_leaves, axis=1)

def flatten_obs_single(obs):
    """
    Flattens a single observation (pytree) into a 1D JAX array.
    """
    leaves, _ = jax.tree_util.tree_flatten(obs)
    flat_leaves = [jnp.reshape(l, (-1,)) for l in leaves]
    return jnp.concatenate(flat_leaves, axis=0)

def run_parallel_training():
    print("Initializing Parallel Craftax environment...")
    env_name = "Craftax-Classic-Symbolic-v1"
    # auto_reset=True is crucial for parallel training to keep envs running
    env = make_craftax_env_from_name(env_name, auto_reset=True)
    
    print(f"Environment {env_name} created.")
    print("JAX devices:", jax.devices())
    
    # Hyperparameters
    num_envs = 64
    num_steps = 20_000_000 # Loop iterations (Total steps = num_steps * num_envs)
    batch_size = 256
    gamma = 0.99
    epsilon_start = 1.0
    epsilon_final = 0.01
    epsilon_anneal_steps = 1_000_000  
    epsilon = epsilon_start
    target_update_freq = 1000 
    replay_buffer_size = 5000000
    learning_starts = 5000 
    
    # Initialize RNG
    rng = jax.random.PRNGKey(0)
    rng, rng_reset = jax.random.split(rng)
    
    # Vectorized Reset
    print(f"Resetting {num_envs} environments...")
    rng_reset_envs = jax.random.split(rng_reset, num_envs)
    env_params = env.default_params
    
    # vmap the reset function
    reset_vmap = jax.vmap(env.reset, in_axes=(0, None))
    obs, state = reset_vmap(rng_reset_envs, env_params)
    
    # Determine dimensions
    # obs is a pytree where leaves have shape (num_envs, ...)
    # We take the first env's obs to calculate dim
    obs_single = jax.tree_util.tree_map(lambda x: x[0], obs)
    obs_flat_single = flatten_obs_single(obs_single)
    obs_dim = obs_flat_single.shape[0]
    action_dim = env.action_space(env_params).n
    
    print(f"Observation dim: {obs_dim}")
    print(f"Action dim: {action_dim}")
    

    # Initialize Networks
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_net = QNetwork(obs_dim, action_dim).to(device)
    target_net = QNetwork(obs_dim, action_dim).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()
    
    optimizer = optim.Adam(q_net.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    replay_buffer = deque(maxlen=replay_buffer_size)
    
    # Vectorized Step
    step_vmap = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    
    print("\nStarting parallel training loop...")
    
    # Flatten initial obs
    obs_flat = flatten_obs_batch(obs) # (num_envs, obs_dim)
    # Convert to numpy for easier handling in replay buffer
    obs_flat_np = np.array(obs_flat)
    
    total_steps = 0
    
    for step in range(num_steps):
        rng, rng_action, rng_step = jax.random.split(rng, 3)
        
        # ----- ACTION SELECTION -----
        # Convert obs to torch once
        obs_tensor = torch.tensor(obs_flat_np, dtype=torch.float32)

        # Compute greedy actions
        with torch.no_grad():
            q_values = q_net(obs_tensor)
            greedy_actions = torch.argmax(q_values, dim=1).numpy()

        # Epsilon mask per-env
        eps_mask = np.random.rand(num_envs) < epsilon
        rnd_actions = np.random.randint(0, action_dim, size=num_envs)

        # Final action choice
        actions_np = np.where(eps_mask, rnd_actions, greedy_actions)
        actions = jnp.array(actions_np)
        # --------------------------------




        # Step environments
        rng_step_envs = jax.random.split(rng_step, num_envs)
        next_obs, next_state, reward, done, info = step_vmap(rng_step_envs, state, actions, env_params)
        
        # Process transitions
        next_obs_flat = flatten_obs_batch(next_obs)
        next_obs_flat_np = np.array(next_obs_flat)
        
        rewards_np = np.array(reward)
        dones_np = np.array(done)
        actions_np = np.array(actions)
        
        # Add to replay buffer
        for i in range(num_envs):
            replay_buffer.append((
                obs_flat_np[i],
                actions_np[i],
                rewards_np[i],
                next_obs_flat_np[i],
                dones_np[i]
            ))
            
        # Update state and obs
        state = next_state
        obs_flat_np = next_obs_flat_np
        
        total_steps += num_envs
        
        # Decay epsilon
        frac = min(1.0, total_steps / epsilon_anneal_steps)
        epsilon = epsilon_start + frac * (epsilon_final - epsilon_start)

        
        # Training Step
        if len(replay_buffer) > learning_starts:
            batch = random.sample(replay_buffer, batch_size)
            b_obs, b_action, b_reward, b_next_obs, b_done = map(np.array, zip(*batch))
            
            b_obs_t = torch.tensor(b_obs, dtype=torch.float32)
            b_action_t = torch.tensor(b_action, dtype=torch.long)
            b_reward_t = torch.tensor(b_reward, dtype=torch.float32)
            b_next_obs_t = torch.tensor(b_next_obs, dtype=torch.float32)
            b_done_t = torch.tensor(b_done, dtype=torch.float32)
            
            # Compute Q values
            q_values = q_net(b_obs_t)
            q_value = q_values.gather(1, b_action_t.unsqueeze(1)).squeeze(1)
            
            # Compute Target Q values
            with torch.no_grad():
                next_q_values = target_net(b_next_obs_t)
                max_next_q_values = next_q_values.max(1)[0]
                target_q_value = b_reward_t + gamma * max_next_q_values * (1 - b_done_t)
            
            loss = criterion(q_value, target_q_value)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if total_steps % target_update_freq == 0:
                target_net.load_state_dict(q_net.state_dict())
                
        if step % 10 == 0:
            avg_reward = np.mean(rewards_np)
            print(f"Step {step}/{num_steps} (Total {total_steps}): Avg Reward={avg_reward:.4f}, Epsilon={epsilon:.3f}")

    # Save model
    torch.save(q_net.state_dict(), "craftax_parallel_qnet.pth")
    print("Saved parallel Q-network weights.")

if __name__ == "__main__":
    run_parallel_training()
