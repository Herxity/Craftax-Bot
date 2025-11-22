import hashlib
import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from record_rollout import record_rollout
from model import ActorCritic

# def flatten_obs_batch(obs):
#     leaves, _ = jax.tree_util.tree_flatten(obs)
#     batch_size = leaves[0].shape[0]
#     flat_leaves = [jnp.reshape(l, (batch_size, -1)) for l in leaves]
#     return jnp.concatenate(flat_leaves, axis=1)
ACTION_MEANINGS = {
    0: "NOOP",
    1: "LEFT",
    2: "RIGHT",
    3: "UP",
    4: "DOWN",
    5: "DO",
    6: "SLEEP",
    7: "PLACE_STONE",
    8: "PLACE_TABLE",
    9: "PLACE_FURNACE",
    10: "PLACE_PLANT",
    11: "MAKE_WOOD_PICKAXE",
    12: "MAKE_STONE_PICKAXE",
    13: "MAKE_IRON_PICKAXE",
    14: "MAKE_WOOD_SWORD",
    15: "MAKE_STONE_SWORD",
    16: "MAKE_IRON_SWORD",
    17: "REST",
    18: "DESCEND",
    19: "ASCEND",
    20: "MAKE_DIAMOND_PICKAXE",
    21: "MAKE_DIAMOND_SWORD",
    22: "MAKE_IRON_ARMOUR",
    23: "MAKE_DIAMOND_ARMOUR",
    24: "SHOOT_ARROW",
    25: "MAKE_ARROW",
    26: "CAST_FIREBALL",
    27: "CAST_ICEBALL",
    28: "PLACE_TORCH",
    29: "DRINK_POTION_RED",
    30: "DRINK_POTION_GREEN",
    31: "DRINK_POTION_BLUE",
    32: "DRINK_POTION_PINK",
    33: "DRINK_POTION_CYAN",
    34: "DRINK_POTION_YELLOW",
    35: "READ_BOOK",
    36: "ENCHANT_SWORD",
    37: "ENCHANT_ARMOUR",
    38: "MAKE_TORCH",
    39: "LEVEL_UP_DEXTERITY",
    40: "LEVEL_UP_STRENGTH",
    41: "LEVEL_UP_INTELLIGENCE",
    42: "ENCHANT_BOW",
}

def readable_action_summary(action_counts, action_meanings):
    """
    Convert action_counts dict {index:count} into a human-readable sorted list.
    """
    summary = []

    # Build readable entries
    for idx, count in action_counts.items():
        name = action_meanings.get(idx, f"UNKNOWN_{idx}")
        summary.append((idx, name, count))

    # Sort by descending frequency
    summary.sort(key=lambda x: x[2], reverse=True)

    # Build formatted output lines
    lines = []
    for idx, name, count in summary:
        lines.append(f"{idx:2d} | {name:<12} | {count}")

    return "\n".join(lines)

state_counts = {}

HASH_MOD = 2**63 - 1
weights = np.arange(1, 8218, dtype=np.int64)

def fast_hash_map(map_obs_row):
    return int(map_obs_row.dot(weights) % HASH_MOD)

def hash_map_obs(map_obs_row: np.ndarray) -> str:
    # map_obs_row: shape [8217]
    return fast_hash_map(map_obs_row)

def exploration_bonus_for_batch(obs_batch: np.ndarray):
    """
    obs_batch: numpy array shape [B, obs_dim]
    Only the first 8217 elements correspond to the map.
    """
    map_obs_batch = obs_batch[:, :8217]       # extract only the map portion
    batch_size = map_obs_batch.shape[0]

    bonuses = np.zeros(batch_size, dtype=np.float32)
    hashes = []

    # Compute hashes for each env in batch
    for i in range(batch_size):
        h = hash_map_obs(map_obs_batch[i])
        hashes.append(h)

    # Count visits and compute bonuses
    for i, h in enumerate(hashes):
        # Increment visit
        count = state_counts.get(h, 0) + 1
        state_counts[h] = count

        # Novelty bonus (you can change the formula)
        bonus = 3.0 / np.sqrt(count)
        bonuses[i] = bonus

    return bonuses


def run_minimal_ppo():
    # -------------------
    # Environment Setup
    # -------------------
    env_name = "Craftax-Symbolic-v1"
    num_envs = 512            # Keep your parallel envs
    total_steps = 1_000_000  # Training budget
    num_steps = 64       # Rollout length per env per update
    update_epochs = 4         # PPO epochs per update
    minibatches = 16           # Number of minibatches per epoch
    gamma = 0.99              # Discount factor
    lam = 0.95                # GAE lambda
    clip_eps = 0.2            # PPO clip epsilon
    lr = 2.5e-4               # Learning rate
    num_updates = total_steps // (num_envs * num_steps)  # 1_000_000 / (64*128) ≈ 122
    explore_bonus = .1

    
    env = make_craftax_env_from_name(env_name, auto_reset=True)
    env_params = env.default_params
    
    # Reset vectorized envs
    rng = jax.random.PRNGKey(0)
    rng, rng_reset = jax.random.split(rng)
    rng_reset_envs = jax.random.split(rng_reset, num_envs)
    reset_vmap = jax.vmap(env.reset, in_axes=(0, None))
    obs, state = reset_vmap(rng_reset_envs, env_params)
    
    # obs_flat = flatten_obs_batch(obs)
    obs_dim = obs.shape[1]
    action_dim = env.action_space(env_params).n
    
    # -------------------
    # Networks & Optimizer
    # -------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ac_net = ActorCritic(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(ac_net.parameters(), lr=lr)
    
    step_vmap = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))

    # -------------------
    # PPO Training Loop
    # -------------------
    for update in tqdm(range(num_updates)):  # number of updates
        # Rollout storage
        obs_buf, actions_buf, logprobs_buf, rewards_buf, dones_buf, values_buf = [], [], [], [], [], []
        action_counts = {i: 0 for i in range(ac_net.policy_head.out_features)}  # track all actions

        for step in range(num_steps):
            obs_np = np.array(obs)
            obs_tensor = torch.tensor(obs_np, dtype=torch.float32).to(device)

            logits, value = ac_net(obs_tensor) #INFERENCE
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            actions = dist.sample()
            
            logprobs = dist.log_prob(actions).detach().cpu().numpy()
            actions_np = actions.detach().cpu().numpy()
            values_np = value.detach().cpu().numpy()
            # ---------- Count actions ----------
            # supports single or vectorized envs
            tried_move = False
            if actions_np.ndim == 0:  
                action_counts[int(actions_np)] += 1
            else:
                for a in actions_np:
                    action_counts[int(a)] += 1
                    if a in [1,2,3,4]:
                        tried_move = True

             # Step environments
            rng, rng_step = jax.random.split(rng)
            rng_step_envs = jax.random.split(rng_step, num_envs)
            next_obs, next_state, reward, done, info = step_vmap(rng_step_envs, state, jnp.array(actions_np), env_params)
            
            # ---------- Compute reward components ----------
            reward = np.array(reward)


            # 2. NOOP action penalty
            NOOP_INDEX = 0
            NOOP_PENALTY = -0.1
            noop_mask = actions_np == NOOP_INDEX  # boolean mask
            reward[noop_mask] += NOOP_PENALTY

            # Direction indices in obs
            DIR_LEFT = 8248
            DIR_RIGHT = 8249
            DIR_UP = 8250
            DIR_DOWN = 8251

            # 3. Intrinsic exploration bonus (map novelty)
            if tried_move:
                intrinsic = exploration_bonus_for_batch(obs_np)  # shape (num_envs,)
                reward += explore_bonus * intrinsic
                # 1. No-map-change penalty
                map_old = obs_np[:, :8217]
                map_new = next_obs[:, :8217]
                no_change_mask = np.all(map_old == map_new, axis=1)
                MOVE_FAILED = -0.01
                reward += no_change_mask * MOVE_FAILED
            # Store rollout
            obs_buf.append(obs)
            actions_buf.append(actions_np)
            logprobs_buf.append(logprobs)
            rewards_buf.append(reward)
            dones_buf.append(np.array(done))
            values_buf.append(values_np)
            
            obs = next_obs
            state = next_state
        
        print(readable_action_summary(action_counts, ACTION_MEANINGS))

        # obs currently contains the last observation after collection (shape: num_envs, obs_dim)
        with torch.no_grad():
            obs_tensor_last = torch.tensor(np.array(obs), dtype=torch.float32).to(device)
            _, last_values = ac_net(obs_tensor_last)
            last_values = last_values.detach().cpu().numpy()  # shape: (num_envs,)


        # Convert rollout to arrays
        obs_buf = np.array(obs_buf)      # [num_steps, num_envs, obs_dim]
        actions_buf = np.array(actions_buf)
        logprobs_buf = np.array(logprobs_buf)
        rewards_buf = np.array(rewards_buf)
        dones_buf = np.array(dones_buf)
        values_buf = np.array(values_buf)
        
        # -------------------
        # Compute GAE & Returns
        # -------------------
        # rewards_buf: [T, N], values_buf: [T, N], dones_buf: [T, N]
        T, N = rewards_buf.shape
        advantages = np.zeros_like(rewards_buf)
        returns = np.zeros_like(rewards_buf)
        last_gae = np.zeros(N)             # per-env
        next_value = last_values           # per-env bootstrap (shape N,)

        for t in reversed(range(T)):
            mask = 1.0 - dones_buf[t]      # shape (N,)
            delta = rewards_buf[t] + gamma * next_value * mask - values_buf[t]
            last_gae = delta + gamma * lam * mask * last_gae
            advantages[t] = last_gae
            returns[t] = advantages[t] + values_buf[t]
            next_value = values_buf[t]     # shift for next step backwards

        
        # Flatten for minibatch updates
        obs_flat_mb = obs_buf.reshape(-1, obs_dim)
        actions_flat_mb = actions_buf.flatten()
        logprobs_flat_mb = logprobs_buf.flatten()
        returns_flat_mb = returns.flatten()
        advantages_flat_mb = advantages.flatten()
        advantages_flat_mb = (advantages_flat_mb - advantages_flat_mb.mean()) / (advantages_flat_mb.std() + 1e-8)
        
        # -------------------
        # PPO Updates
        # -------------------
        batch_size = obs_flat_mb.shape[0] // minibatches
        for epoch in range(update_epochs):
            for start in range(0, obs_flat_mb.shape[0], batch_size):
                end = start + batch_size
                b_obs = torch.tensor(obs_flat_mb[start:end], dtype=torch.float32).to(device)
                b_actions = torch.tensor(actions_flat_mb[start:end], dtype=torch.long).to(device)
                b_logprobs = torch.tensor(logprobs_flat_mb[start:end], dtype=torch.float32).to(device)
                b_returns = torch.tensor(returns_flat_mb[start:end], dtype=torch.float32).to(device)
                b_advantages = torch.tensor(advantages_flat_mb[start:end], dtype=torch.float32).to(device)
                
                logits, value = ac_net(b_obs)
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                
                logprob_new = dist.log_prob(b_actions)
                ratio = torch.exp(logprob_new - b_logprobs)
                
                # PPO clipped objective
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * b_advantages
                loss_actor = -torch.min(surr1, surr2).mean()
                
                # Value loss
                loss_critic = ((value - b_returns) ** 2).mean()
                
                # Entropy bonus
                loss_entropy = dist.entropy().mean()
                
                loss = loss_actor + 0.5 * loss_critic - 0.05 * loss_entropy
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        print(f"Update {update}: Avg Return={returns.mean():.2f}")
    # Assuming your network is called `policy_net` (actor-critic combined)
    torch.save(ac_net.state_dict(), "craftax.pth")
    print("Saved PPO network to craftax.pth")

if __name__ == "__main__":
    run_minimal_ppo()
    record_rollout()
