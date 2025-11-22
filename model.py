import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        # After flattening map (9*11*83 = 8217) + flat features (8268-8217=51)
        self.map_conv = nn.Sequential(
            nn.Conv2d(83, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        map_flat_size = 9*11*64  # 9x11 tiles, 64 channels
        inv_size = 51  # 8268-8217 = 51 features
        self.shared = nn.Sequential(
            nn.Linear(map_flat_size + inv_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(256, action_dim) #Regress to probabilities -> Categorization
        self.value_head = nn.Linear(256, 1) #Infer value -> regression

    def forward(self, obs):

        if not torch.is_tensor(obs):
            obs = torch.tensor(obs, dtype=torch.float32)
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)

        batch_size = obs.shape[0]
        map_obs = obs[:, 0:8217]
        flat_obs = obs[:, 8217:]

        # reshape map for conv
        map_obs = map_obs.view(batch_size, 83, 9, 11)
        map_embedding = self.map_conv(map_obs)

        combined = torch.cat([map_embedding, flat_obs], dim=-1)
        h = self.shared(combined)
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value

