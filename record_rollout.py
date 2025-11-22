import torch
import torch.nn as nn
import numpy as np
import imageio
import jax
import jax.numpy as jnp

from PIL import Image, ImageDraw, ImageFont

from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax.renderer import render_craftax_pixels
from model import ActorCritic
from tqdm import tqdm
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
def annotate_frame(frame, action_id, step):
    text = f"Step: {step}   Action: {ACTION_MEANINGS.get(action_id, 'UNKNOWN')}"
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)

    # Default bitmap font (always available)
    draw.rectangle([(0, 0), (350, 22)], fill=(0, 0, 0, 180))
    draw.text((5, 2), text, fill=(255, 255, 255))

    return np.array(img)

# --- MAIN ROLLOUT FUNCTION ---
def record_rollout(
    model_path="craftax.pth",
    output_video="craftax_rollout.mp4",
    max_steps=2000,
):
    env_name = "Craftax-Symbolic-v1"
    env = make_craftax_env_from_name(env_name, auto_reset=False)

    # Reset env
    rng = jax.random.PRNGKey(0)
    obs, state = env.reset(rng, env.default_params)
    # print(obs)
    # Get obs dimension + action dimension
    obs_flat = (obs)
    obs_dim = obs_flat.shape[0]
    action_dim = env.action_space(env.default_params).n

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic(obs_dim, action_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Prepare video writer
    writer = imageio.get_writer(output_video, fps=15)

    # Rollout loop
    for step in tqdm(range(max_steps)):

        # Convert obs → network
        obs_np = np.array(obs_flat)
        obs_tensor = torch.tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            logits, _ = model(obs_tensor)        # ignore value if only choosing action
            action_tensor = torch.argmax(logits, dim=1)  # batch of actions
            action = action_tensor.item()        # only if batch_size==1

        frame = render_craftax_pixels(state, block_pixel_size=16)
        frame = np.array(frame).astype(np.uint8)
        frame = annotate_frame(frame, action, step)
        writer.append_data(frame)
        # Step env
        rng, rng_step = jax.random.split(rng)
        obs, state, reward, done, info = env.step(rng_step, state, action, env.default_params)
        # print(info)
        obs_flat = (obs)

        if done:
            # Render final screen
            frame = render_craftax_pixels(state, block_pixel_size=16)
            frame = np.array(frame).astype(np.uint8)
            writer.append_data(frame)
            break

    writer.close()
    print(f"Saved video: {output_video}")


if __name__ == "__main__":
    record_rollout()
