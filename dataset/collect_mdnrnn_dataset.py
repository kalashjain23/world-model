import gymnasium as gym
import numpy as np
from PIL import Image
from modules.vae import VAE
import torch


@torch.no_grad()
def collect_rollout(env: gym.Env, model: torch.nn.Module):
    observation, info = env.reset()
    
    img = Image.fromarray(observation)
    img = img.resize((64, 64), resample=Image.Resampling.LANCZOS)
    img = np.array(img)
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    _, _, prev_obs_z, _ = model.forward(tensor)
    
    prev_obs_z = prev_obs_z.squeeze(0).cpu().numpy()
        
    done = False
    z_t_list = []
    actions_list = []
    z_next_list = []

    while not done:
        action = env.action_space.sample()
        observation, reward, done, truncated, info = env.step(action)
        
        img = Image.fromarray(observation)
        img = img.resize((64, 64), resample=Image.Resampling.LANCZOS)
        img = np.array(img)
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        _, _, z, _ = model.forward(tensor)

        z = z.squeeze(0).cpu().numpy()
                
        z_t_list.append(prev_obs_z)
        actions_list.append(action)
        z_next_list.append(z)
        
        prev_obs_z = z
    
    episode_data = {
        'z_t': np.array(z_t_list),
        'actions': np.array(actions_list),
        'z_next': np.array(z_next_list)
    }
        
    return episode_data
    
if __name__ == '__main__':
    env = gym.make('CarRacing-v3')
    episodes = []
    rollouts = 1000
    
    model = VAE()
    model.load_state_dict(torch.load('vae_model.pth'))
    model.eval()
    
    for rollout_idx in range(rollouts):
        episode = collect_rollout(env=env, model=model)
        episodes.append(episode)
        print(f"Rollout {rollout_idx+1}/{rollouts} complete, collected {len(episode['z_t'])} transitions.")

    print(f"\nDataset collection complete! Total pairs: {len(episodes)}")
    np.savez_compressed('mdnrnn_dataset.npz', episodes=episodes)
    print("Dataset saved!")
