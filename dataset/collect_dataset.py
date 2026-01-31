import gymnasium as gym
import numpy as np
from PIL import Image


def collect_rollout(env: gym.Env, frame_step: int):
    observation = env.reset()
    done = False
    frames = []
    frame_idx = 0

    while not done:
        action = env.action_space.sample()
        observation, reward, done, truncated, info = env.step(action)
        frame_idx += 1
        
        if frame_idx%frame_step == 0:
            img = Image.fromarray(observation)
            img = img.resize((64, 64), resample=Image.Resampling.LANCZOS)
            frames.append(np.array(img))
        
    return frames
    
if __name__ == '__main__':
    env = gym.make('CarRacing-v3')
    all_frames = []
    rollouts = 1000
    
    for rollout_idx in range(rollouts):
        frames = collect_rollout(env=env, frame_step=5)
        all_frames.extend(frames)
        print(f"Rollout {rollout_idx+1}/{rollouts} complete, collected {len(frames)} frames. Total: {len(all_frames)}")

    print(f"\nDataset collection complete! Total frames: {len(all_frames)}")
    np.savez_compressed('car_racing_dataset.npz', frames=np.array(all_frames))
    print("Dataset saved!")
