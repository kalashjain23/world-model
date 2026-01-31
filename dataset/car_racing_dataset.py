from torch.utils.data import Dataset
import torch
import numpy as np


class CarRacingDataset(Dataset):
    def __init__(self, path):
        data = np.load(path)
        self.frames = data['frames']
        
    def __len__(self):
        return len(self.frames)
    
    def __getitem__(self, idx):
        frame = self.frames[idx]
        
        frame = torch.from_numpy(frame).float() / 255.0
        frame = frame.permute(2, 0, 1)
        
        return frame
        