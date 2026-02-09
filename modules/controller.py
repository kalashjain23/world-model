from torch import nn, Tensor
import torch


class Controller(nn.Module):
    def __init__(self, z_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(z_dim + hidden_dim, 3)
        
    def forward(self, z_t: Tensor, h_t: Tensor):
        x = torch.cat([z_t, h_t], dim=-1)
        raw = self.fc(x)
        
        steer = torch.tanh(raw[:, 0:1])
        gas = torch.sigmoid(raw[:, 1:2])
        brake = torch.sigmoid(raw[:, 2:3])
        
        action = torch.cat([steer, gas, brake], dim=-1)
        return action
        