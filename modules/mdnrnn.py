from torch import nn
from torch import Tensor
import torch
from typing import Optional, Tuple


class MDNRNN(nn.Module):
    def __init__(
        self,
        z_dim:int = 32,
        action_dim:int = 3,
        hidden_size: int = 256,
        num_mixtures: int = 5,
    ):
        super().__init__()
        
        self.z_dim = z_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.num_mixtures = num_mixtures
        
        input_size = self.z_dim + self.action_dim
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=self.hidden_size, batch_first=True)
        
        self.pi_head = nn.Linear(in_features=hidden_size, out_features=self.num_mixtures)
        self.mu_head = nn.Linear(in_features=hidden_size, out_features=self.num_mixtures * z_dim)
        self.sigma_head = nn.Linear(in_features=hidden_size, out_features=self.num_mixtures * z_dim)
        
    def forward(self, z: Tensor, action: Tensor, hidden: Optional[Tuple[Tensor, Tensor]] = None):
        x = torch.cat([z, action], dim=-1)
        
        lstm_out, hidden_out = self.lstm(x, hidden)
        
        pi: Tensor = self.pi_head(lstm_out)
        mu: Tensor = self.mu_head(lstm_out)
        sigma: Tensor = self.sigma_head(lstm_out)
        
        sigma = nn.functional.softplus(sigma)
        
        return pi, mu, sigma, hidden_out
    
    @torch.no_grad()
    def sample(
        self,
        z_t: Tensor, # B x D
        a_t: Tensor, # B x A
        hidden: Optional[Tuple[Tensor, Tensor]] = None
    ):
        B, D = z_t.shape
        K = self.num_mixtures
        
        # i step seq for lstm
        z_seq = z_t.unsqueeze(1) # B x 1 x D
        a_seq = a_t.unsqueeze(1) # B x 1 x A
        
        pi_logits, mu_flat, sigma_flat, hidden_next = self.forward(z_seq, a_seq, hidden)
        
        # remove seq_len dim
        pi_logits = pi_logits.squeeze(1) # B x K
        mu = mu_flat.squeeze(1).view(B, K, D) # B x K x D
        sigma = sigma_flat.squeeze(1).view(B, K, D) # B x K x D
        
        # sample
        pi = torch.softmax(pi_logits, dim=-1) # B x K
        k = torch.distributions.Categorical(probs=pi).sample()
        
        # select mu_k, sigma_k
        batch_idx = torch.arange(B, device=z_t.device)
        mu_k = mu[batch_idx, k, :]
        sigma_k = sigma[batch_idx, k, :]
        
        eps = torch.rand_like(mu_k)
        z_next = mu_k + sigma_k * eps
        
        return z_next, hidden_next
        