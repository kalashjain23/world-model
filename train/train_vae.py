import torch
from torch import Tensor
from torch.utils.data import DataLoader
from modules.vae import VAE
from dataset.car_racing_dataset import CarRacingDataset


dataset = CarRacingDataset('car_racing_dataset.npz')
dataloader = DataLoader(
    dataset,
    batch_size=32, 
    shuffle=True,
    num_workers=0,
)

def loss_func(
    input: Tensor,
    reconstruction: Tensor,
    mean: Tensor,
    log_variance: Tensor,
    beta: float = 1.0
):
    reconstruction_loss = torch.mean((input - reconstruction)**2) # mse
    kl_loss = torch.mean(torch.sum(-0.5 * (1 + log_variance - (mean**2) - torch.exp(log_variance)), dim=1))
    
    total_loss = reconstruction_loss + beta * kl_loss
    return total_loss, reconstruction_loss, kl_loss

def train(
    epochs: int,
    dataloader,
    optimizer: torch.optim.Optimizer,
    model: torch.nn.Module,
    device: str = 'cpu'
):
    for epoch in range(epochs):
        epoch_loss = 0
        
        for batch_idx, batch in enumerate(dataloader):
            images = batch
            images = images.to(device)
            
            # clear the gradients
            optimizer.zero_grad()
            
            # forward pass
            mean, log_variance, z, reconstruction = model.forward(images)
            
            # calculate loss
            loss, reconstruction_loss, kl_loss = loss_func(images, reconstruction, mean, log_variance, beta=0.01)
            
            # backward pass
            loss.backward()
            
            # update weights
            optimizer.step()
            
            epoch_loss += loss.item()
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Batch [{batch_idx}/{len(dataloader)}], "
                  f"Loss: {loss.item():.4f}, Recon: {reconstruction_loss.item():.4f}, "
                  f"KL: {kl_loss.item():.4f}")
                
        # Calculate average losses for this epoch
        avg_loss = epoch_loss / len(dataloader)
        
        print(f"Epoch {epoch+1} Average Loss: {avg_loss}")
            

if __name__ == '__main__':
    model = VAE()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    train(
        epochs=1,
        dataloader=dataloader,
        optimizer=optimizer,
        model=model,
        device=device
    )
    
    torch.save(model.state_dict(), 'vae_model.pth')