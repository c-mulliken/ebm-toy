import torch

from utils import ToyDataset
from models import MLPEnergy

def train(**kwargs):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = kwargs.get('batch_size', 128)
    num_epochs = kwargs.get('num_epochs', 1000)
    lr = kwargs.get('lr', 1e-3)
    langevin_steps = kwargs.get('langevin_steps', 30)
    langevin_step_size = kwargs.get('langevin_step_size', 0.1)
    langevin_noise_scale = kwargs.get('langevin_noise_scale', 0.01)
    noise_multiplier = kwargs.get('noise_multiplier', 1.0)
    alpha = kwargs.get('alpha', 0.0)
    toy_type = kwargs.get('toy_type', 'gmm')
    save_path = kwargs.get('save_path', 'plots/learned_density.png')
    model_path = kwargs.get('model_path', None)

    model = MLPEnergy(input_dim=2, hidden_dim=128, n_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dataset = ToyDataset(toy_type=toy_type)

    model.train()
    losses = []
    for epoch in range(num_epochs):
        batch = dataset.sample_toy_data(batch_size)
        batch = batch.reshape(batch.shape[0], -1)
        batch = torch.tensor(batch, dtype=torch.float32).to(device)

        # langevin sampling
        z = torch.randn(batch.shape[0], 2).to(device)
        z.requires_grad = True
        for _ in range(langevin_steps):
            energy = model(z)
            grad = torch.autograd.grad(energy.sum(), z)[0]
            z.data -= 0.5 * langevin_step_size * grad + noise_multiplier * langevin_noise_scale * torch.randn_like(z)
        
        # compute energies
        pos_energy = model(batch)
        neg_energy = model(z.detach())
        cd_loss = (pos_energy.mean() - neg_energy.mean())
        reg_loss = alpha * (pos_energy ** 2 + neg_energy ** 2).mean()
        loss = cd_loss + reg_loss
        losses.append(loss.item())
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f'[Epoch {epoch}/{num_epochs}] Loss: {loss.item():.4f} CD Loss: {cd_loss.item():.4f} Reg Loss: {reg_loss.item():.4f}')

    # Save visualization
    dataset.plot_toy_density(plot_truth=True, f=model, save_path=save_path)

    # Save model if path provided
    if model_path is not None:
        torch.save(model.state_dict(), model_path)

    # Return metrics for grid search
    return {
        'final_loss': losses[-1],
        'mean_loss': sum(losses) / len(losses),
        'min_loss': min(losses),
        'losses': losses
    }

if __name__ == '__main__':
    kwargs = {
        'batch_size': 128,
        'num_epochs': 1000,
        'lr': 1e-3,
        'langevin_steps': 60,
        'langevin_step_size': 0.01,
        'langevin_noise_scale': 0.005,
        'noise_multiplier': 0.1,
        'alpha': 1.0,
        'toy_type': 'gmm'
    }
    train(**kwargs)

