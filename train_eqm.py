import torch

from utils import ToyDataset
from models import MLPFlow, ExplicitEnergy

def train(**kwargs):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = kwargs.get('batch_size', 128)
    num_epochs = kwargs.get('num_epochs', 1000)
    lr = kwargs.get('lr', 1e-3)
    c_type = kwargs.get('c_type', 'linear')
    toy_type = kwargs.get('toy_type', 'gmm')
    save_path = kwargs.get('save_path', 'plots/learned_density.png')
    model_path = kwargs.get('model_path', None)

    model = MLPFlow(input_dim=2, hidden_dim=256, n_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dataset = ToyDataset(toy_type=toy_type)
    
    if c_type == 'linear':
        def c(t):
            return 1 - t
    elif c_type == 'truncated':
        a = kwargs.get('c_a', 0.8)
        lam = kwargs.get('c_lambda', 4.0)
        def c(t):
            return torch.where(t <= a, lam * torch.ones_like(t), lam * (1 - t) / (1 - a))
    elif c_type == 'piecewise':
        a = kwargs.get('c_a', 0.5)
        b = kwargs.get('c_b', 0.9)
        lam = kwargs.get('c_lambda', 4.0)
        def c(t):
            return torch.where(t <= a, lam * (b - ((b-1)/a) * t) * torch.ones_like(t),
                               (1 - t)/(1 - a) * torch.ones_like(t))
    else:
        raise NotImplementedError(f'c_type {c_type} not implemented')

    model.train()
    losses = []
    for epoch in range(num_epochs):
        batch = dataset.sample_toy_data(batch_size)
        batch = batch.reshape(batch.shape[0], -1)
        batch = torch.tensor(batch, dtype=torch.float32).to(device)

        eps = torch.randn_like(batch).to(device)
        gamma = torch.rand(batch.shape[0], 1).to(device)
        xg = (1 - gamma) * eps + gamma * batch
        target = (eps - batch) * c(gamma)
        loss = (model(xg) - target).pow(2).mean()
        losses.append(loss.item())
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f'[Epoch {epoch}/{num_epochs}] Loss: {loss.item():.4f}')

    # Save visualization
    energy_model = ExplicitEnergy(implicit_model=model, inf_type='dot_product').to(device)
    dataset.plot_toy_density(plot_truth=True, f=energy_model, save_path=save_path)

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
        'batch_size': 256,
        'num_epochs': 4000,
        'lr': 1e-4,
        'c_type': 'truncated',  # Use truncated decay like in the paper
        'c_a': 0.8,
        'c_lambda': 4.0,
        'toy_type': 'gmm',
        'save_path': 'plots/eqm_learned_density.png',
    }
    train(**kwargs)

