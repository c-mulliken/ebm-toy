import torch
import torch.nn as nn

class MLPEnergy(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, n_layers=4):
        super().__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.LeakyReLU())
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LeakyReLU())
        layers.append(nn.Linear(hidden_dim, 1))
        self.main = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.main(x)

class MLPFlow(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, n_layers=4):
        super().__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.LeakyReLU())
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.LeakyReLU())
        layers.append(nn.Linear(hidden_dim, input_dim))
        self.main = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.main(x)

class ExplicitEnergy(nn.Module):
    def __init__(self, implicit_model, inf_type='dot_product'):
        super().__init__()
        self.implicit_model = implicit_model
        self.inf_type = inf_type
    
    def forward(self, x):
        if self.inf_type == 'dot_product':
            energy = torch.einsum('bi,bi->b', x, self.implicit_model(x)).unsqueeze(1)
        elif self.inf_type == 'l2':
            energy = (-0.5) * self.implicit_model(x).norm(dim=1, keepdim=True).pow(2)
        else:
            raise NotImplementedError(f'Inference type {self.inf_type} not implemented')
        return energy
