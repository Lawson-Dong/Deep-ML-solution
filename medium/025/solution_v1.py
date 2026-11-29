import torch
import torch.nn as nn


def train_neuron(features: torch.Tensor, labels: torch.Tensor,
                 initial_weights: torch.Tensor, initial_bias: float,
                 learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    features = torch.as_tensor(features, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32).reshape(-1, 1)
    initial_weights = torch.as_tensor(initial_weights, dtype=torch.float32)

    class SingleNeuron(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_layer = nn.Linear(features.shape[1], 1)
            self.sigmoid_layer = nn.Sigmoid()

        def forward(self, x):
            return self.sigmoid_layer(self.linear_layer(x))

    model = SingleNeuron()

    with torch.no_grad():
        model.linear_layer.weight.copy_(initial_weights.reshape(1, -1))
        model.linear_layer.bias.fill_(initial_bias)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    model.train()
    mse_values = []
    for epoch in range(epochs):
        y_pred = model(features)
        loss = loss_fn(y_pred, labels)
        mse_values.append(round(loss.item(), 4))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    weight = model.linear_layer.weight.detach().flatten().tolist()
    weight = [round(w, 4) for w in weight]
    bias = round(model.linear_layer.bias.item(), 4)
    return weight, bias, mse_values
