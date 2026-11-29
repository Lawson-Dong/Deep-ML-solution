import torch
import torch.nn as nn


def single_neuron_model(
    features: list[list[float]],
    labels: list[int],
    weights: list[float],
    bias: float,
) -> tuple[list[float], float]:
    """Return sigmoid probabilities and their MSE, rounded to four decimal places."""
    features = torch.as_tensor(features, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32).reshape(-1, 1)
    weights = torch.as_tensor(weights, dtype=torch.float32).reshape(1, -1)

    class SingleNeuron(nn.Module):
        def __init__(self, in_features: int):
            super().__init__()
            self.linear_layer = nn.Linear(in_features, 1)
            self.sigmoid_layer = nn.Sigmoid()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.sigmoid_layer(self.linear_layer(x))

    model = SingleNeuron(features.shape[1])

    with torch.no_grad():
        model.linear_layer.weight.copy_(weights)
        model.linear_layer.bias.fill_(bias)
        predictions = model(features)
        loss = nn.MSELoss()(predictions, labels)

    probabilities = [round(value, 4) for value in predictions.flatten().tolist()]
    return probabilities, round(loss.item(), 4)
