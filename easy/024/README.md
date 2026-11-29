# 24. Single Neuron

- **Difficulty** — Easy.
- **Category** — Deep Learning.
- **Topics** — PyTorch, Sigmoid, Mean Squared Error.
- **Problem** — [Deep-ML 24](https://www.deep-ml.com/problems/24).

## 1. Problem Description

Given feature vectors, binary labels, weights, and a bias, compute the sigmoid probability for each sample and the mean squared error (MSE) across the batch. Return the probabilities as a Python list and the MSE as a float, both rounded to four decimal places.

## 2. Example

```python
from solution_v1 import single_neuron_model

features = [[0.5, 1.0], [-1.5, -2.0], [2.0, 1.5]]
labels = [0, 1, 0]
weights = [0.7, -0.4]
bias = -0.1

assert single_neuron_model(features, labels, weights, bias) == (
    [0.4626, 0.4134, 0.6682], 0.3349
)
```

The linear layer produces logits of `-0.15`, `-0.35`, and `0.7`. Applying sigmoid gives the three probabilities. Compute MSE from the full-precision probabilities before rounding the returned values.

## 3. Solution

[PyTorch implementation](solution_v1.py)

For `m` samples and `n` features, `nn.Linear(n, 1)` applies the weight tensor of shape `(1, n)` and adds the bias. The layer takes features of shape `(m, n)` and returns logits of shape `(m, 1)`. Sigmoid preserves that shape. Reshape the labels to `(m, 1)` so MSE compares each sample with its own label.

- **Time** — `O(mn)`.
- **Extra space** — `O(m + n)`, excluding input conversion copies.

## 4. Reflection

I need to remember to convert the weight list to a Tensor and reshape it to `(1, n)` before copying it into `nn.Linear`. I also need to keep track of tensor shapes and Python data types. Matching the label and prediction shapes at `(m, 1)` prevents unintended broadcasting in MSE. At the end, `flatten().tolist()` returns the probabilities as a flat Python list, and `item()` extracts the scalar loss as a Python float.
