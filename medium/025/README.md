# 25. Single Neuron with Backpropagation

- **Difficulty** — Medium.
- **Category** — Deep Learning.
- **Topics** — PyTorch, Autograd, Sigmoid, MSE, Full-Batch Gradient Descent.
- **Problem** — [Deep-ML 25](https://www.deep-ml.com/problems/25).

## 1. Problem Description

Train a sigmoid neuron from supplied initial weights and bias using mean squared error. Each epoch computes the loss and gradients over all samples, records the loss before the update, and performs one parameter update. Return the weights, bias, and loss history rounded to four decimal places.

## 2. Example

```python
from solution_v1 import train_neuron

result = train_neuron(
    [[1.0, 2.0], [2.0, 1.0], [-1.0, -2.0]],
    [1, 0, 0], [0.1, -0.2], 0.0, 0.1, 2
)
assert result == ([0.1036, -0.1425], -0.0167, [0.3033, 0.2942])
```

## 3. Solution

[PyTorch implementation](solution_v1.py)

Use a custom neural network module containing one linear layer and sigmoid activation. Initialize the parameters explicitly and use autograd with SGD over the entire dataset.

$$
\hat y_i=\sigma(w^Tx_i+b),\qquad L=\frac1m\sum_{i=1}^m(\hat y_i-y_i)^2.
$$

$$
\nabla_w L=\frac2m\sum_{i=1}^m(\hat y_i-y_i)\hat y_i(1-\hat y_i)x_i.
$$

The bias gradient is the same sum without the factor $x_i$. Autograd computes both gradients, and SGD applies one update per epoch.

- **Time** — `O(Tmn)` for $T$ epochs, $m$ samples, and $n$ features.
- **Extra space** — `O(m+n+T)` including loss history, excluding input storage and conversion copies.

## 4. Reflection

I need to pay more attention to object attribute access and data structures in PyTorch. In particular, a custom nn.Module is not necessarily indexable like nn.Sequential; its layers must be accessed using their declared attribute names, such as model.linear_layer.weight. I also need to distinguish nn.Parameter, Tensor, Python lists, and scalar values, and carefully track tensor shapes to avoid unintended broadcasting during loss computation. The distinction between in-place methods such as copy_() and fill_(), as well as parameter extraction using detach(), flatten(), tolist(), and item(), is important for writing reliable PyTorch code.

I can also refer back to this implementation as a reference for manually initializing neural network weights and biases using `torch.no_grad()`, `copy_()`, and `fill_()`.
