# 📉 Gradient Descent for Neural Networks

## 1. Network Architecture, Parameters & Dimensions

Consider a **2-layer neural network** (1 hidden layer and 1 output layer) with:
* $n_x = n^{[0]}$ input features
* $n^{[1]}$ hidden units
* $n^{[2]}$ output units (for binary classification, $n^{[2]} = 1$)

### Parameters & Shapes

| Parameter | Dimension (Shape) | Description |
| :--- | :--- | :--- |
| $W^{[1]}$ | $(n^{[1]}, n^{[0]})$ | Weights for the hidden layer |
| $b^{[1]}$ | $(n^{[1]}, 1)$ | Bias column vector for the hidden layer |
| $W^{[2]}$ | $(n^{[2]}, n^{[1]})$ | Weights for the output layer |
| $b^{[2]}$ | $(n^{[2]}, 1)$ | Bias column vector for the output layer |

---

## 2. Cost Function & Gradient Descent Loop

For binary classification, the overall cost function across $m$ training examples is the average logistic loss:

$$J(W^{[1]}, b^{[1]}, W^{[2]}, b^{[2]}) = \frac{1}{m} \sum_{i=1}^{m} \mathcal{L}(\hat{y}^{(i)}, y^{(i)})$$

where $\hat{y}^{(i)} = a^{[2] (i)}$ is the network's prediction for the $i$-th example.

### Training Algorithm
1. **Initialize Parameters Randomly:** Always initialize weights randomly rather than to all zeros (to avoid symmetry issues, covered in a later section).
2. **Repeat Until Convergence:**
   * **Forward Propagation:** Compute predictions $\hat{y}^{(i)}$ for $i = 1, \dots, m$.
   * **Backpropagation:** Compute the partial derivatives of the cost function with respect to each parameter:
     * $dW^{[1]} = \frac{\partial J}{\partial W^{[1]}}, \quad db^{[1]} = \frac{\partial J}{\partial b^{[1]}}, \quad dW^{[2]} = \frac{\partial J}{\partial W^{[2]}}, \quad db^{[2]} = \frac{\partial J}{\partial b^{[2]}}$
   * **Parameter Updates:** Update each parameter using the learning rate $\alpha$:
     * $W^{[1]} := W^{[1]} - \alpha \, dW^{[1]}$
     * $b^{[1]} := b^{[1]} - \alpha \, db^{[1]}$
     * $W^{[2]} := W^{[2]} - \alpha \, dW^{[2]}$
     * $b^{[2]} := b^{[2]} - \alpha \, db^{[2]}$

---

## 3. Vectorized Forward Propagation (4 Equations)

Stacking all $m$ training examples horizontally into $X$ of shape $(n^{[0]}, m)$ and $Y = [y^{(1)}, y^{(2)}, \dots, y^{(m)}]$ of shape $(1, m)$:

$$Z^{[1]} = W^{[1]} X + b^{[1]}$$

$$A^{[1]} = g^{[1]}(Z^{[1]})$$

$$Z^{[2]} = W^{[2]} A^{[1]} + b^{[2]}$$

$$A^{[2]} = g^{[2]}(Z^{[2]}) = \sigma(Z^{[2]})$$

* $g^{[1]}$ is the non-linear activation function chosen for the hidden layer (e.g., $\tanh$, ReLU, or Leaky ReLU).
* $g^{[2]} = \sigma$ is the sigmoid activation function for binary classification.

---

## 4. Vectorized Backpropagation (6 Equations)

### Output Layer (Layer 2)
These first three equations closely mirror vectorized gradient descent for logistic regression (the sigmoid derivative for binary classification is already baked into $dZ^{[2]}$):

$$dZ^{[2]} = A^{[2]} - Y$$

$$dW^{[2]} = \frac{1}{m} dZ^{[2]} A^{[1]T}$$

$$db^{[2]} = \frac{1}{m} \text{np.sum}(dZ^{[2]}, \text{axis}=1, \text{keepdims}=\text{True})$$

### Hidden Layer (Layer 1)

$$dZ^{[1]} = W^{[2]T} dZ^{[2]} * g^{[1]\prime}(Z^{[1]})$$

$$dW^{[1]} = \frac{1}{m} dZ^{[1]} X^T$$

$$db^{[1]} = \frac{1}{m} \text{np.sum}(dZ^{[1]}, \text{axis}=1, \text{keepdims}=\text{True})$$

---

## 5. Key Implementation Details & Sanity Checks

### Element-Wise Product vs. Matrix Multiplication
In the equation $dZ^{[1]} = W^{[2]T} dZ^{[2]} * g^{[1]\prime}(Z^{[1]})$:
* $W^{[2]T} dZ^{[2]}$ is a standard **matrix multiplication** yielding a matrix of shape $(n^{[1]}, m)$.
* $g^{[1]\prime}(Z^{[1]})$ is the derivative of the hidden layer's activation function evaluated at $Z^{[1]}$, which also has shape $(n^{[1]}, m)$.
* The operator $*$ denotes an **element-wise product** between these two $(n^{[1]}, m)$ matrices.

### Why `axis=1` and `keepdims=True` Are Essential
* **`axis=1`:** Sums **horizontally** across all $m$ columns (training examples) for each unit in the layer.
* **`keepdims=True`:** Prevents NumPy from collapsing the result into a **rank-1 array** of shape `(n,)` (such as `(n1,)` or `(n2,)`). Instead, it guarantees a proper 2D column vector of shape `(n1, 1)` for $db^{[1]}$ and `(n2, 1)` for $db^{[2]}$.
* While this matters less for $db^{[2]}$ when $n^{[2]} = 1$ (since it is just a scalar), it is critical for $db^{[1]}$ to avoid subtle broadcasting bugs.
* **Alternative:** If you omit `keepdims=True`, you can explicitly call `.reshape((n_1, 1))` on the result of `np.sum()`.

### Gradient Dimensions Summary

| Gradient | Shape | Must Match |
| :--- | :--- | :--- |
| $dZ^{[2]}$ | $(n^{[2]}, m)$ | $Z^{[2]}$ |
| $dW^{[2]}$ | $(n^{[2]}, n^{[1]})$ | $W^{[2]}$ |
| $db^{[2]}$ | $(n^{[2]}, 1)$ | $b^{[2]}$ |
| $dZ^{[1]}$ | $(n^{[1]}, m)$ | $Z^{[1]}$ |
| $dW^{[1]}$ | $(n^{[1]}, n^{[0]})$ | $W^{[1]}$ |
| $db^{[1]}$ | $(n^{[1]}, 1)$ | $b^{[1]}$ |

### Python (NumPy) Reference Implementation

```python
# Forward Propagation
Z1 = np.dot(W1, X) + b1
A1 = g1(Z1)                          # e.g., np.tanh(Z1)
Z2 = np.dot(W2, A1) + b2
A2 = sigmoid(Z2)

# Backward Propagation
dZ2 = A2 - Y
dW2 = (1 / m) * np.dot(dZ2, A1.T)
db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

dZ1 = np.dot(W2.T, dZ2) * g1_prime(Z1)   # Element-wise product (*)
dW1 = (1 / m) * np.dot(dZ1, X.T)
db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

# Gradient Descent Updates
W1 = W1 - alpha * dW1
b1 = b1 - alpha * db1
W2 = W2 - alpha * dW2
b2 = b2 - alpha * db2
```
