# Regularization

## 1. Why Regularization Matters

When a neural network has **high variance** (overfitting), collecting more training data is often impractical or expensive. **Regularization** helps curb overfitting by penalizing overly large parameter values so the model learns smoother, simpler functions.

---

## 2. L2 and L1 Regularization in Logistic Regression

For logistic regression with parameters $w \in \mathbb{R}^{n_x}$ and $b \in \mathbb{R}$, the unregularized objective is minimized over $J(w, b)$. Adding **L2 regularization** introduces a regularization parameter $\lambda$ (written as `lambd` in Python exercises because `lambda` is a reserved keyword):

```math
J(w, b) = \frac{1}{m} \sum_{i=1}^{m} \mathcal{L}(\hat{y}^{(i)}, y^{(i)}) + \frac{\lambda}{2m} \|w\|_2^2
```

where the squared Euclidean ($L_2$) norm is:

```math
\|w\|_2^2 = \sum_{j=1}^{n_x} w_j^2 = w^T w
```

### Why Omit $b$?
In practice, regularizing $b$ is usually omitted because $b$ is only a single scalar out of many parameters in $w$, so its effect on overfitting is negligible.

### Comparison with L1 Regularization
* **L2 regularization** (most common in neural networks): Penalizes squared weights and keeps weights small without forcing most of them to exact zeros.
* **L1 regularization** (adds a term proportional to $\sum_{j=1}^{n_x} |w_j|$): Encourages **sparse** weight vectors $w$ (many exact zeros), though in practice it is used less often than L2 for compressing neural networks.

---

## 3. L2 Regularization in Deep Neural Networks (Frobenius Norm)

For an $L$-layer neural network with parameters $W^{[1]}, b^{[1]}, \dots, W^{[L]}, b^{[L]}$, the regularized cost function uses the squared **Frobenius norm** of each weight matrix $W^{[l]} \in \mathbb{R}^{n^{[l]} \times n^{[l-1]}}$:

```math
J(W^{[1]}, b^{[1]}, \dots, W^{[L]}, b^{[L]}) = \frac{1}{m} \sum_{i=1}^{m} \mathcal{L}(\hat{y}^{(i)}, y^{(i)}) + \frac{\lambda}{2m} \sum_{l=1}^{L} \|W^{[l]}\|_F^2
```

where:

```math
\|W^{[l]}\|_F^2 = \sum_{i=1}^{n^{[l-1]}} \sum_{j=1}^{n^{[l]}} (W_{ij}^{[l]})^2
```

*(By linear algebra convention, this sum-of-squares matrix norm is called the Frobenius norm rather than the matrix $L_2$ norm.)*

---

## 4. Gradient Descent and Weight Decay

With L2 regularization included in $J$, the gradient with respect to $W^{[l]}$ adds $\frac{\lambda}{m} W^{[l]}$ to the backpropagation gradient:

```math
dW^{[l]} = (\text{from backprop}) + \frac{\lambda}{m} W^{[l]}
```

Substituting this into the gradient descent update $W^{[l]} := W^{[l]} - \alpha \, dW^{[l]}$ gives:

```math
W^{[l]} := \left(1 - \frac{\alpha \lambda}{m}\right) W^{[l]} - \alpha \, (\text{from backprop})
```

Because $\left(1 - \frac{\alpha \lambda}{m}\right)$ is slightly less than $1$ (for small $\alpha$ and $\lambda \ge 0$), each update shrinks $W^{[l]}$ toward zero—which is why L2 regularization is also known as **weight decay**.
