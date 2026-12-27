# Softmax Regression

## 1. Multi-Class Classification Setup

When classifying inputs into $C$ mutually exclusive categories (indexed $0, 1, \dots, C - 1$, such as `other = 0`, `cat = 1`, `dog = 2`, `baby chick = 3`), the output layer has:

```math
n^{[L]} = C
```

Each entry of $\hat{y} = a^{[L]} \in \mathbb{R}^{C \times 1}$ estimates the conditional probability $P(\text{class } i \mid x)$, and all entries sum to $1$.

---

## 2. Softmax Layer Equations and Worked Example

At the final layer $L$:

```math
z^{[L]} = W^{[L]} a^{[L-1]} + b^{[L]}
```

Unlike element-wise activations such as `sigmoid` or `ReLU`, **Softmax** maps a vector $z^{[L]} \in \mathbb{R}^{C \times 1}$ to a vector $a^{[L]} \in \mathbb{R}^{C \times 1}$ via two steps:

1. Element-wise exponentiation: $t = e^{z^{[L]}}$ (so $t_i = e^{z_i^{[L]}}$).
2. Normalization across classes:

```math
a^{[L]} = \frac{t}{\sum_{i=1}^{C} t_i}, \qquad a_i^{[L]} = \frac{e^{z_i^{[L]}}}{\sum_{i=1}^{C} e^{z_i^{[L]}}}
```

### Numerical Example ($C = 4$)

Suppose $z^{[L]} = \begin{bmatrix} 5 \\ 2 \\ -1 \\ 3 \end{bmatrix}$:

* $t \approx \begin{bmatrix} 148.4 \\ 7.4 \\ 0.4 \\ 20.1 \end{bmatrix}$
* $\sum_{j=1}^{4} t_j \approx 176.3$
* $a^{[L]} = \frac{t}{176.3} \approx \begin{bmatrix} 0.842 \\ 0.042 \\ 0.002 \\ 0.114 \end{bmatrix}$

---

## 3. Decision Boundaries

* **Without hidden layers** (direct $x \to z^{[1]} \to \hat{y}$ with Softmax): acts as a multi-class generalization of logistic regression, producing **piecewise linear** decision boundaries between pairs of classes (illustrated for $C = 3, 4, 5, 6$).
* **With hidden layers:** deeper networks compose nonlinear representations before the Softmax output layer, enabling curved and complex multi-class boundaries.
