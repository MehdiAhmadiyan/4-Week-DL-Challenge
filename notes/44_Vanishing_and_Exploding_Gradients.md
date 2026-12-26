# Vanishing and Exploding Gradients

## 1. Core Problem

In very deep neural networks (for example, $L = 152$), derivatives and activations can grow or shrink **exponentially** with the number of layers $L$:

* **Exploding gradients:** Gradients become huge, making optimization unstable.
* **Vanishing gradients:** Gradients become tiny, slowing or stalling gradient descent.

---

## 2. Linear-Network Intuition

To isolate the effect of depth, consider a deep network with linear activations $g(z) = z$ and zero biases $b^{[l]} = 0$:

```math
\hat{y} = W^{[L]} W^{[L-1]} \cdots W^{[3]} W^{[2]} W^{[1]} x
```

Suppose each hidden weight matrix is a scaled identity matrix:

* **Slightly larger than $I$** (e.g., $W^{[l]} = \begin{bmatrix} 1.5 & 0 \\ 0 & 1.5 \end{bmatrix}$):

```math
\hat{y} \approx W^{[L]} (1.5)^{L-1} x
```

  Activations grow exponentially as $L$ increases (**explosion**).

* **Slightly smaller than $I$** (e.g., $W^{[l]} = \begin{bmatrix} 0.5 & 0 \\ 0 & 0.5 \end{bmatrix}$ or $0.9 I$):

```math
\hat{y} \approx W^{[L]} (0.5)^{L-1} x
```

  Activations decay exponentially toward zero (**vanishing**).

The same multiplicative chaining applies during backpropagation to the gradients $dW^{[l]}$ and $db^{[l]}$.

---

## 3. Practical Takeaway

Careful **random weight initialization** (scaling variance relative to layer width) is a primary partial remedy that substantially reduces vanishing and exploding gradients in deep networks.
