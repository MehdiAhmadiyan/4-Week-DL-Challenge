# 📉 Derivatives of Activation Functions

## 1. Why Activation Derivatives Matter & Notation

To implement **backpropagation** and **gradient descent** in a neural network, you must compute the slope (derivative) of the activation function used in each layer.

* **Derivative Meaning:** For an activation function $g(z)$, its derivative $\frac{d}{dz} g(z)$ represents the slope of the curve at a specific value of $z$.
* **Shorthand Notation:** In calculus and deep learning notation, the derivative $\frac{d}{dz} g(z)$ is written compactly as $g'(z)$ ("$g$ prime of $z$").
* **Reusing Forward Pass Values:** For both Sigmoid and Tanh, the derivative can be expressed directly in terms of the activation value $a = g(z)$, which is already computed during forward propagation. This makes backpropagation significantly faster.

---

## 2. Sigmoid Activation Function

### Formula & Derivative

$$g(z) = \frac{1}{1 + e^{-z}}$$

$$g'(z) = \frac{d}{dz} g(z) = \frac{1}{1 + e^{-z}}\left(1 - \frac{1}{1 + e^{-z}}\right) = g(z)(1 - g(z))$$

Since $a = g(z)$, this simplifies cleanly for implementation:

$$g'(z) = a(1 - a)$$

### Sanity Checks
* **Very large $z$ (e.g., $z = 10$):** $g(z) \approx 1 \implies g'(z) \approx 1(1 - 1) \approx 0$ (matches the flat right tail of the curve).
* **Very small $z$ (e.g., $z = -10$):** $g(z) \approx 0 \implies g'(z) \approx 0(1 - 0) \approx 0$ (matches the flat left tail of the curve).
* **At $z = 0$:** $g(0) = \frac{1}{2} \implies g'(0) = \frac{1}{2}\left(1 - \frac{1}{2}\right) = \frac{1}{4} = 0.25$ (the maximum slope of the sigmoid function).

---

## 3. Tanh Activation Function

### Formula & Derivative

$$g(z) = \tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$$

$$g'(z) = \frac{d}{dz} g(z) = 1 - (\tanh(z))^2$$

Since $a = g(z) = \tanh(z)$, this simplifies for implementation to:

$$g'(z) = 1 - a^2$$

### Sanity Checks
* **Very large $z$ (e.g., $z = 10$):** $\tanh(z) \approx 1 \implies g'(z) \approx 1 - 1^2 \approx 0$.
* **Very small $z$ (e.g., $z = -10$):** $\tanh(z) \approx -1 \implies g'(z) \approx 1 - (-1)^2 = 1 - 1 \approx 0$.
* **At $z = 0$:** $\tanh(0) = 0 \implies g'(0) = 1 - 0^2 = 1$ (steeper slope at the origin compared to sigmoid's $0.25$).

---

## 4. ReLU (Rectified Linear Unit)

### Formula & Derivative

$$g(z) = \max(0, z)$$

```math
g'(z) = \begin{cases}
0 & \text{if } z < 0 \\
1 & \text{if } z \ge 0
\end{cases}
```

### Handling the Point at Zero
* **Mathematical Rigor:** Strictly speaking, the derivative of ReLU is **undefined** at exactly $z = 0$.
* **Practical Software Implementation:** In floating-point computation, the probability of $z$ equaling exactly $0.000000\dots0$ is virtually zero. Setting $g'(0)$ to either $1$ or $0$ works completely fine in practice.
* **Sub-gradient Note:** In optimization theory, choosing a value like $0$ or $1$ at $z = 0$ makes $g'(z)$ a valid **sub-gradient** of $g(z)$, which guarantees that gradient descent continues to work reliably.

---

## 5. Leaky ReLU

### Formula & Derivative

$$g(z) = \max(0.01z, z)$$

```math
g'(z) = \begin{cases}
0.01 & \text{if } z < 0 \\
1 & \text{if } z \ge 0
\end{cases}
```

### Handling the Point at Zero
* Just like standard ReLU, the derivative is technically undefined at $z = 0$, but assigning $g'(0)$ to either $0.01$ or $1$ in code works without any issues.

---

## 6. Quick Reference Table

| Activation Function | Formula | Derivative | Implementation Form |
| :--- | :--- | :--- | :--- |
| **Sigmoid** | $\frac{1}{1 + e^{-z}}$ | $g(z)(1 - g(z))$ | $a(1 - a)$ |
| **Tanh** | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $1 - (\tanh(z))^2$ | $1 - a^2$ |
| **ReLU** | $\max(0, z)$ | $0$ if $z < 0$, else $1$ | Sub-gradient at $z = 0$ ($0$ or $1$) |
| **Leaky ReLU** | $\max(0.01z, z)$ | $0.01$ if $z < 0$, else $1$ | Sub-gradient at $z = 0$ ($0.01$ or $1$) |
