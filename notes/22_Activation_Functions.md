# ⚡ Activation Functions & The Need for Non-Linearity

## 1. Generalizing Activation Functions

In forward propagation, instead of always using the sigmoid function, we can apply a more general non-linear activation function $g(z)$ at each layer. Different layers can use different activation functions, denoted with layer superscripts ($g^{[1]}$ for layer 1, $g^{[2]}$ for layer 2):

$$z^{[1]} = W^{[1]} x + b^{[1]}$$

$$a^{[1]} = g^{[1]}(z^{[1]})$$

$$z^{[2]} = W^{[2]} a^{[1]} + b^{[2]}$$

$$a^{[2]} = g^{[2]}(z^{[2]})$$

For example, a 2-layer neural network for binary classification might use $\tanh$ in the hidden layer ($g^{[1]}$) and sigmoid in the output layer ($g^{[2]}$).

---

## 2. Common Activation Functions

| Activation Function | Formula | Output Range | Primary Use Case |
| :--- | :--- | :--- | :--- |
| **Sigmoid** | $a = \frac{1}{1 + e^{-z}}$ | $(0, 1)$ | Output layer for binary classification only |
| **Tanh** | $a = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | Hidden layers (strictly superior to sigmoid) |
| **ReLU** | $a = \max(0, z)$ | $[0, +\infty)$ | Default choice for hidden layers |
| **Leaky ReLU** | $a = \max(0.01z, z)$ | $(-\infty, +\infty)$ | Alternative to ReLU for hidden layers |

### Sigmoid
* **Behavior:** Maps any real input $z$ to a value strictly between $0$ and $1$.
* **When to Use:** Almost **never** use sigmoid in hidden layers. The **only standard exception** is the **output layer of a binary classification problem** ($y \in \{0, 1\}$), where the model must output a probability $0 \le \hat{y} \le 1$.
* **Drawback:** When $z$ is very large or very small, the slope (derivative) becomes very close to $0$, which significantly slows down gradient descent.

### Hyperbolic Tangent (Tanh)
* **Behavior:** Mathematically a shifted and scaled version of the sigmoid function that passes through the origin $(0, 0)$, outputting values between $-1$ and $+1$.
* **Why It Beats Sigmoid in Hidden Layers:** Because outputs lie in $(-1, 1)$, the mean of activations leaving a hidden layer is closer to $0$ (rather than around $0.5$ with sigmoid). This has a centering effect on the data, making learning easier for the subsequent layer.
* **Drawback:** Suffers from the same saturation problem as sigmoid—the slope approaches $0$ when $z$ is very large or very small, slowing down gradient descent.

### ReLU (Rectified Linear Unit)
* **Behavior:** Outputs $0$ when $z < 0$ and outputs $z$ when $z > 0$.
* **Derivative:** The slope is $1$ for $z > 0$ and $0$ for $z < 0$. Technically, the derivative is undefined at $z = 0$, but in floating-point computer implementations, getting $z = 0.000000000000$ is virtually impossible; in practice, assigning the derivative at $z = 0$ to either $0$ or $1$ works fine.
* **Advantage:** Because the slope does not saturate toward $0$ for $z > 0$, networks using ReLU typically learn much faster than those using sigmoid or $\tanh$. Although the slope is $0$ for $z < 0$, enough hidden units usually have $z > 0$ in practice for training to remain fast.
* **Status:** The most widely used **default activation function** for hidden layers.

### Leaky ReLU
* **Behavior:** A variation of ReLU that introduces a small positive slope (such as $0.01$) when $z < 0$ instead of being completely flat at $0$.
* **Advantage:** Eliminates the zero-derivative issue for negative values of $z$. The slope constant ($0.01$) can even be treated as another learnable parameter, though this is rarely done in practice.
* **Practical Note:** Often works as well as or slightly better than standard ReLU, though standard ReLU remains more commonly used.

---

## 3. Rules of Thumb & Practical Guidelines

* **Output Layer (Binary Classification):** Use **Sigmoid** when $y \in \{0, 1\}$.
* **Hidden Layers:** Default to **ReLU**. If you want to experiment further, try **Leaky ReLU** or **Tanh**.
* **Empirical Selection:** Deep learning architectures involve many design choices whose optimal values depend on the specific problem. When unsure which activation function performs best for your application, test multiple options and evaluate them on a **hold-out validation (development) set** to choose the best one.

---

## 4. Why Do Neural Networks Need Non-Linear Activation Functions?

Suppose we remove the non-linear activation function and instead use a **linear (identity) activation function**, where $g(z) = z$. For a 2-layer network, forward propagation becomes:

$$a^{[1]} = z^{[1]} = W^{[1]} x + b^{[1]}$$

$$a^{[2]} = z^{[2]} = W^{[2]} a^{[1]} + b^{[2]}$$

Substituting $a^{[1]}$ into the equation for $a^{[2]}$ yields:

$$a^{[2]} = W^{[2]}(W^{[1]} x + b^{[1]}) + b^{[2]}$$

$$a^{[2]} = (W^{[2]} W^{[1]}) x + (W^{[2]} b^{[1]} + b^{[2]})$$

Defining $W' = W^{[2]} W^{[1]}$ and $b' = W^{[2]} b^{[1]} + b^{[2]}$, this simplifies to:

$$a^{[2]} = W' x + b'$$

### Key Takeaways
* **Composition of Linear Functions Is Linear:** No matter how many hidden layers a network has, using only linear activation functions collapses the entire network into a single linear function of the input $x$. You might as well have **no hidden layers at all**.
* **Linear Hidden Layer + Sigmoid Output:** Even if the output layer uses a sigmoid activation while the hidden layer uses a linear activation, the model is no more expressive than standard **logistic regression** without hidden layers.
* **Necessity of Non-Linearity:** To compute complex, interesting functions and actually benefit from deeper architectures, hidden layers must use non-linear activation functions (such as ReLU, $\tanh$, or Leaky ReLU).

---

## 5. The Exception: When to Use a Linear Activation Function

* **Regression Output Layer:** The main situation where a linear activation function ($g(z) = z$) is appropriate is the **output layer of a regression problem**, where the target $y$ is a continuous real number ($y \in \mathbb{R}$, e.g., predicting housing prices).
* **Hidden Layers Stay Non-Linear:** Even in regression problems, hidden units should **still** use non-linear activations (ReLU, $\tanh$, Leaky ReLU); only the output layer uses a linear activation.
* **Non-Negative Regression Targets:** If the regression target is strictly non-negative (such as housing prices, where $y \ge 0$), using **ReLU** in the output layer is also a valid option to ensure all predictions satisfy $\hat{y} \ge 0$.
* Using a linear activation function inside a hidden layer is extremely rare, occurring only in very specialized scenarios (such as certain compression architectures).
