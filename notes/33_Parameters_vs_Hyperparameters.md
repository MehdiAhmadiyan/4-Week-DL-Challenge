# Parameters vs. Hyperparameters

## 1. Parameters vs. Hyperparameters

Training a deep neural network requires organizing both the learned **parameters** and the **hyperparameters** that govern how those parameters are learned.

* **Parameters ($W^{[l]}, b^{[l]}$):** Weights and biases learned by the model during training through gradient descent.
* **Hyperparameters:** Configuration values set before training that determine how the parameters evolve and what final values they reach:
  * Learning rate ($\alpha$)
  * Number of gradient descent iterations
  * Number of hidden layers ($L$)
  * Number of hidden units per layer ($n^{[1]}, n^{[2]}, \dots$)
  * Choice of activation function (e.g., ReLU, tanh, sigmoid)
  * Later topics: momentum, mini-batch size, regularization parameters, etc.

Even though $\alpha$ is technically a "parameter that controls the parameters," calling it and similar settings **hyperparameters** keeps training design clear.

---

## 2. Empirical Nature of Applied Deep Learning

In practice, it is rarely possible to know the optimal hyperparameters in advance for a new dataset or architecture. Applied deep learning therefore follows an iterative empirical loop:

$$\text{Idea} \longrightarrow \text{Code} \longrightarrow \text{Experiment} \longrightarrow \text{Idea}$$

* **Learning-Rate Diagnostics:** Plotting cost $J$ against the number of iterations reveals how to adjust $\alpha$:
  * Too large: $J$ can oscillate or diverge upward.
  * Too small: $J$ drops very slowly.
  * Well-tuned: $J$ decreases rapidly and converges to a low value.

---

## 3. Practical Guidelines Across Domains and Time

* **Transferring Intuition Is Limited:** Heuristics from one domain (vision, speech, NLP, ads, search, recommendations) do not always transfer directly to another, so evaluating a range of values on a validation / cross-validation set remains essential.
* **Optimal Settings Can Drift:** Over long-term projects, changes in data scale, model architecture, or hardware (CPUs/GPUs) can shift which hyperparameters work best—so revisiting hyperparameter choices periodically is worthwhile.
