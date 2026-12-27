# The Problem of Local Optima

## 1. Low-Dimensional Intuition vs. High-Dimensional Reality

In low-dimensional plots (such as 2D surfaces over two weights $w_1, w_2$), cost landscapes can look full of many bowls and local minima. Early deep learning intuition worried that gradient descent would easily get trapped in a bad local optimum.

In modern deep learning over high-dimensional parameter spaces (for example, $20{,}000$ parameters), a zero-gradient point requires **all** dimensions to curve upward simultaneously to be a local minimum. The probability of that happening by chance is tiny (intuitively on the order of $2^{-20000}$). Instead, most zero-gradient points in high dimensions are **saddle points**—curving upward in some directions and downward in others.

---

## 2. Plateaus: The Real Speed Bottleneck

Rather than bad local optima, **plateaus** are a more practical obstacle during training:

* A plateau is a region where the gradient is near zero for many iterations.
* Progress slows dramatically until random perturbations or momentum/adaptive scaling move parameters off the flat region.
* Optimizers such as **Momentum**, **RMSprop**, and **Adam** help traverse plateaus faster than plain gradient descent.

---

## 3. Key Takeaways

* Getting stuck in a poor local optimum is uncommon in large neural networks with high-dimensional cost surfaces $J$.
* Saddle points are far more common than local minima among stationary points.
* Plateaus remain a real slowdown, making well-chosen optimizers essential.
