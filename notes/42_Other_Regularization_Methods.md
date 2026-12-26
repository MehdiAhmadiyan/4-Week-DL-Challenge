# Other Regularization Methods

## 1. Data Augmentation

When collecting extra independent training examples is expensive or impossible, **data augmentation** synthesizes additional training examples by applying label-preserving transformations to existing data—acting as an inexpensive form of regularization against overfitting.

### Examples
* **Cat classification:** Horizontal flipping (doubling examples, though avoiding vertical flips when upside-down cats are unnatural), random crops, rotations, and zooming.
* **Optical character recognition (OCR):** Subtle rotations, translations, and distortions of digits (such as variations of `4`) while keeping the class label intact.

Augmented samples are somewhat redundant compared to brand-new independent data, so their information gain is smaller—but they still reduce variance substantially.

---

## 2. Early Stopping

**Early stopping** monitors training error (or cost $J$) and dev set error across gradient descent iterations, then stops training near the point where dev error reaches its minimum before overfitting worsens.

### Why It Works
* Near initialization (few iterations), weights $W$ are relatively small.
* As training continues, $W$ grows larger and can fit noise.
* Stopping partway through leaves $W$ at an intermediate norm—similar in effect to L2 regularization.

---

## 3. Trade-Offs and Orthogonalization

A useful mental model for ML engineering (**orthogonalization**) separates tasks cleanly:
1. **Optimize the cost function $J$** (e.g., gradient descent, momentum, RMSprop, Adam).
2. **Prevent overfitting / reduce variance** (e.g., L2 regularization, data augmentation).

### Early Stopping vs. L2 Regularization
* **Early stopping downside:** It **couples** optimization and regularization—stopping early cuts off optimization of $J(W, b)$ before convergence.
* **Early stopping upside:** A single training run implicitly sweeps through small, medium, and large weight norms without tuning many values of $\lambda$.
* **L2 regularization alternative:** Lets you train longer to optimize $J$ while controlling overfitting separately, at the cost of searching over candidate $\lambda$ values.
