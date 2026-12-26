# Gradient Checking Implementation Notes

## 1. Practical Rules for Using Grad Check

* **Debug only, never in training:** Computing numerical finite differences across all coordinates of $\theta$ is far too slow for training loops. Use backpropagation for gradient descent and run gradient checking only while debugging.
* **Inspect component-wise mismatches:** If `grad check` fails, compare individual entries of $d\theta_{\text{approx}}$ and $d\theta$. If discrepancies cluster in components corresponding to $db^{[l]}$ or $dW^{[l]}$ for specific layers, that narrows down where the bug lives.
* **Include regularization in both $J$ and $d\theta$:** When L2 regularization is active,

```math
J(\theta) = \frac{1}{m} \sum_{i=1}^{m} \mathcal{L}(\hat{y}^{(i)}, y^{(i)}) + \frac{\lambda}{2m} \sum_{l=1}^{L} \|W^{[l]}\|_F^2
```

  make sure $d\theta$ is the gradient of this full objective $J(\theta)$ with respect to $\theta$.

---

## 2. Dropout and Initialization Subtleties

* **Does not work directly with dropout:** Because random masks drop different subsets of units on each pass, there is no single, easily computed cost function $J$ being differentiated cleanly. Disable dropout (`keep_prob = 1.0`), verify gradient checking, and then re-enable dropout.
* **Check after training, not only at initialization:** Backpropagation bugs can occasionally hide when $W$ and $b$ are near zero. Running a quick check near random initialization—and optionally again after a few training steps once parameters move away from zero—adds extra confidence.
