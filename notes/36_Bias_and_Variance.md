# Bias and Variance

## 1. Visual Intuition: Underfitting, "Just Right", and Overfitting

In a 2D classification problem with features $x_1$ and $x_2$, model complexity shapes the decision boundary:

* **High Bias (Underfitting):** A model that is too simple (such as a linear boundary on curved data) fails to capture the underlying structure of the training set.
* **"Just Right":** A moderately flexible boundary that separates classes cleanly without chasing noise.
* **High Variance (Overfitting):** An overly complex model memorizes noise or isolated examples in the training set and generalizes poorly to unseen data.

In modern deep learning, practitioners talk less about a rigid **bias-variance trade-off** than in classical statistics because increasing model capacity and data can often reduce both when paired with proper regularization and architecture choices.

---

## 2. Diagnosing Bias and Variance via Error Rates

When input dimensions are too high to plot decision boundaries, compare **training set error** and **dev set error**—assuming human-level / optimal (Bayes) error is near $0\%$ and train/dev come from the same distribution:

| Train Error | Dev Error | Diagnosis | Interpretation |
| :--- | :--- | :--- | :--- |
| $1\%$ | $11\%$ | **High variance** | Fits training data well, but generalizes poorly to dev. |
| $15\%$ | $16\%$ | **High bias** | Underfits the training set, even though the train-to-dev gap is small. |
| $15\%$ | $30\%$ | **High bias & high variance** | Fails to fit training data properly and also generalizes poorly. |
| $0.5\%$ | $1\%$ | **Low bias & low variance** | Strong fit and strong generalization. |

### Important Caveat: Bayes / Optimal Error
If the optimal (Bayes) error is high—for example, $15\%$ on very blurry images—a $15\%$ training error is not necessarily high bias. Comparing against Bayes error and verifying same-distribution splits prevents misdiagnosis.

---

## 3. High Bias and High Variance Together

A classifier can suffer from **both** problems at once—for example, a mostly linear boundary that misses a quadratic trend (high bias) while also bending sharply around a couple of mislabeled or noisy outliers (high variance). In high-dimensional problems, regional underfitting and regional overfitting occur naturally.
