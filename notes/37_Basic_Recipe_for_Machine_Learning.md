# Basic Recipe for Machine Learning

## 1. Diagnostic Loop (Bias First, Then Variance)

After training an initial neural network, evaluate its errors systematically rather than guessing fixes at random:

1. **Check for High Bias (Training Set Performance):**
   * If training error is too high relative to human/Bayes expectations, try:
     * A **bigger network** (more hidden layers or hidden units)
     * **Training longer** (more iterations or better optimization algorithms)
     * **Neural network architecture search** (an architecture better suited to the problem, though less predictable than scaling capacity)
   * Repeat until bias is reduced to an acceptable level.
2. **Check for High Variance (Dev Set Performance):**
   * Once training fit is solid, inspect the gap between training and dev performance.
   * If variance is high, try:
     * **More data** (most reliable when available)
     * **Regularization** (to curb overfitting)
     * **Neural network architecture search**
   * Repeat until both bias and variance are acceptable.

---

## 2. Why Deep Learning Relaxes the Classical Trade-Off

In older machine learning eras, many levers simultaneously pushed bias down and variance up (or vice versa), forcing a strict **bias-variance trade-off**. In modern deep learning with sufficient data and regularization:

* **Bigger networks** generally reduce bias without necessarily hurting variance, provided you regularize properly (the main cost is compute).
* **More data** generally reduces variance without hurting bias much.
* **Regularization** reduces variance, sometimes with a minor increase in bias if the network is not large enough.

---

## 3. Practical Takeaways

* **Match the fix to the diagnosis:** Adding training data is rarely the best first move when the real bottleneck is high bias.
* **Keep iterating:** Expect to cycle through diagnosis, architecture/hyperparameter adjustments, and validation checks as you build intuition.
