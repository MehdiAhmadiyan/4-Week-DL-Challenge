# Hyperparameter Tuning Process

## 1. Prioritizing Hyperparameters

Training deep neural networks involves many hyperparameters, but they do not all carry the same impact:

* **Highest priority:** Learning rate $\alpha$ (usually the first hyperparameter to tune).
* **Second tier:** Momentum $\beta$ (often starting around $0.9$), mini-batch size, and number of hidden units.
* **Third tier:** Number of layers and learning rate decay.
* **Adam defaults:** $\beta_1 = 0.9$, $\beta_2 = 0.999$, and $\varepsilon = 10^{-8}$ work well out of the box and are rarely tuned first.

---

## 2. Random Sampling vs. Grid Search

Grid search wastes budget when one hyperparameter matters far more than another (for example, $\alpha$ versus $\varepsilon$ in Adam): a $5 \times 5$ grid evaluates only $5$ distinct values of $\alpha$.

**Random sampling** over the same number of trials explores many more distinct values along every axis—including whichever hyperparameters turn out to be most influential—and generalizes naturally to higher dimensions (squares, cubes, and beyond).

---

## 3. Coarse-to-Fine Search

A practical workflow combines broad exploration with targeted refinement:

1. **Coarse search:** Sample points randomly across the full hyperparameter region.
2. **Zoom in:** Identify the sub-region where the best models cluster.
3. **Fine search:** Sample more densely (often randomly) inside that smaller region, then select the configuration that performs best on the target metric (e.g., dev set or training objective).
