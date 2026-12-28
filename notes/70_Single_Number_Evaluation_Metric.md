# Using a Single Number Evaluation Metric

## 1. Why One Metric Accelerates Iteration

Applied machine learning relies on a tight **Idea → Code → Experiment** loop. When you compare multiple models or hyperparameter settings, tracking several metrics at once makes decisions slow and ambiguous.

A well-defined **dev set** paired with a **single real-number evaluation metric** gives an immediate signal of whether a change improves or hurts the system.

---

## 2. Precision, Recall, and F1 Score

For a binary classifier (such as cat detection):

* **Precision ($P$):** Among examples predicted as positive, what fraction are actually positive?
* **Recall ($R$):** Among actual positive examples, what fraction are correctly detected?

Because $P$ and $R$ often trade off—for example, Classifier A ($P = 95\%, R = 90\%$) vs. Classifier B ($P = 98\%, R = 85\%$)—combining them into the **F1 score** (harmonic mean) provides a single ranking number:

```math
F_1 = \frac{2}{\frac{1}{P} + \frac{1}{R}}
```

In the example above, Classifier A achieves $F_1 = 92.4\%$ versus Classifier B's $91.0\%$, making A the clearer baseline to iterate from.

---

## 3. Aggregating Across Subgroups or Regions

When monitoring regional error rates (e.g., US, China, India, and Other), keep the per-region breakdown for diagnostics, but compute an **average error** as the single selection metric when comparing candidates (for instance, Algorithm C at $3.5\%$ average error across the table of algorithms A–F).
