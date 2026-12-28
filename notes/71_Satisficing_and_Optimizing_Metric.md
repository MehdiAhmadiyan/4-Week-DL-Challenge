# Satisficing and Optimizing Metrics

## 1. Why Weighted Sums Often Fall Short

Sometimes you care about multiple criteria that do not naturally blend into a single formula—for example, combining classification **accuracy** and **running time** into an arbitrary linear sum such as $\text{accuracy} - 0.5 \times \text{running time}$.

A cleaner alternative when you have $N$ metrics is to designate:

* **1 optimizing metric:** The quantity you want to maximize (or minimize) as much as possible.
* **$N - 1$ satisficing metrics:** Threshold constraints that must be met (e.g., $\le \text{threshold}$); once satisfied, further gains matter far less during model selection.

---

## 2. Examples

### Cat Classifier with Latency Constraint

| Classifier | Accuracy (Optimizing) | Running Time (Satisficing: $\le 100\text{ ms}$) |
| :--- | :--- | :--- |
| A | $90\%$ | $80\text{ ms}$ |
| B | $92\%$ | $95\text{ ms}$ |
| C | $95\%$ | $1{,}500\text{ ms}$ |

Classifier C is disqualified by latency, so **Classifier B** wins with the highest accuracy among valid models.

### Wake-Word / Trigger-Word Detection

* **Optimizing metric:** Detection accuracy.
* **Satisficing metric:** At most $1$ false positive every $24$ hours of operation.

---

## 3. Practical Takeaway

Pair your dev set and metric definitions with clear train/dev/test splits so automated or side-by-side comparisons stay fast, objective, and aligned with product requirements.
