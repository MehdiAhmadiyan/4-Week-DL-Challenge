# Hyperparameters Tuning in Practice: Pandas vs. Caviar

## 1. Re-evaluating Hyperparameters Over Time

Deep learning ideas transfer well across domains (such as NLP, computer vision, speech, ads, and logistics), but **hyperparameter intuitions get stale**:

* Even on the same problem, optimal settings can drift as your algorithm evolves, your data distribution changes, or your compute hardware is upgraded.
* **Best practice:** Periodically re-test and re-evaluate your hyperparameters (e.g., every few months) to verify they are still performing well.

---

## 2. Two Practical Strategies: Panda vs. Caviar

Choosing how to organize hyperparameter search depends mainly on your available computational resources (CPUs/GPUs):

| Strategy | Analogy | Workflow | Best Suited For |
| :--- | :--- | :--- | :--- |
| **Babysitting one model** | **Panda** (raises one baby carefully) | Start training one model on Day 0, monitor the learning curve daily, and gently nudge $\alpha$, momentum, or other settings up or down over days or weeks. Revert to an earlier checkpoint if a change hurts performance. | Huge datasets or very large models with limited compute resources (can only train one or a few models at a time). |
| **Training many models in parallel** | **Caviar** (lays many eggs, keeps the best) | Launch multiple training runs simultaneously with different hyperparameter settings, track their learning curves in parallel, and pick the best-performing configuration at the end. | Scenarios with sufficient CPU/GPU capacity to run many experiments concurrently. |

---

## 3. Practical Takeaway

* Use the **Caviar** approach whenever compute allows, since parallel exploration covers the hyperparameter space far more quickly.
* Use the **Panda** approach when hardware or dataset scale forces single-model training—while still restarting fresh runs periodically if a model plateaus or diverges.
