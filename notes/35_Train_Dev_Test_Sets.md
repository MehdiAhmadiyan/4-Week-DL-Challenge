# Train / Dev / Test Sets

## 1. Applied ML Is an Iterative Process

Building an effective deep neural network requires making many design choices—such as the number of layers ($L$), number of hidden units per layer ($n^{[l]}$), learning rate ($\alpha$), and activation functions. Because optimal settings rarely transfer cleanly across domains (NLP, vision, speech, ads, search, security, logistics) or hardware setups, applied machine learning operates as a tight empirical loop:

$$\text{Idea} \longrightarrow \text{Code} \longrightarrow \text{Experiment} \longrightarrow \text{Idea}$$

How well your dataset splits are structured directly determines how fast you can iterate and diagnose bias or variance.

---

## 2. Roles of Train, Dev, and Test Sets

* **Training set:** Used to fit model parameters ($W^{[l]}, b^{[l]}$) via gradient descent.
* **Dev set (hold-out cross-validation / development set):** Used to compare architectures, hyperparameters, and ideas and pick the best-performing model.
* **Test set:** Reserved for a final, unbiased performance estimate of the single selected model. Do **not** tune hyperparameters on the test set.

---

## 3. Split Ratios: Traditional vs. Big Data

| Dataset Scale | Typical Split | Notes |
| :--- | :--- | :--- |
| **Smaller datasets** (e.g., 100 to 10,000 examples) | 70/30 (train/test) or 60/20/20 (train/dev/test) | Traditional rules of thumb when total data is limited. |
| **Large datasets** (e.g., 1,000,000 examples) | 98% / 1% / 1% (e.g., 10,000 dev, 10,000 test) | Dev and test only need to be large enough to rank models and estimate final accuracy reliably. |
| **Very large datasets** (> 1M examples) | e.g., 99.5% / 0.25% / 0.25% or 99.5% / 0.4% / 0.1% | Even smaller fractions remain sufficient in absolute count. |

---

## 4. Mismatched Distributions & Missing Test Sets

* **Same dev and test distribution:** When training data comes from a different source than real-world usage (for example, web-crawled cat photos for training vs. blurry user-uploaded app photos for evaluation), **make sure the dev and test sets come from the same distribution** so your model selection targets the actual deployment distribution.
* **When no test set is needed:** If you do not need an unbiased final performance estimate, having only a train set and a dev set can be acceptable—though people often mislabel that dev set as a "test set," risking overfitting to it during iteration.
