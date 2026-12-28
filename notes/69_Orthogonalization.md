# Orthogonalization

## 1. Intuition: Independent Control Knobs

**Orthogonalization** means designing controls so each knob affects primarily one dimension of behavior rather than mixing unrelated effects.

* **Analog TV tuning:** Separate controls for height, width, trapezoid correction, horizontal shift, and rotation are far easier to center than a single knob that mixes all of them at once.
* **Driving a car:** Steering angle and speed (acceleration/braking) are much easier to manage independently than coupled controls that simultaneously alter both angle and speed.

---

## 2. Chain of Assumptions and Diagnostic Knobs

A supervised learning system generally needs to satisfy four linked goals in order, each with a targeted set of knobs:

| Stage | Diagnostic Question | Primary Knobs to Adjust |
| :--- | :--- | :--- |
| **1. Training set** | Does the model fit the training set well (e.g., near human-level performance)? | Bigger network, Adam or better optimizer, architecture/activation changes |
| **2. Dev set** | Does it generalize from training to the dev set? | Regularization ($L_2$, dropout), more training data |
| **3. Test set** | Does it generalize from the dev set to the test set? | Larger dev set (to avoid overfitting/overtuning to the dev set) |
| **4. Real world** | Does strong test performance match real-world user satisfaction? | Change the dev/test distribution or the cost function |

---

## 3. Why Early Stopping Is Less Orthogonal

**Early stopping** stops training before convergence to help dev-set generalization, which simultaneously couples two goals: it reduces how well the model fits the training set while also acting as a form of regularization. Separate knobs—such as training capacity for fitting and explicit regularization/data for generalization—are often easier to reason about independently.
