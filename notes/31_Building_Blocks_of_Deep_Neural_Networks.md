# Building Blocks of Deep Neural Networks

## 1. Modular View of Layer $l$

Rather than writing all equations of a deep network as one monolithic block, we structure each layer $l$ around a **forward function** and a **backward function** connected through a **cache**.

### Forward Function (Layer $l$)
* **Inputs:** Previous layer activations $a^{[l-1]}$ (and parameters $W^{[l]}, b^{[l]}$).
* **Computations:**

$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}, \qquad a^{[l]} = g^{[l]}(z^{[l]})$$

* **Outputs:** Current layer activations $a^{[l]}$ and a `cache` containing intermediate values needed for backpropagation (conceptually $z^{[l]}$).

### Backward Function (Layer $l$)
* **Inputs:** Gradient with respect to current activations $da^{[l]}$ and the `cache` from the forward pass (plus $W^{[l]}, b^{[l]}$ as needed).
* **Computations:** Computes $dz^{[l]}$ internally and derives gradients for the layer's parameters and previous layer.
* **Outputs:** $da^{[l-1]}$, $dW^{[l]}$, and $db^{[l]}$.

---

## 2. End-to-End Forward and Backward Pipeline

For an $L$-layer network with input $a^{[0]} = x$ and target $y$:

1. **Forward Sequence (Left to Right):**
   * Layer 1 takes $a^{[0]}$ with $(W^{[1]}, b^{[1]})$ $\rightarrow$ outputs $a^{[1]}$ and caches $z^{[1]}$.
   * Layer 2 takes $a^{[1]}$ with $(W^{[2]}, b^{[2]})$ $\rightarrow$ outputs $a^{[2]}$ and caches $z^{[2]}$.
   * Continues through layer $L$ $\rightarrow$ produces $a^{[L]} = \hat{y}$.
2. **Loss Computation:** Compare $\hat{y} = a^{[L]}$ against $y$ using the loss function $\mathcal{L}(\hat{y}, y)$.
3. **Backward Sequence (Right to Left):**
   * Starts from $da^{[L]}$ and steps backward through layers $L, L-1, \dots, 1$.
   * Each layer produces $dW^{[l]}$, $db^{[l]}$, and passes $da^{[l-1]}$ to the previous layer.
   * Computing $da^{[0]}$ is unnecessary for supervised parameter updates because $x$ is fixed.
4. **Parameter Updates:**

$$W^{[l]} := W^{[l]} - \alpha \. dW^{[l]}, \qquad b^{[l]} := b^{[l]} - \alpha \. db^{[l]}$$

---

## 3. Implementation Detail: What Goes in the Cache?

* **Conceptual View:** `cache` stores $z^{[l]}$ so the backward pass can compute activation derivatives without recomputing the forward pass.
* **Practical / Programming-Exercise View:** It is often convenient to bundle $z^{[l]}$, $W^{[l]}$, and $b^{[l]}$ inside the layer's cache so the backward function has direct access to the exact parameters used during that forward step.
