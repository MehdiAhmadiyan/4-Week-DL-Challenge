# Forward and Backward Propagation

## 1. Forward Propagation for Layer $l$

For layer $l$, forward propagation takes the previous layer's activations $a^{[l-1]}$ (along with parameters $W^{[l]}$ and $b^{[l]}$) and outputs the current activations $a^{[l]}$ plus a `cache` containing $z^{[l]}$ (and, for implementation convenience in exercises, $W^{[l]}$ and $b^{[l]}$).

### Single Training Example
* $z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}$
* $a^{[l]} = g^{[l]}(z^{[l]})$

### Vectorized Across $m$ Examples
* $Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}$ (with $b^{[l]}$ broadcast across all $m$ columns)
* $A^{[l]} = g^{[l]}(Z^{[l]})$

Chaining these blocks from left to right begins with the input matrix $A^{[0]} = X$ and continues through layer $L$ to produce $\hat{Y} = A^{[L]}$.

---

## 2. Backward Propagation for Layer $l$

For layer $l$, backward propagation receives $da^{[l]}$ (or $dA^{[l]}$ in the vectorized pass) and outputs $da^{[l-1]}$ (or $dA^{[l-1]}$) together with the parameter gradients $dW^{[l]}$ and $db^{[l]}$.

### Single Training Example (4 Equations)
* $dz^{[l]} = da^{[l]} * g^{[l]\prime}(z^{[l]})$
* $dW^{[l]} = dz^{[l]} \, a^{[l-1]T}$
* $db^{[l]} = dz^{[l]}$
* $da^{[l-1]} = W^{[l]T} dz^{[l]}$

### Vectorized Across $m$ Examples (4 Equations)
* $dZ^{[l]} = dA^{[l]} * g^{[l]\prime}(Z^{[l]})$
* $dW^{[l]} = \frac{1}{m} \, dZ^{[l]} A^{[l-1]T}$
* $db^{[l]} = \frac{1}{m} \, \text{np.sum}(dZ^{[l]}, \, \text{axis}=1, \, \text{keepdims}=\text{True})$
* $dA^{[l-1]} = W^{[l]T} dZ^{[l]}$

### Link to the Previous Layer's $dz$
Substituting $da^{[l]} = W^{[l+1]T} dz^{[l+1]}$ into the first equation shows how the gradient signal propagates from layer $l+1$ to layer $l$:

$$dz^{[l]} = W^{[l+1]T} dz^{[l+1]} * g^{[l]\prime}(z^{[l]})$$

In all equations above, $*$ denotes an **element-wise product**.

---

## 3. Initializing the Backward Recursion (Output Layer $L$)

While the forward chain is initialized with $A^{[0]} = X$, the backward chain starts from the derivative of the loss $\mathcal{L}(\hat{y}, y)$ with respect to the final activations $a^{[L]}$.

For binary classification with logistic loss:
* **Single example:**

$$da^{[L]} = -\frac{y}{a^{[L]}} + \frac{1 - y}{1 - a^{[L]}}$$

* **Vectorized across $m$ examples:** Apply the same formula element-wise across all columns $i = 1, \dots, m$:

$$dA^{[L]} = \left( -\frac{y^{(1)}}{a^{[L] (1)}} + \frac{1 - y^{(1)}}{1 - a^{[L] (1)}}, \; \dots, \; -\frac{y^{(m)}}{a^{[L] (m)}} + \frac{1 - y^{(m)}}{1 - a^{[L] (m)}} \right)$$

---

## 4. End-to-End Flow Summary

In a 3-layer network (for example, ReLU in layers 1 and 2, Sigmoid in layer 3 for binary classification):
1. **Forward pass:** $X \rightarrow$ Layer 1 (caches $z^{[1]}$) $\rightarrow$ Layer 2 (caches $z^{[2]}$) $\rightarrow$ Layer 3 (caches $z^{[3]}$) $\rightarrow \hat{y}$.
2. **Loss & seed gradient:** Compute $\mathcal{L}(\hat{y}, y)$ and initialize $da^{[3]}$.
3. **Backward pass:** Compute $(dW^{[3]}, db^{[3]}, da^{[2]}) \rightarrow (dW^{[2]}, db^{[2]}, da^{[1]}) \rightarrow (dW^{[1]}, db^{[1]})$. The unused $da^{[0]}$ gradient with respect to $X$ is discarded.
