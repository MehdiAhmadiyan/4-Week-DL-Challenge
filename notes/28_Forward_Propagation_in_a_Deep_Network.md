# Forward Propagation in a Deep Network

## 1. Single Training Example (Layer-by-Layer Equations)

For a single input vector $x$ (which is also the layer-0 activation, $a^{[0]} = x$), forward propagation computes linear combinations and activations sequentially from layer $1$ to layer $L$:

* **Layer 1:**
  * $z^{[1]} = W^{[1]} a^{[0]} + b^{[1]}$ (where $a^{[0]} = x$)
  * $a^{[1]} = g^{[1]}(z^{[1]})$
* **Layer 2:**
  * $z^{[2]} = W^{[2]} a^{[1]} + b^{[2]}$
  * $a^{[2]} = g^{[2]}(z^{[2]})$
* **Up to Layer $L$ (example with $L = 4$):**
  * $z^{[4]} = W^{[4]} a^{[3]} + b^{[4]}$
  * $a^{[4]} = g^{[4]}(z^{[4]}) = \hat{y}$

### General Rule for Layer $l$

$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}$$

$$a^{[l]} = g^{[l]}(z^{[l]})$$

---

## 2. Vectorized Forward Propagation Across $m$ Examples

To process all $m$ training examples simultaneously, stack individual column vectors horizontally into matrices:

* Input matrix: $A^{[0]} = X$ (shape $(n^{[0]}, m)$)
* Linear outputs: $Z^{[l]} = [z^{[l] (1)}, \; z^{[l] (2)}, \; \dots, \; z^{[l] (m)}]$
* Activations: $A^{[l]} = [a^{[l] (1)}, \; a^{[l] (2)}, \; \dots, \; a^{[l] (m)}]$

### Vectorized Equations

* **Layer 1:**
  * $Z^{[1]} = W^{[1]} A^{[0]} + b^{[1]}$ (with $A^{[0]} = X$)
  * $A^{[1]} = g^{[1]}(Z^{[1]})$
* **Layer 2:**
  * $Z^{[2]} = W^{[2]} A^{[1]} + b^{[2]}$
  * $A^{[2]} = g^{[2]}(Z^{[2]})$
* **Final Layer ($L = 4$):**
  * $\hat{Y} = A^{[4]} = g^{[4]}(Z^{[4]})$

### General Vectorized Rule for Layer $l$

$$Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}$$

$$A^{[l]} = g^{[l]}(Z^{[l]})$$

---

## 3. Explicit Loop Over Layers & Debugging Tip

Although we normally avoid explicit `for` loops over training examples via vectorization, **an explicit `for` loop over the layers $l = 1, \dots, L$ in forward propagation is completely normal and expected**—there is no practical way around computing each layer's activations after the previous layer:

```python
A = X  # A^{[0]}
for l in range(1, L + 1):
    A_prev = A
    Z = np.dot(W[l], A_prev) + b[l]
    A = g[l](Z)
```

* **Matrix Dimension Checks:** When implementing or debugging deep networks, systematically checking the shapes of $W^{[l]}$, $b^{[l]}$, $Z^{[l]}$, and $A^{[l]}$ on paper before/during coding prevents most bugs.
