# Getting Your Matrix Dimensions Right

## 1. Why Dimension Checking Matters

When implementing forward and backward propagation in a deep neural network, one of the most reliable debugging habits is to map out every matrix and vector shape on paper before or during coding. Shape mismatches are a major source of runtime errors and silent broadcasting bugs.

In a 5-layer network ($L = 5$, excluding the input layer), the layer sizes in the lecture example are:

* Input layer: $n^{[0]} = n_x = 2$
* Hidden layers: $n^{[1]} = 3$, $n^{[2]} = 5$, $n^{[3]} = 4$, $n^{[4]} = 2$
* Output layer: $n^{[5]} = 1$


## 2. Single-Example Shapes: Parameters, Gradients, $z^{[l]}$, and $a^{[l]}$

For a single training example, activations and linear outputs at layer $l$ are column vectors of shape $(n^{[l]}, 1)$:

$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}, \qquad a^{[l]} = g^{[l]}(z^{[l]})$$

### General Dimension Rules

* **Weights and weight gradients:** $W^{[l]}$ and $dW^{[l]}$ both have shape $(n^{[l]}, n^{[l-1]})$.
* **Biases and bias gradients:** $b^{[l]}$ and $db^{[l]}$ both have shape $(n^{[l]}, 1)$.
* **Linear outputs and activations:** $z^{[l]}$ and $a^{[l]}$ (and their gradients $dz^{[l]}$, $da^{[l]}$) both have shape $(n^{[l]}, 1)$.

### Matrix Multiplication Sanity Check

For layer $l = 1$ with $a^{[0]} = x$:

$$(n^{[1]}, 1) = (n^{[1]}, n^{[0]}) \cdot (n^{[0]}, 1)$$

With the lecture numbers ($n^{[0]} = 2$, $n^{[1]} = 3$):

$$(3, 1) = (3, 2) \cdot (2, 1)$$

For layer $l = 2$:

$$(5, 1) = (5, 3) \cdot (3, 1)$$

Across the remaining layers in the $L = 5$ example:

* $W^{[1]}$: $(3, 2)$
* $W^{[2]}$: $(5, 3)$
* $W^{[3]}$: $(4, 5)$
* $W^{[4]}$: $(2, 4)$
* $W^{[5]}$: $(1, 2)$


## 3. Vectorized Shapes Across $m$ Training Examples

When all $m$ examples are stacked horizontally into matrices, parameter and gradient shapes **stay the same**, while data-dependent activations, pre-activations, and their gradients gain $m$ as their second dimension:

* **Parameters and gradients (unchanged):**
  * $W^{[l]}$, $dW^{[l]}$: $(n^{[l]}, n^{[l-1]})$
  * $b^{[l]}$, $db^{[l]}$: $(n^{[l]}, 1)$
* **Activations, pre-activations, and gradients:**
  * $Z^{[l]}$, $A^{[l]}$: $(n^{[l]}, m)$
  * $dZ^{[l]}$, $dA^{[l]}$: $(n^{[l]}, m)$
  * Input boundary case ($l = 0$): $A^{[0]} = X$ has shape $(n^{[0]}, m)$

### Broadcasting in the Vectorized Linear Step

$$Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}$$

$$(n^{[l]}, m) = (n^{[l]}, n^{[l-1]}) \cdot (n^{[l-1]}, m) + (n^{[l]}, 1)$$

NumPy broadcasts $b^{[l]}$ from $(n^{[l]}, 1)$ across all $m$ columns so it can be added element-wise to $W^{[l]} A^{[l-1]}$.


## 4. Quick Debugging Checklist

1. Confirm `W[l].shape == (n[l], n[l-1])` and `b[l].shape == (n[l], 1)`.
2. Confirm `dW[l].shape == W[l].shape` and `db[l].shape == b[l].shape`.
3. Confirm `Z[l].shape == A[l].shape == (n[l], m)` in vectorized passes, with `A[0]` equal to `X`.
4. Confirm `dZ[l].shape == Z[l].shape` and `dA[l].shape == A[l].shape`.
