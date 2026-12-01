# 🚀 Vectorizing Across Multiple Examples

## 1. The Goal
*   In the previous step, we computed the output of a neural network for a **single** training example $x^{(i)}$.
*   If we have a dataset of $m$ training examples, an unvectorized implementation would require an explicit `for` loop to iterate from $i = 1$ to $m$.
*   The goal here is to completely eliminate that `for` loop by vectorizing the calculations across all $m$ examples simultaneously.

## 2. Unvectorized Equations (With a `for` Loop)
For a single training example $i$, the equations are:

```python
for i = 1 to m:
    z[1](i) = W[1] * x(i) + b[1]
    a[1](i) = sigmoid(z[1](i))
    z[2](i) = W[2] * a[1](i) + b[2]
    a[2](i) = sigmoid(z[2](i))
```

*(Note: $(i)$ denotes the training example index, and $[l]$ denotes the layer index).*

## 3. Vectorized Matrices: $X$, $Z$, and $A$
To vectorize, we stack our column vectors horizontally into larger matrices:
*   **Matrix $X$:** Stack all input vectors $x^{(1)}, x^{(2)}, \dots, x^{(m)}$ horizontally. This creates an $n_x \times m$ matrix.
*   **Matrix $Z^{[1]}$:** Stack all linear outputs $z^{[1] (1)}, z^{[1] (2)}, \dots, z^{[1] (m)}$ horizontally.
*   **Matrix $A^{[1]}$:** Stack all activations $a^{[1] (1)}, a^{[1] (2)}, \dots, a^{[1] (m)}$ horizontally.

### Matrix Indexing Intuition
When looking at these matrices (like $A$ or $Z$):
*   **Moving Horizontally (Columns):** You are moving across different **training examples**.
*   **Moving Vertically (Rows):** You are moving down the different **hidden units (nodes)** within that specific layer. For example, the top-left value of $A^{[1]}$ is the activation of the 1st hidden node on the 1st training example.

## 4. The Vectorized Equations
By replacing the lowercase vectors ($x, z, a$) with their uppercase matrix counterparts ($X, Z, A$), we can compute the forward pass for the entire dataset in just four lines of code:

```python
Z[1] = W[1] * X + b[1]
A[1] = sigmoid(Z[1])
Z[2] = W[2] * A[1] + b[2]
A[2] = sigmoid(Z[2])
```

*   **Result:** The final matrix $A^{[2]}$ will be a $1 \times m$ row vector containing all $m$ predictions ( $\hat{y}^{(1)}, \dots, \hat{y}^{(m)}$ ). We have successfully processed the entire dataset simultaneously without a single `for` loop over the examples!
