# Fitting Batch Norm into a Neural Network

## 1. Where Batch Norm Sits in a Layer

In a deep network, each hidden layer computes a linear pre-activation and then an activation. With **Batch Norm (BN)**, normalization is applied right after computing $z^{[l]}$ and before the nonlinearity:

```math
\begin{aligned}
z^{[l]} &= W^{[l]} a^{[l-1]} + b^{[l]} \\
\tilde{z}^{[l]} &= \mathrm{BN}_{\gamma^{[l]}, \beta^{[l]}}(z^{[l]}) \\
a^{[l]} &= g^{[l]}(\tilde{z}^{[l]})
\end{aligned}
```

Note that the learnable shift parameter $\beta^{[l]}$ in Batch Norm is distinct from the momentum/Adam hyperparameter $\beta$ or $\beta_1$.

---

## 2. Eliminating Redundant $b^{[l]}$

Because Batch Norm first subtracts the mini-batch mean $\mu$ from $z^{[l]}$, any constant bias vector $b^{[l]}$ added to every example in the mini-batch cancels out. You can therefore drop $b^{[l]}$ (or set it permanently to $0$) and rely on $\beta^{[l]}$ to control the shift.

For a layer with $n^{[l]}$ hidden units:

* $W^{[l]}$ has shape $(n^{[l]}, n^{[l-1]})$
* $\gamma^{[l]}$ and $\beta^{[l]}$ each have shape $(n^{[l]}, 1)$

---

## 3. Mini-Batch Training Loop

For each epoch and each mini-batch $X^{\{t\}}$:

1. Run forward propagation on $X^{\{t\}}$, replacing each hidden $z^{[l]}$ with its mini-batch normalized $\tilde{z}^{[l]}$.
2. Run backpropagation to compute $dW^{[l]}$, $d\beta^{[l]}$, and $d\gamma^{[l]}$ (and $db^{[l]}$ only if un-eliminated).
3. Update $W^{[l]}$, $\beta^{[l]}$, and $\gamma^{[l]}$ using gradient descent, Momentum, RMSprop, or Adam:

```text
W^[l]     := W^[l]     - alpha * dW^[l]
beta^[l]  := beta^[l]  - alpha * dbeta^[l]
gamma^[l] := gamma^[l] - alpha * dgamma^[l]
```

In frameworks such as TensorFlow, Batch Norm is typically invoked via a built-in layer/function rather than hand-coded from scratch.
