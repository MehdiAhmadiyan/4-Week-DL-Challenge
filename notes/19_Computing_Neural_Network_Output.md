# 🧮 Computing a Neural Network's Output

## 1. Deconstructing the Hidden Layer
*   A hidden layer in a neural network is simply a collection of multiple logistic regression units (nodes).
*   Each single node in a hidden layer performs two exact steps:
    1.  **Linear Step:** Computes $z$ by taking the dot product of its own specific weight vector with the input $x$, plus its bias.
    2.  **Activation Step:** Applies the sigmoid function (or another activation function) to $z$ to compute its output $a$.
*   For example, in Layer 1, the very first node computes:
    *   $z^{[1]}_1 = W^{[1]}_1 x + b^{[1]}_1$
    *   $a^{[1]}_1 = \sigma(z^{[1]}_1)$

## 2. Vectorizing the Layer's Computation
Writing a `for` loop to compute the output of each individual node one by one is highly inefficient. Instead, we use vectorization:
*   We take the row weight vectors of all nodes in the layer and stack them vertically to form a large weight matrix $W^{[1]}$.
    *   If Layer 1 has 4 nodes and there are 3 input features, $W^{[1]}$ becomes a $4 \times 3$ matrix.
*   We stack all the individual biases to form a $4 \times 1$ column vector $b^{[1]}$.
*   Now, computing $z$ for all 4 nodes simultaneously requires just one matrix-vector multiplication:
    $$z^{[1]} = W^{[1]}x + b^{[1]}$$
    *(Dimensions: $(4 \times 1) = (4 \times 3) \times (3 \times 1) + (4 \times 1)$)*
*   We then apply the sigmoid function element-wise to the entire vector $z^{[1]}$ to get all the activations:
    $$a^{[1]} = \sigma(z^{[1]})$$

## 3. The Output Layer
The output layer (Layer 2) works exactly the same way, but it takes the activations from Layer 1 ($a^{[1]}$) as its inputs instead of the raw features $x$.
*   Since Layer 2 has only 1 node and receives 4 inputs from Layer 1, its weight matrix $W^{[2]}$ is $1 \times 4$, and its bias $b^{[2]}$ is $1 \times 1$.
*   The computation is:
    *   $z^{[2]} = W^{[2]}a^{[1]} + b^{[2]}$
    *   $a^{[2]} = \sigma(z^{[2]}) = \hat{y}$

## 4. The Complete Forward Propagation Algorithm
To compute the final prediction of a 2-layer neural network for a single input $x$, you only need these four vectorized lines of code:

1.  **Given Input $x$:** (We can also call this $a^{[0]}$)
2.  **Layer 1 Computations:**
    $$z^{[1]} = W^{[1]}x + b^{[1]}$$
    $$a^{[1]} = \sigma(z^{[1]})$$
3.  **Layer 2 Computations:**
    $$z^{[2]} = W^{[2]}a^{[1]} + b^{[2]}$$
    $$a^{[2]} = \sigma(z^{[2]}) = \hat{y}$$

In the next step, we will see how to vectorize this process further so that we can compute these four equations not just for one example, but for the entire training set of $m$ examples simultaneously!
