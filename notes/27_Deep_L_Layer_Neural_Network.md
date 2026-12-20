# Deep L-Layer Neural Network

## 1. Shallow vs. Deep Neural Networks

Depth in neural networks is a matter of degree rather than a rigid binary label:

* **Logistic Regression (1-layer NN):** Very shallow model; technically a single output layer with no hidden layers.
* **Single Hidden Layer NN (2-layer NN):** Still relatively shallow, though more expressive than logistic regression.
* **Multi-Layer / Deep NN (e.g., 2 or 5 hidden layers):** Capable of learning complex functions that shallower architectures often struggle to represent.

When counting the number of layers ($L$) in a neural network, **do not count the input layer**; count only the hidden layers plus the output layer. Because it is difficult to predict the ideal depth in advance, the number of hidden layers is treated as a **hyperparameter** to tune and evaluate on a validation (development) set.

---

## 2. Notation for Deep Neural Networks

Consider an $L$-layer neural network (for example, the 4-layer network in the lecture with $L = 4$ and 3 hidden layers):

* $L$: Total number of layers, excluding the input layer (example: $L = 4$).
* $n^{[l]}$: Number of units (nodes) in layer $l$ (example: $n^{[1]} = 5$, $n^{[2]} = 5$, $n^{[3]} = 3$, $n^{[4]} = n^{[L]} = 1$).
* $n^{[0]}$: Number of input features, equal to $n_x$ (example: $n^{[0]} = n_x = 3$).
* $a^{[l]}$: Activations of layer $l$ (with boundary aliases $a^{[0]} = x$ and $a^{[L]} = \hat{y}$).
* $W^{[l]}$: Weight matrix for computing $z^{[l]}$ in layer $l$.
* $b^{[l]}$: Bias vector for computing $z^{[l]}$ in layer $l$.
* $g^{[l]}$: Activation function for layer $l$, so $a^{[l]} = g^{[l]}(z^{[l]})$.

---

## 3. Layer Indexing & Boundary Aliases

* **Input Alias:** $a^{[0]} = x$ (the feature vector acts as the layer-0 activation).
* **Output Alias:** $a^{[L]} = \hat{y}$ (the final layer's activation is the network prediction).
* **Layer-by-Layer Progression:** Moving from layer $0$ to layer $L$ applies linear combinations using $W^{[l]}$ and $b^{[l]}$ followed by activations $g^{[l]}$ at each stage $l = 1, 2, \dots, L$.
