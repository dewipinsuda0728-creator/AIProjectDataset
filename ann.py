"""
Module : ann.py  (Syafura - Baseline ANN core)

Contains:
  1. ANN architecture (configurable hidden layers / neurons)
  2. Weight and bias initialization (He / Xavier)
  3. Forward propagation
  4. Activation functions (ReLU, Sigmoid, Tanh, Softmax)
  5. Loss computation (Binary / Categorical Cross-Entropy)
  6. Backpropagation
  7. Weight update (mini-batch gradient descent)

Input expected (from Dewi's preprocessing):
  X_train, X_test : numpy arrays, shape (samples, features), already scaled
  y_train, y_test : numpy arrays, integer class labels 0..K-1

Binary problem  -> 1 output neuron, sigmoid, binary cross-entropy
Multi-class     -> K output neurons, softmax, categorical cross-entropy
"""

import numpy as np


# ---------------------------------------------------------------
# 4. ACTIVATION FUNCTIONS (and their derivatives)
# ---------------------------------------------------------------
def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh(z):
    return np.tanh(z)


def tanh_derivative(z):
    return 1.0 - np.tanh(z) ** 2


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


ACTIVATIONS = {
    "relu": (relu, relu_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
}


# ---------------------------------------------------------------
# 1. ANN ARCHITECTURE
# ---------------------------------------------------------------
class NeuralNetwork:
    def __init__(self, n_inputs, hidden_layers=(16, 8), n_outputs=1,
                 hidden_activation="relu", learning_rate=0.01,
                 epochs=100, batch_size=32, seed=42):
        """
        n_inputs          : number of input features
        hidden_layers     : tuple/list of neurons per hidden layer, e.g. (16, 8)
        n_outputs         : 1 for binary, K for multi-class
        hidden_activation : 'relu' | 'sigmoid' | 'tanh'
        learning_rate     : step size for weight update
        epochs            : number of passes through training data
        batch_size        : mini-batch size
        seed              : random seed (keep the SAME for fair comparison)
        """

        # Validate hidden activation
        if hidden_activation not in ACTIVATIONS:
            raise ValueError(
                "hidden_activation must be relu, sigmoid or tanh"
            )

        # Validate ANN architecture and hyperparameters
        if n_inputs <= 0:
            raise ValueError("n_inputs must be greater than zero.")

        if n_outputs <= 0:
            raise ValueError("n_outputs must be greater than zero.")

        if any(n <= 0 for n in hidden_layers):
            raise ValueError(
                "All hidden layer sizes must be greater than zero."
            )

        if learning_rate <= 0:
            raise ValueError("Learning rate must be greater than zero.")

        if epochs <= 0:
            raise ValueError("Epochs must be greater than zero.")

        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")


        self.layer_sizes = [n_inputs] + list(hidden_layers) + [n_outputs]
        self.n_outputs = n_outputs
        self.hidden_activation = hidden_activation
        self.act, self.act_deriv = ACTIVATIONS[hidden_activation]
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        self.weights = []
        self.biases = []
        self.loss_history = []
        self._initialize_parameters()

    # -----------------------------------------------------------
    # 2. WEIGHT / BIAS INITIALIZATION
    # -----------------------------------------------------------
    def _initialize_parameters(self):
        rng = np.random.default_rng(self.seed)
        self.weights, self.biases = [], []
        for i in range(len(self.layer_sizes) - 1):
            fan_in, fan_out = self.layer_sizes[i], self.layer_sizes[i + 1]
            is_last = (i == len(self.layer_sizes) - 2)
            if self.hidden_activation == "relu" and not is_last:
                std = np.sqrt(2.0 / fan_in)               # He initialization
            else:
                std = np.sqrt(2.0 / (fan_in + fan_out))   # Xavier initialization
            self.weights.append(rng.normal(0.0, std, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out)))

    # -----------------------------------------------------------
    # 3. FORWARD PROPAGATION
    # -----------------------------------------------------------
    def forward(self, X):
        """Returns output probabilities. Caches Z and A for backprop."""

        X = np.asarray(X, dtype=float)

        # Input validation
        if X.ndim != 2:
            raise ValueError("Input must be a 2D array.")

        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError(
                f"Expected {self.layer_sizes[0]} features, "
                f"but received {X.shape[1]}."
            )

        if not np.isfinite(X).all():
            raise ValueError("Input contains missing or invalid values.")

        self._Z, self._A = [], [X]
        A = X
        last = len(self.weights) - 1
        for i in range(len(self.weights)):
            Z = A @ self.weights[i] + self.biases[i]
            if i == last:
                A = sigmoid(Z) if self.n_outputs == 1 else softmax(Z)
            else:
                A = self.act(Z)
            self._Z.append(Z)
            self._A.append(A)
        return A

    # -----------------------------------------------------------
    # 5. LOSS COMPUTATION
    # -----------------------------------------------------------
    def compute_loss(self, Y_true, Y_pred):
        eps = 1e-12
        Y_pred = np.clip(Y_pred, eps, 1 - eps)
        if self.n_outputs == 1:   # binary cross-entropy
            return -np.mean(Y_true * np.log(Y_pred)
                            + (1 - Y_true) * np.log(1 - Y_pred))
        # categorical cross-entropy
        return -np.mean(np.sum(Y_true * np.log(Y_pred), axis=1))

    # -----------------------------------------------------------
    # 6. BACKPROPAGATION
    # -----------------------------------------------------------
    def backward(self, Y_true):
        m = Y_true.shape[0]
        grads_W = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)

        # Output layer: for sigmoid+BCE and softmax+CE, dZ = A - Y
        dZ = self._A[-1] - Y_true
        for i in reversed(range(len(self.weights))):
            grads_W[i] = (self._A[i].T @ dZ) / m
            grads_b[i] = np.sum(dZ, axis=0, keepdims=True) / m
            if i > 0:
                dA = dZ @ self.weights[i].T
                dZ = dA * self.act_deriv(self._Z[i - 1])
        return grads_W, grads_b

    # -----------------------------------------------------------
    # 7. WEIGHT UPDATE (gradient descent)
    # -----------------------------------------------------------
    def update_parameters(self, grads_W, grads_b):
        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * grads_W[i]
            self.biases[i] -= self.lr * grads_b[i]

    # -----------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------
    def _prepare_labels(self, y):
        y = np.asarray(y).astype(int).ravel()
        if self.n_outputs == 1:
            return y.reshape(-1, 1).astype(float)
        return np.eye(self.n_outputs)[y]

    # -----------------------------------------------------------
    # TRAINING LOOP
    # -----------------------------------------------------------
    def fit(self, X, y, verbose=True):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()

        # Validate training input
        if X.ndim != 2:
            raise ValueError("Training input must be a 2D array.")

        if X.shape[0] == 0:
            raise ValueError("Training dataset cannot be empty.")

        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError("Number of input features does not match ANN.")

        if not np.isfinite(X).all():
            raise ValueError("Training data contains NaN or infinity.")

        # Validate target labels
        if len(y) != X.shape[0]:
            raise ValueError("Number of labels must match number of samples.")

        if not np.isfinite(y).all():
            raise ValueError("Target labels contain invalid values.")

        if not np.all(y == y.astype(int)):
            raise ValueError("Target labels must be integers.")

        if self.n_outputs == 1:
            if not np.isin(y, [0, 1]).all():
                raise ValueError("Binary labels must contain only 0 and 1.")
        else:
            if not np.isin(y, np.arange(self.n_outputs)).all():
                raise ValueError("Invalid multiclass target labels.")

        Y = self._prepare_labels(y)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.loss_history = []

        for epoch in range(1, self.epochs + 1):
            idx = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                b = idx[start:start + self.batch_size]
                self.forward(X[b])
                gW, gb = self.backward(Y[b])
                self.update_parameters(gW, gb)

            # training loss for this epoch (full training set)
            loss = self.compute_loss(Y, self.forward(X))
            self.loss_history.append(loss)
            if verbose and (epoch % max(1, self.epochs // 10) == 0 or epoch == 1):
                print(f"Epoch {epoch:4d}/{self.epochs} - loss: {loss:.4f}")
        return self.loss_history

    # -----------------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------------
    def predict_proba(self, X):
        return self.forward(np.asarray(X, dtype=float))

    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)
        if self.n_outputs == 1:
            return (proba >= threshold).astype(int).ravel()
        return np.argmax(proba, axis=1)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y).astype(int).ravel()))
