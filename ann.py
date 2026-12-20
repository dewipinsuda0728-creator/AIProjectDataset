# PART A: BASELINE ANN CORE
# Prepared by: NORSYAFURA BINTI AHMAD (CD24039)

import numpy as np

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
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)

ACTIVATIONS = {
    "relu": (relu, relu_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
}

class NeuralNetwork:
    def __init__(self, n_inputs, hidden_layers=(16, 8), n_outputs=1,
                 hidden_activation="relu", learning_rate=0.05,
                 epochs=200, batch_size=32, seed=42):

        if hidden_activation not in ACTIVATIONS:
            raise ValueError(
                "hidden_activation must be relu, sigmoid or tanh"
            )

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

    def _initialize_parameters(self):
        rng = np.random.default_rng(self.seed)

        self.weights, self.biases = [], []

        for i in range(len(self.layer_sizes) - 1):

            fan_in, fan_out = self.layer_sizes[i], self.layer_sizes[i + 1]
            is_last = (i == len(self.layer_sizes) - 2)

            if self.hidden_activation == "relu" and not is_last:
                std = np.sqrt(2.0 / fan_in)
            else:
                std = np.sqrt(2.0 / (fan_in + fan_out))

            self.weights.append(rng.normal(0.0, std, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out)))

    def forward(self, X):

        X = np.asarray(X, dtype=float)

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

    def compute_loss(self, Y_true, Y_pred):

        eps = 1e-12
        Y_pred = np.clip(Y_pred, eps, 1 - eps)

        if self.n_outputs == 1:
            return -np.mean(Y_true * np.log(Y_pred)
                            + (1 - Y_true) * np.log(1 - Y_pred))

        return -np.mean(np.sum(Y_true * np.log(Y_pred), axis=1))

    def backward(self, Y_true):

        m = Y_true.shape[0]
        grads_W = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)

        dZ = self._A[-1] - Y_true

        for i in reversed(range(len(self.weights))):

            grads_W[i] = (self._A[i].T @ dZ) / m
            grads_b[i] = np.sum(dZ, axis=0, keepdims=True) / m

            if i > 0:
                dA = dZ @ self.weights[i].T
                dZ = dA * self.act_deriv(self._Z[i - 1])

        return grads_W, grads_b

    def update_parameters(self, grads_W, grads_b):

        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * grads_W[i]
            self.biases[i] -= self.lr * grads_b[i]

    def _prepare_labels(self, y):

        y = np.asarray(y).astype(int).ravel()

        if self.n_outputs == 1:
            return y.reshape(-1, 1).astype(float)

        return np.eye(self.n_outputs)[y]

    def fit(self, X, y, verbose=True):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()

        if X.ndim != 2:
            raise ValueError("Training input must be a 2D array.")

        if X.shape[0] == 0:
            raise ValueError("Training dataset cannot be empty.")

        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError("Number of input features does not match ANN.")

        if not np.isfinite(X).all():
            raise ValueError("Training data contains NaN or infinity.")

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

            loss = self.compute_loss(Y, self.forward(X))
            self.loss_history.append(loss)

            if verbose and (epoch % max(1, self.epochs // 10) == 0 or epoch == 1):
                print(f"Epoch {epoch:4d}/{self.epochs} - loss: {loss:.4f}")

        return self.loss_history

    def predict_proba(self, X):

        return self.forward(np.asarray(X, dtype=float))

    def predict(self, X, threshold=0.5):

        proba = self.predict_proba(X)

        if self.n_outputs == 1:
            return (proba >= threshold).astype(int).ravel()

        return np.argmax(proba, axis=1)

    def accuracy(self, X, y):

        return float(np.mean(self.predict(X) == np.asarray(y).astype(int).ravel()))
