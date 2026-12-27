import numpy as np
import pandas as pd

from LogisticRegression import LogisticRegression
from strategy import Strategy


class NeuralNetwork(Strategy):
    """A one-hidden-layer classifier for next-bar direction."""

    target_kind = 'direction'
    binary_cross_entropy = staticmethod(LogisticRegression.binary_cross_entropy)

    def __init__(self, learning_rate=0.01, num_iterations=2000,
                 hidden_units=16, random_state=42):
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('learning_rate must be finite and positive')
        if not isinstance(num_iterations, int) or num_iterations <= 0:
            raise ValueError('num_iterations must be a positive integer')
        if not isinstance(hidden_units, int) or hidden_units <= 0:
            raise ValueError('hidden_units must be a positive integer')
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.hidden_units = hidden_units
        self.random_state = random_state
        self.feature_columns = None

    @staticmethod
    def _sigmoid(values):
        return 1 / (1 + np.exp(-np.clip(values, -500, 500)))

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
            raise ValueError('X must be a non-empty DataFrame with unique columns')
        if not isinstance(y, pd.Series) or not X.index.equals(y.index):
            raise ValueError('y must be a Series with the same index as X')
        if not y.isin([0, 1]).all() or not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError('X must be finite and y must contain only 0 or 1')

        features = X.to_numpy(dtype=float)
        targets = y.to_numpy(dtype=float).reshape(-1, 1)
        self.feature_columns = X.columns.copy()
        rng = np.random.default_rng(self.random_state)
        self.hidden_weights = rng.normal(0, np.sqrt(1 / X.shape[1]), (X.shape[1], self.hidden_units))
        self.hidden_bias = np.zeros((1, self.hidden_units))
        self.output_weights = rng.normal(0, np.sqrt(1 / self.hidden_units), (self.hidden_units, 1))
        self.output_bias = np.zeros((1, 1))

        for iteration in range(self.num_iterations):
            hidden = np.tanh(features @ self.hidden_weights + self.hidden_bias)
            probabilities = self._sigmoid(hidden @ self.output_weights + self.output_bias)
            output_gradient = (probabilities - targets) / len(X)
            hidden_gradient = (output_gradient @ self.output_weights.T) * (1 - hidden ** 2)

            if iteration % 100 == 0:
                predictions = pd.Series(probabilities[:, 0], index=X.index)
                print(f'Iteration {iteration}: BCE loss = {self.binary_cross_entropy(y, predictions):.6f}')

            self.output_weights -= self.learning_rate * (hidden.T @ output_gradient)
            self.output_bias -= self.learning_rate * output_gradient.sum(axis=0, keepdims=True)
            self.hidden_weights -= self.learning_rate * (features.T @ hidden_gradient)
            self.hidden_bias -= self.learning_rate * hidden_gradient.sum(axis=0, keepdims=True)

    def predict_proba(self, X):
        if self.feature_columns is None:
            raise ValueError('Fit the model before predicting')
        if not isinstance(X, pd.DataFrame) or not X.columns.equals(self.feature_columns):
            raise ValueError('X must have the same feature columns in the same order as training')
        features = X.to_numpy(dtype=float)
        if not np.isfinite(features).all():
            raise ValueError('X must contain only finite values')
        hidden = np.tanh(features @ self.hidden_weights + self.hidden_bias)
        probabilities = self._sigmoid(hidden @ self.output_weights + self.output_bias)
        return pd.Series(probabilities[:, 0], index=X.index)

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)
