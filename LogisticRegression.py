import math

import pandas as pd
from strategy import Strategy


class LogisticRegression(Strategy):
    target_kind = 'direction'
    def __init__(self, learning_rate=0.1, num_iterations=1000,
                 l1_strength=0.0, l2_strength=0.0):
        if (not math.isfinite(l1_strength) or not math.isfinite(l2_strength)
                or l1_strength < 0 or l2_strength < 0):
            raise ValueError("Regularization strengths must be finite and non-negative")
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.l1_strength = l1_strength
        self.l2_strength = l2_strength
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        return z.clip(-500, 500).map(lambda value: 1 / (1 + math.exp(-value)))

    @staticmethod
    def binary_cross_entropy(y, probabilities):
        """Calculate mean BCE for aligned labels and probabilities."""
        if not y.index.equals(probabilities.index) or y.empty:
            raise ValueError("Labels and probabilities must have the same non-empty index")
        if not y.isin([0, 1]).all() or not probabilities.between(0, 1).all():
            raise ValueError("Labels must be binary and probabilities must be between 0 and 1")
        probabilities = probabilities.clip(1e-15, 1 - 1e-15)
        return -(y * probabilities.map(math.log)
                 + (1 - y) * (1 - probabilities).map(math.log)).mean()

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("X must be a non-empty pandas DataFrame")
        if not isinstance(y, pd.Series) or not X.index.equals(y.index):
            raise ValueError("y must be a pandas Series with the same index as X")
        if not y.isin([0, 1]).all() or X.isna().any().any():
            raise ValueError("X must have no missing values and y must contain only 0 or 1")

        num_samples = len(X)
        self.weights = pd.Series(0.0, index=X.columns)
        self.bias = 0

        for _ in range(self.num_iterations):
            linear_model = X.dot(self.weights) + self.bias
            y_predicted = self.sigmoid(linear_model)

            dw = X.T.dot(y_predicted - y) / num_samples + self.l2_strength * self.weights
            db = (y_predicted - y).mean()

            # Log BCE and the objective at the same, pre-update weights.
            if _ % 100 == 0:
                loss = self.binary_cross_entropy(y, y_predicted)
                penalty = (self.l1_strength * self.weights.abs().sum()
                           + 0.5 * self.l2_strength * (self.weights ** 2).sum())
                print(f"Iteration {_}: BCE loss = {loss:.6f}, objective = {loss + penalty:.6f}")


            # Proximal gradient applies L1 soft-thresholding; do not penalize bias.
            updated = self.weights - self.learning_rate * dw
            threshold = self.learning_rate * self.l1_strength
            positive = (updated - threshold).clip(lower=0)
            negative = (-updated - threshold).clip(lower=0)
            self.weights = positive - negative
            self.bias -= self.learning_rate * db

    def predict_proba(self, X):
        if self.weights is None:
            raise ValueError("Fit the model before predicting")
        linear_model = X.dot(self.weights) + self.bias
        return self.sigmoid(linear_model)

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)
