import math

import pandas as pd
from strategy import Strategy


class LogisticRegression(Strategy):
    target_kind = 'direction'
    def __init__(self, learning_rate=0.1, num_iterations=1000):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        return z.clip(-500, 500).map(lambda value: 1 / (1 + math.exp(-value)))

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

            dw = X.T.dot(y_predicted - y) / num_samples
            db = (y_predicted - y).mean()

            # Gradient descent weight updates
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # print weights every 1000 iterations
            if _ % 1000 == 0:
                print(f"Iteration {_}: Weights = {self.weights.to_dict()}, Bias = {self.bias:.6f}")

            # print the loss every 100 iterations
            if _ % 100 == 0:
                probabilities = y_predicted.clip(1e-15, 1 - 1e-15)
                loss = -(
                    y * probabilities.map(math.log)
                    + (1 - y) * (1 - probabilities).map(math.log)
                ).mean()
                print(f"Iteration {_}: BCE loss = {loss:.6f}")

    def predict(self, X):
        if self.weights is None:
            raise ValueError("Fit the model before predicting")
        linear_model = X.dot(self.weights) + self.bias
        return (self.sigmoid(linear_model) > 0.5).astype(int)
