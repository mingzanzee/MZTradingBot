import pandas as pd

from strategy import Strategy


class LinearRegression(Strategy):
    """Predict a continuous next-bar return using gradient descent and MSE."""

    target_kind = 'return'

    def __init__(self, learning_rate=0.01, num_iterations=1000):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("X must be a non-empty pandas DataFrame")
        if not isinstance(y, pd.Series) or not X.index.equals(y.index):
            raise ValueError("y must be a pandas Series with the same index as X")
        if X.isna().any().any() or y.isna().any():
            raise ValueError("X and y must have no missing values")

        self.weights = pd.Series(0.0, index=X.columns)
        self.bias = 0.0
        for _ in range(self.num_iterations):
            errors = X.dot(self.weights) + self.bias - y
            self.weights -= self.learning_rate * (2 * X.T.dot(errors) / len(X))
            self.bias -= self.learning_rate * (2 * errors.mean())

    def predict(self, X):
        if self.weights is None:
            raise ValueError("Fit the model before predicting")
        return X.dot(self.weights) + self.bias
