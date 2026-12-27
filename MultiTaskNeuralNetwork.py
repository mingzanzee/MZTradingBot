import numpy as np
import pandas as pd

from NeuralNetwork import NeuralNetwork


class MultiTaskNeuralNetwork(NeuralNetwork):
    """Predict direction and absolute return with a shared hidden layer."""

    target_kind = 'multi'

    def __init__(self, learning_rate=0.01, num_iterations=2000,
                 hidden_units=16, random_state=42, magnitude_loss_weight=0.25):
        super().__init__(learning_rate, num_iterations, hidden_units, random_state)
        if not np.isfinite(magnitude_loss_weight) or magnitude_loss_weight < 0:
            raise ValueError('magnitude_loss_weight must be finite and non-negative')
        self.magnitude_loss_weight = magnitude_loss_weight

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
            raise ValueError('X must be a non-empty DataFrame with unique columns')
        if (not isinstance(y, pd.DataFrame) or not y.index.equals(X.index)
                or not y.columns.is_unique or set(y.columns) != {'direction', 'magnitude'}):
            raise ValueError('y must contain aligned direction and magnitude columns')
        features = X.to_numpy(dtype=float)
        magnitude = y['magnitude'].to_numpy(dtype=float).reshape(-1, 1)
        if (not np.isfinite(features).all() or not y['direction'].isin([0, 1]).all()
                or not np.isfinite(magnitude).all() or (magnitude < 0).any()):
            raise ValueError('Features and non-negative magnitudes must be finite; direction must be binary')
        direction = y['direction'].to_numpy(dtype=float).reshape(-1, 1)
        # Normalize the auxiliary target using only the training partition.
        self.magnitude_scale = float(magnitude.mean()) or 1.0
        scaled_magnitude = magnitude / self.magnitude_scale
        self.feature_columns = X.columns.copy()
        rng = np.random.default_rng(self.random_state)
        self.hidden_weights = rng.normal(0, np.sqrt(1 / X.shape[1]), (X.shape[1], self.hidden_units))
        self.hidden_bias = np.zeros((1, self.hidden_units))
        self.output_weights = rng.normal(0, np.sqrt(1 / self.hidden_units), (self.hidden_units, 2))
        self.output_bias = np.array([[0.0, np.log(np.expm1(1.0))]])

        for iteration in range(self.num_iterations):
            hidden = np.tanh(features @ self.hidden_weights + self.hidden_bias)
            logits = hidden @ self.output_weights + self.output_bias
            probability = self._sigmoid(logits[:, :1])
            magnitude_prediction = np.logaddexp(0, logits[:, 1:])
            direction_grad = (probability - direction) / len(X)
            magnitude_grad = (2 * self.magnitude_loss_weight * (magnitude_prediction - scaled_magnitude)
                              * self._sigmoid(logits[:, 1:]) / len(X))
            output_gradient = np.concatenate((direction_grad, magnitude_grad), axis=1)
            hidden_gradient = (output_gradient @ self.output_weights.T) * (1 - hidden ** 2)

            if iteration % 100 == 0:
                probabilities = pd.Series(probability[:, 0], index=X.index)
                bce = self.binary_cross_entropy(y['direction'], probabilities)
                mse = np.mean((magnitude_prediction - scaled_magnitude) ** 2)
                print(f'Iteration {iteration}: BCE = {bce:.6f}, scaled magnitude MSE = {mse:.6f}, '
                      f'objective = {bce + self.magnitude_loss_weight * mse:.6f}')

            self.output_weights -= self.learning_rate * (hidden.T @ output_gradient)
            self.output_bias -= self.learning_rate * output_gradient.sum(axis=0, keepdims=True)
            self.hidden_weights -= self.learning_rate * (features.T @ hidden_gradient)
            self.hidden_bias -= self.learning_rate * hidden_gradient.sum(axis=0, keepdims=True)

    def predict_outputs(self, X):
        if self.feature_columns is None:
            raise ValueError('Fit the model before predicting')
        if not isinstance(X, pd.DataFrame) or not X.columns.equals(self.feature_columns):
            raise ValueError('X must have the same feature columns in the same order as training')
        features = X.to_numpy(dtype=float)
        if not np.isfinite(features).all():
            raise ValueError('X must contain only finite values')
        hidden = np.tanh(features @ self.hidden_weights + self.hidden_bias)
        logits = hidden @ self.output_weights + self.output_bias
        return pd.DataFrame({
            'up_probability': self._sigmoid(logits[:, 0]),
            'magnitude': np.logaddexp(0, logits[:, 1]) * self.magnitude_scale,
        }, index=X.index)

    def predict_proba(self, X):
        return self.predict_outputs(X)['up_probability']
