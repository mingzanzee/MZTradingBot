from abc import ABC, abstractmethod


class Strategy(ABC):
    """Interface for models trained on historical bar features."""

    @property
    @abstractmethod
    def target_kind(self):
        """Either 'direction' for classification or 'return' for regression."""

    @abstractmethod
    def fit(self, X, y):
        """Fit using a feature DataFrame and aligned target Series."""

    @abstractmethod
    def predict(self, X):
        """Return predictions indexed like the feature DataFrame."""
