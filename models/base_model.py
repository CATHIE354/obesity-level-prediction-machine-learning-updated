# models/base_model.py

from abc import ABC, abstractmethod  # Import abstract base class tools

class BaseModel(ABC):
    """
    Abstract base class for machine learning models.
    This class defines a template that all model classes must follow.
    """

    @abstractmethod
    def train(self, X, y):
        """
        Abstract method to train the model.
        Any class inheriting from BaseModel must implement this method.
        
        Parameters:
        - X: feature matrix for training
        - y: target labels for training
        """
        pass  # No implementation here; child classes must override

    @abstractmethod
    def evaluate(self, X, y):
        """
        Abstract method to evaluate the model.
        Any class inheriting from BaseModel must implement this method.
        
        Parameters:
        - X: feature matrix for testing
        - y: target labels for testing
        """
        pass  # No implementation here; child classes must override