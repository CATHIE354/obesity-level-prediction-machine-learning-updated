# models/random_forest_model.py

from sklearn.ensemble import RandomForestClassifier  # Random Forest algorithm
from models.base_model import BaseModel  # Abstract base class for models (OOP)
from evaluation.evaluation import evaluate_model  # Function to evaluate model performance

class RandomForestModel(BaseModel):
    """
    Random Forest model class that inherits from BaseModel.
    Demonstrates OOP concepts: abstraction and inheritance.
    """

    def __init__(self, n_estimators=100, random_state=42):
        """
        Initialize the Random Forest model.
        n_estimators: number of trees in the forest
        random_state: seed for reproducibility
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,  # Set number of trees
            random_state=random_state   # Ensure reproducible results
        )

    def train(self, X, y):
        """
        Train the Random Forest model on feature matrix X and target y.
        """
        self.model.fit(X, y)  # Fit the model to the training data

    def evaluate(self, X, y):
        """
        Evaluate the trained model on test data.
        Returns:
        - accuracy: overall accuracy score
        - report: classification report with precision, recall, f1-score
        - matrix: confusion matrix
        - predictions: predicted labels
        """
        accuracy, report, matrix, predictions = evaluate_model(self.model, X, y)
        return accuracy, report, matrix, predictions  # Return evaluation results