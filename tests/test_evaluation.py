# tests/test_evaluation.py

import pandas as pd  # For creating sample feature data
from sklearn.ensemble import RandomForestClassifier  # To create a small Random Forest model
from evaluation.evaluation import evaluate_model  # Function to evaluate the model

def test_evaluate_model_accuracy():
    """
    Test that the evaluate_model function works correctly:
    - Evaluates a trained model
    - Returns accuracy, classification report, confusion matrix, and predictions
    """
    # Step 1: Create a minimal sample dataset
    X = pd.DataFrame({
        "feature1": [1, 2, 3],
        "feature2": [4, 5, 6]
    })
    y = [0, 1, 0]  # Sample target labels

    # Step 2: Train a small Random Forest model on the sample data
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)  # Fit the model

    # Step 3: Evaluate the trained model using the evaluation function
    # This returns a tuple: accuracy, classification report, confusion matrix, predictions
    accuracy, report, matrix, predictions = evaluate_model(model, X, y)

    # Step 4: Sanity check
    # The accuracy should be at least 0.5 on this tiny dataset
    assert accuracy >= 0.5