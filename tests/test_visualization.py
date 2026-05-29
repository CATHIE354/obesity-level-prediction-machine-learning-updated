# tests/test_visualization.py

import pandas as pd  # For creating sample data
from sklearn.ensemble import RandomForestClassifier  # To create a small model for testing
from sklearn.metrics import confusion_matrix  # To generate a sample confusion matrix
from utils.visualization import plot_confusion_matrix, plot_feature_importance  # Functions to test

def test_plot_confusion_matrix_runs():
    """
    Test that the confusion matrix plotting function runs without error.
    """
    # Minimal sample labels for testing
    y_true = [0, 1, 0, 1]  # Actual labels
    y_pred = [0, 1, 1, 1]  # Predicted labels
    cm = confusion_matrix(y_true, y_pred)  # Generate confusion matrix from sample data
    
    # Call the plotting function with the generated confusion matrix
    # This checks if the function executes correctly without actually checking the image
    plot_confusion_matrix(cm)

def test_plot_feature_importance_runs():
    """
    Test that the feature importance plotting function runs without error.
    """
    # Minimal sample feature dataset
    X = pd.DataFrame({
        "f1": [1, 2, 3],
        "f2": [4, 5, 6]
    })
    y = [0, 1, 0]  # Sample target labels
    
    # Create a small Random Forest model and train on the sample data
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    
    # Call the feature importance plotting function
    # This verifies it runs without error using the trained model
    plot_feature_importance(model, X.columns)