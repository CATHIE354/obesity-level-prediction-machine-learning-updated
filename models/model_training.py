# models/model_training.py

from sklearn.ensemble import RandomForestClassifier  # Import Random Forest algorithm

def train_random_forest(x_train, y_train, random_state=42):
    """
    Train a Random Forest classifier on the training data.

    Parameters:
    - x_train: feature matrix for training
    - y_train: target labels for training
    - random_state: seed for reproducibility

    Returns:
    - model: trained Random Forest model
    """
    # Step 1: Create the Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,   # Number of trees in the forest
        random_state=random_state  # Fix random seed for reproducibility
    )

    # Step 2: Fit the model to the training data
    model.fit(x_train, y_train)

    # Step 3: Return the trained model
    return model