# tests/test_model_training.py

# Import functions for loading data and preprocessing
from preprocessing.preprocessing import load_data, preprocess_data
# Import the old function-based Random Forest training function
from models.model_training import train_random_forest
# Import project settings
from config import DATA_PATH, TARGET_COLUMN

def test_train_random_forest():
    """
    Test that the Random Forest training function works:
    - Model is created
    - Model can make predictions
    """
    # Step 1: Load the dataset from CSV
    dataframe = load_data(DATA_PATH)

    # Step 2: Preprocess the dataset (split into features and target, train-test split)
    x_train, x_test, y_train, y_test = preprocess_data(
        dataframe,
        TARGET_COLUMN
    )

    # Step 3: Train the Random Forest model
    model = train_random_forest(x_train, y_train)

    # Step 4: Assertions to check that model is valid
    assert model is not None  # Model object is created
    assert hasattr(model, "predict")  # Model has a predict method

    # Step 5: Check that model can make predictions on test set
    predictions = model.predict(x_test)
    # The number of predictions should match the number of test samples
    assert len(predictions) == len(y_test)