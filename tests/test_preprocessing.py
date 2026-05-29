# tests/test_preprocessing.py

# Import the functions to load and preprocess the dataset
from preprocessing.preprocessing import load_data, preprocess_data
# Import project settings
from config import DATA_PATH, TARGET_COLUMN

def test_preprocess_data():
    """
    Test that preprocessing works correctly:
    - Data loads properly
    - Train-test split works
    - Number of features matches
    """
    # Step 1: Load the dataset from CSV
    dataframe = load_data(DATA_PATH)

    # Step 2: Preprocess the dataset
    # This includes splitting into features (X) and target (y)
    # and performing train-test split
    x_train, x_test, y_train, y_test = preprocess_data(
        dataframe,
        TARGET_COLUMN
    )

    # Step 3: Assertions to make sure preprocessing worked
    assert len(x_train) > 0  # Training features are not empty
    assert len(x_test) > 0   # Test features are not empty
    assert len(y_train) > 0  # Training target values are not empty
    assert len(y_test) > 0   # Test target values are not empty

    # Step 4: Make sure the number of features is the same in train and test sets
    assert x_train.shape[1] == x_test.shape[1]