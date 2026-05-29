# tests/test_data_loader.py

# Import the function to load the dataset
from preprocessing.preprocessing import load_data
# Import dataset path from config
from config import DATA_PATH

def test_load_data():
    """
    Test that the dataset loads correctly:
    - The returned object is not None
    - It has data (rows > 0)
    - It contains the expected target column
    """
    # Step 1: Load the dataset
    dataframe = load_data(DATA_PATH)

    # Step 2: Assertions to ensure data loaded correctly
    assert dataframe is not None  # Dataframe exists
    assert len(dataframe) > 0     # Dataframe is not empty
    assert "NObeyesdad" in dataframe.columns  # Target column exists