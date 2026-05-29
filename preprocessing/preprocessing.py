import pandas as pd  # For handling dataframes
from sklearn.model_selection import train_test_split  # To split data into training and testing sets
from sklearn.preprocessing import LabelEncoder  # To convert categorical variables into numeric

def load_data(file_path):
    """
    Load dataset from a CSV file.
    """
    return pd.read_csv(file_path)  # Read CSV into a pandas DataFrame

def split_features_target(dataframe, target_column):
    """
    Split dataset into features (X) and target (y).
    """
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' was not found.")  # Check if target exists

    features = dataframe.drop(columns=[target_column])  # All columns except target
    target = dataframe[target_column]  # Target column

    return features, target  # Return features and target

def encode_categorical_columns(dataframe):
    """
    Encode categorical columns using LabelEncoder.
    """
    encoded_dataframe = dataframe.copy()  # Avoid changing original dataframe
    encoders = {}  # Store encoders for each column

    # Find all columns with object or category data type
    for column in encoded_dataframe.select_dtypes(include=["object", "category"]).columns:
        encoder = LabelEncoder()  # Create encoder for this column
        encoded_dataframe[column] = encoder.fit_transform(encoded_dataframe[column])  # Encode values
        encoders[column] = encoder  # Save encoder

    return encoded_dataframe, encoders  # Return encoded dataframe and encoders

def preprocess_data(dataframe, target_column, test_size=0.2, random_state=42):
    """
    Prepare train and test data.
    - Splits features and target
    - Encodes categorical columns
    - Splits into training and test sets
    """
    features, target = split_features_target(dataframe, target_column)  # Split X and y
    encoded_features, encoders = encode_categorical_columns(features)  # Encode categorical columns

    # Split into train and test sets
    x_train, x_test, y_train, y_test = train_test_split(
        encoded_features,
        target,
        test_size=test_size,  # Fraction of data for test
        random_state=random_state,  # Reproducible splits
        stratify=target  # Keep target distribution same in train/test
    )

    return x_train, x_test, y_train, y_test  # Return train/test splits

def inspect_dataset(dataframe, target_column):
    """
    Display basic dataset information:
    - Shape
    - Missing values
    - Duplicate rows
    - Target class distribution
    """
    print("\nDataset Shape:")
    print(dataframe.shape)  # Rows x Columns

    print("\nMissing Values:")
    print(dataframe.isnull().sum())  # Count missing values in each column

    print("\nDuplicate Rows:")
    print(dataframe.duplicated().sum())  # Count duplicate rows

    print("\nTarget Distribution:")
    print(dataframe[target_column].value_counts())  # Count of each class

def clean_data(dataframe):
    """
    Clean the dataset by removing duplicate rows.
    """
    cleaned_dataframe = dataframe.drop_duplicates()  # Remove duplicates
    return cleaned_dataframe  # Return cleaned dataframe

def add_bmi_feature(dataframe):
    """
    Add Body Mass Index (BMI) as a new feature.
    BMI = weight / (height squared)
    """
    dataframe = dataframe.copy()  # Avoid modifying original dataframe
    dataframe["BMI"] = dataframe["Weight"] / (dataframe["Height"] ** 2)  # Calculate BMI
    return dataframe  # Return dataframe with BMI