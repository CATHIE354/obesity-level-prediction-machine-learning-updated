# Import project settings from config.py
# These include dataset path, target column name, test size, and random seed
from config import DATA_PATH, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE

# Import functions for data loading, preprocessing, inspection, cleaning, and BMI feature
from preprocessing.preprocessing import (
    load_data,
    preprocess_data,
    inspect_dataset,
    clean_data,
    add_bmi_feature
)

# Import the Random Forest model class (OOP version)
from models.random_forest_model import RandomForestModel

# Import functions for plotting graphs
from utils.visualization import (
    plot_target_distribution,
    plot_confusion_matrix,
    plot_feature_importance
)


def main():
    """
    Main workflow for obesity level prediction.
    This function runs the full pipeline:
    load data -> preprocess -> train model -> evaluate -> visualize
    """
    # Step 1: Load the dataset from the CSV file
    print("Loading dataset...")
    dataframe = load_data(DATA_PATH)
    
    # Step 2: Inspect dataset (like checking column names and value counts)
    print("Inspecting dataset...")
    inspect_dataset(dataframe, TARGET_COLUMN)

    # Step 3: Clean the dataset (remove duplicates, fix missing values)
    print("Cleaning dataset...")
    dataframe = clean_data(dataframe)

    # Step 4: Add BMI feature based on height and weight
    print("Adding BMI feature...")
    dataframe = add_bmi_feature(dataframe)

    # Step 5: Plot the target distribution to see obesity levels
    print("Creating target distribution graph...")
    plot_target_distribution(dataframe)

    # Step 6: Preprocess data for training and testing
    # This includes splitting into X and y, encoding categorical columns, train-test split
    print("Preprocessing data...")
    x_train, x_test, y_train, y_test = preprocess_data(
        dataframe,
        TARGET_COLUMN,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    # Step 7: Initialize and train the Random Forest model
    print("Training Random Forest model...")
    rf_model = RandomForestModel(n_estimators=100, random_state=RANDOM_STATE)
    rf_model.train(x_train, y_train)

    # Step 8: Evaluate the trained model
    # Returns accuracy, classification report, confusion matrix, and predictions
    print("Evaluating model...")
    accuracy, report, matrix, predictions = rf_model.evaluate(x_test, y_test)

    # Step 9: Print model performance metrics
    print("\nModel Accuracy:")
    print(accuracy)

    print("\nClassification Report:")
    print(report)

    # Step 10: Generate visualizations for confusion matrix and feature importance
    print("Saving confusion matrix and feature importance graphs...")
    plot_confusion_matrix(matrix)
    plot_feature_importance(rf_model.model, x_train.columns)

    # Step 11: Indicate the workflow completed successfully
    print("\nProject completed successfully.")


# Only run the main function if this script is executed directly
if __name__ == "__main__":
    main()