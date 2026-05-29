import os  # To create directories and handle paths
import matplotlib.pyplot as plt  # For plotting graphs
from config import OUTPUT_FIGURES_PATH, TARGET_COLUMN  # Import settings from config.py


def create_output_folder():
    """
    Create output folder for saving figures if it doesn't exist already.
    """
    os.makedirs(OUTPUT_FIGURES_PATH, exist_ok=True)  # Create folder, no error if it already exists


def plot_target_distribution(dataframe):
    """
    Plot a bar chart showing how many samples are in each obesity level.
    """
    create_output_folder()  # Make sure output folder exists

    counts = dataframe[TARGET_COLUMN].value_counts()  # Count how many of each category

    plt.figure(figsize=(10, 6))  # Set figure size
    plt.bar(counts.index, counts.values)  # Create bar chart
    plt.title("Distribution of Obesity Levels")  # Add chart title
    plt.xlabel("Obesity Level")  # X-axis label
    plt.ylabel("Count")  # Y-axis label
    plt.xticks(rotation=45, ha="right")  # Rotate labels for readability
    plt.tight_layout()  # Adjust layout to fit everything
    plt.savefig(f"{OUTPUT_FIGURES_PATH}/obesity_level_distribution.png")  # Save figure
    plt.close()  # Close figure to free memory


def plot_confusion_matrix(matrix):
    """
    Plot a confusion matrix to show predicted vs actual labels.
    """
    create_output_folder()  # Ensure output folder exists

    plt.figure(figsize=(8, 6))  # Set figure size
    plt.imshow(matrix)  # Display matrix as an image
    plt.title("Confusion Matrix")  # Add title
    plt.xlabel("Predicted Label")  # X-axis label
    plt.ylabel("Actual Label")  # Y-axis label
    plt.colorbar()  # Show color scale

    # Add numbers on each cell of the matrix
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, matrix[i, j], ha="center", va="center")

    plt.tight_layout()  # Adjust layout
    plt.savefig(f"{OUTPUT_FIGURES_PATH}/confusion_matrix.png")  # Save figure
    plt.close()  # Close figure to free memory


def plot_feature_importance(model, feature_names):
    """
    Plot a horizontal bar chart showing importance of each feature in the model.
    """
    create_output_folder()  # Ensure folder exists

    importance = model.feature_importances_  # Get feature importance from trained model

    plt.figure(figsize=(10, 6))  # Set figure size
    plt.barh(feature_names, importance)  # Horizontal bar chart
    plt.title("Feature Importance")  # Add title
    plt.xlabel("Importance Score")  # X-axis label
    plt.ylabel("Features")  # Y-axis label
    plt.tight_layout()  # Adjust layout
    plt.savefig(f"{OUTPUT_FIGURES_PATH}/feature_importance.png")  # Save figure
    plt.close()  # Close figure to free memory