# evaluation/evaluation.py

# Import metrics for evaluating model performance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained model using standard metrics:
    - Accuracy score
    - Classification report (precision, recall, f1-score)
    - Confusion matrix
    """
    # Step 1: Use the trained model to predict labels for the test set
    y_pred = model.predict(X_test)

    # Step 2: Calculate overall accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Step 3: Generate classification report with precision, recall, f1-score for each class
    report = classification_report(y_test, y_pred)

    # Step 4: Compute confusion matrix (actual vs predicted labels)
    matrix = confusion_matrix(y_test, y_pred)

    # Step 5: Return all results along with the predicted labels
    return accuracy, report, matrix, y_pred