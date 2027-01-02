
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


def model_test(X, y, model):

    y = y.squeeze()

    # Prediction
    y_pred = model.predict(X)

    # Probability prediction
    positive_index = list(model.classes_).index('Yes')
    y_proba = model.predict_proba(X)[:, positive_index]

    # Evaluation
    evaluation = {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(
            y, y_pred, pos_label='Yes', zero_division=0
        ),
        'recall': recall_score(
            y, y_pred, pos_label='Yes', zero_division=0
        ),
        'f1-score': f1_score(
            y, y_pred, pos_label='Yes', zero_division=0
        ),
        'roc-auc': roc_auc_score(y, y_proba)
    }

    return {
        'prediction': y_pred,
        'probability': y_proba,
        'evaluation': evaluation,
        'classification_report': classification_report(
            y, y_pred, zero_division=0
        ),
        'confusion_matrix': confusion_matrix(
            y, y_pred, labels=['No', 'Yes']
        )
    }
