# Library
import pandas as pd
from .pipeline import my_pipeline
from imblearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix

# Training model + Model evaluation - Training data
def model_train(X, y, model):

    steps = list(my_pipeline.steps)

    steps.extend([
        ('feature_selection', SelectFromModel(
            RandomForestClassifier(
                n_estimators=200,
                random_state=42
            ),
            threshold='median'
        )),

        ('model', model(random_state=42))
    ])

    full_pipeline = Pipeline(steps)

    full_pipeline.fit(X, y)

    y_train_pred = full_pipeline.predict(X)
    y_train_proba = full_pipeline.predict_proba(X)[:, 1]

    evaluation = {
        'accuracy': accuracy_score(y, y_train_pred),
        'precision': precision_score(
            y, y_train_pred, pos_label='Yes', zero_division=0
        ),
        'recall': recall_score(
            y, y_train_pred, pos_label='Yes', zero_division=0
        ),
        'f1-score': f1_score(
            y, y_train_pred, pos_label='Yes', zero_division=0
        ),
        'roc-auc': roc_auc_score(y, y_train_proba)
    }

    return {
        'model': full_pipeline,
        'evaluation': evaluation,
        'classification_report': classification_report(
            y, y_train_pred, zero_division=0
        ),
        'confusion_matrix': confusion_matrix(
            y, y_train_pred
        )
    }
# Cross Validation

# Hyperparameter tuning


