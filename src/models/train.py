# Library
import pandas as pd
from .pipeline import my_pipeline
from imblearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix, make_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

# Training model + Model evaluation - Training data
def model_train(X, y, model, model_params=None):

    if model_params is None:
        model_params = {}

    steps = list(my_pipeline.steps) # .steps -> mengakses seluruh tahapan (steps) yang ada di dalam pipeline.

    steps.extend([ # Menambahkan beberapa elemen sekaligus ke dalam list yang sudah ada.
        ('feature_selection', SelectFromModel(
            RandomForestClassifier(
                n_estimators=200,
                random_state=42
            ),
            threshold='median'
        )),

        ('model', model(**model_params))
    ])

    full_pipeline = Pipeline(steps)

    full_pipeline.fit(X, y)

    y_train_pred = full_pipeline.predict(X)

    positive_index = list(full_pipeline.classes_).index('Yes')
    y_train_proba = full_pipeline.predict_proba(X)[:, positive_index]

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

""" 
steps = list(my_pipeline.steps)
Return:
[
    ('drop_outlier', ...),
    ('tenure_group', ...),
    ('preprocessing', ...)
]

steps.extend([
    ('feature_selection', SelectFromModel(...)),
    ('model', model(**model_params))
])
Return:
steps
│
├── drop_outlier
├── tenure_group
├── preprocessing
├── feature_selection
└── model
"""

# Hyperparameter tuning

def parameter_tuning(X, y, params, model_result):
    cv = StratifiedKFold(
        n_splits=5, 
        shuffle=True,
        random_state=42
    )

    f1_scorer = make_scorer(
        f1_score,
        pos_label='Yes',
        zero_division=0
    )

    random_search = RandomizedSearchCV(
        estimator=model_result['model'],
        param_distributions=params,
        n_iter=10,
        scoring=f1_scorer,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    random_search.fit(X, y)

    return {
        'best_model': random_search.best_estimator_,
        'best_params': random_search.best_params_,
        'best_score': random_search.best_score_,
        'cv_results': pd.DataFrame(random_search.cv_results_)
    }
