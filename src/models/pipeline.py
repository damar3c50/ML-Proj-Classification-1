# Library
import importlib
import sys
from pathlib import Path
import numpy as np

# Root directory project
root_dir = Path.cwd().parent
sys.path.append(str(root_dir))

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline as SklearnPipeline
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer 
import src.features.data_preprocessing as dp
import src.features.feature_engineering as fe

#importlib.reload(dp)
#importlib.reload(fe)

# Numerical preprocessing
numeric_pipeline = SklearnPipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])


# Categorical preprocessing
categorical_pipeline = OneHotEncoder(
    handle_unknown='ignore'
)


# Column Transformer
preprocessor = ColumnTransformer([
    (
        'num',
        numeric_pipeline,
        make_column_selector(dtype_include=np.number)
    ),
    (
        'cat',
        categorical_pipeline,
        make_column_selector(dtype_include=['object', 'category'])
    )
])


# Main preprocessing pipeline
my_pipeline = Pipeline([
    ('drop_outlier', dp.outlier_sampler),

    ('tenure_group', fe.TenureGroup()),

    ('service_count', fe.ServiceCount(
        columns=[
            'online_security',
            'online_backup',
            'device_protection',
            'tech_support'
        ]
    )),

    ('avg_monthly_spend', fe.AverageMonthlySpend()),

    ('payment_contract', fe.PaymentContract()),

    ('high_monthly_charges', fe.HighMonthlyCharges()),

    ('tenure_monthly_charges', fe.TenureMonthlyCharges()),

    ('split_datetime', fe.SplitDatetime()),

    ('preprocessing', preprocessor)
])