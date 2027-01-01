# Library
import importlib
import sys
from pathlib import Path

# Root directory project
root_dir = Path.cwd().parent
sys.path.append(str(root_dir))

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer 
import src.features.data_preprocessing as dp
import src.features.feature_engineering as fe

importlib.reload(dp)
importlib.reload(fe)

X_train = pd.read_csv('/Users/admin/Desktop/ML Engineer/Project/Proj-Class-1/data/processed/X_train.csv')
y_train = pd.read_csv('/Users/admin/Desktop/ML Engineer/Project/Proj-Class-1/data/processed/y_train.csv')

feature_pipeline = Pipeline([
    ('tenure_group', fe.TenureGroup()),
    ('service_count', fe.ServiceCount(
        columns=['online_security', 'online_backup', 'device_protection', 'tech_support']
    )),
    ('avg_monthly_spend', fe.AverageMonthlySpend()),
    ('payment_contract', fe.PaymentContract()),
    ('high_monthly_charges', fe.HighMonthlyCharges()),
    ('tenure_monthly_charges', fe.TenureMonthlyCharges()),
    ('split_datetime', fe.SplitDatetime())
])

# Transform data
X_train_features = feature_pipeline.fit_transform(X_train)

# Column Transformer 

num_cols = X_train_features.select_dtypes(include=['int', 'float']).columns.tolist()
cat_cols = X_train_features.select_dtypes(include='object').columns.tolist()


preprocessor = ColumnTransformer([
    ('num', Pipeline([
        ('scaler', StandardScaler()),
    ]), num_cols),
    ('cat', Pipeline([
        ('encoder', OneHotEncoder())
    ]), cat_cols)
])

# Pipeline

my_pipeline = Pipeline([
    ('fill_missing', SimpleImputer(strategy='median')),
    ('drop_outlier', dp.outlier_sampler)
    ('preprocessing', preprocessor)
])