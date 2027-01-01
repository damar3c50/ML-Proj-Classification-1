from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np

class TenureGroup(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.bins = [-1, 12, 24, 48, float('inf')]
        self.labels = ['New', 'Short', 'Medium', 'Long']

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X['tenure_group'] = pd.cut(
            X['tenure'],
            bins=self.bins,
            labels=self.labels
        ).astype('object')

        return X

class ServiceCount(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X['service_count'] = (
            X[self.columns] == 'Yes'
        ).sum(axis=1)

        return X

class AverageMonthlySpend(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self 

    def transform(self, X):
        X = X.copy()

        X['avg_monthly_spend'] = np.where(
            X['tenure'] > 0,
            X['total_charges'] / X['tenure'],
            0
        )

        return X

class PaymentContract(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X['contract_payment'] = (
            X['contract'].astype('string') + '_' + X['payment_method'].astype('string')
        ).astype('object')

        return X

class HighMonthlyCharges(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.median_ = X['monthly_charges'].median()
        return self

    def transform(self, X):
        X = X.copy()

        X['high_monthly_charges'] = np.where(
            X['monthly_charges'].isna(),
            np.nan,
            (X['monthly_charges'] > self.median_).astype(int)
        )

        return X

class TenureMonthlyCharges(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self 

    def transform(self, X):
        X = X.copy()

        X['tenure_monthly_charges'] = (
            X['tenure'] * X['monthly_charges']
        )

        return X
    
class SplitDatetime(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self 

    def transform(self, X):
        X = X.copy()

        X['signup_date'] = pd.to_datetime(X['signup_date'])
        X['signup_year'] = X['signup_date'].dt.year 
        X['signup_month'] = X['signup_date'].dt.month 
        X['signup_day'] = X['signup_date'].dt.day 
        X['signup_dayofweek'] = X['signup_date'].dt.dayofweek

        X = X.drop(columns=['signup_date'])

        return X 


    