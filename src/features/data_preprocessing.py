# Library
import pandas as pd
from imblearn import FunctionSampler

def missing_value_info(data):
    """ 
    Menghitung jumlah missing values di setiap fitur
    """
    missing_count = data.isna().sum()
    missing_pct = (missing_count / len(data)) * 100
    return pd.DataFrame({
        "missing_count": missing_count,
        "missing_pct": missing_pct
    })


def outlier_per_fitur(data, num_cols):
    """ 
    Menghitung jumlah dan persentase outlier setiap fitur.
    """
    results = []
    for col in num_cols:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - (1.5 * IQR)
        upper_bound = Q3 + (1.5 * IQR)
        outliers = data[
            (data[col] < upper_bound) | (data[col] > lower_bound)]

        results.append({
            'feature':col,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'outlier_count': len(outliers)
        })

    return pd.DataFrame(results).set_index('feature')

def investigate_outlier_per_fitur(data, cols):
    """ 
    Melihat statistik deskriptif nilai yang terindikasi outlier.
    """
    results = {}
    for col in cols:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - (1.5 * IQR)
        upper_bound = Q3 + (1.5 * IQR)

        outliers = data[
            (data[col] > upper_bound) | (data[col] < lower_bound)][col]

        results[col] = outliers.describe()
    return pd.DataFrame(results)

def display_highest_outler_values(data, cols):
    """ 
    Menampilkan nilai outlier tertinggi dengan tujuan memastikan apakah nilai ekstrem tersebut merupakan data valid atau kesalahan pecatatan
    """

    for col in cols:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1 

        upper = Q3 + (1.5 * IQR)

        print(data.loc[
            data[col] > upper, col
        ].sort_values(ascending=False).head(10))


def drop_outlier(X, y, columns, factor=1.5):
    """ 
    Menghapus baris yang terindikasi outlier berdasarkan metode IQR. 
    
    X dan y akan menggunakan index yang sama.
    """
    mask = pd.Series(True, index=X.index)

    for col in columns:
        q1 = X[col].quantile(0.25)
        q3 = X[col].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - (factor * iqr)
        upper_bound = q3 + (factor * iqr)

        # Pertahankan data yang berada dalam batas IQR
        mask &= (
            X[col].between(lower_bound, upper_bound) | X[col].isna()
        )

        X_clean = X.loc[mask].copy()
        y_clean = y.loc[mask].copy()

        return X_clean, y_clean

outlier_sampler = FunctionSampler(
    func=drop_outlier,
    kw_args={
        'columns': ['tenure', 'monthly_charges'],
        'factor': 1.5
    },
    validate=False
)
