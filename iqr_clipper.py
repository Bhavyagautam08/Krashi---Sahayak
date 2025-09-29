import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns
    
    def fit(self, X, y=None):
        self.bounds = {}
        # Expect X to be a DataFrame
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns)
        for col in self.columns:
            q1 = X_df[col].quantile(0.25)
            q3 = X_df[col].quantile(0.75)
            iqr = q3 - q1
            self.bounds[col] = {
                "min": q1 - 1.5 * iqr,
                "max": q3 + 1.5 * iqr
            }
        return self

    def transform(self, X):
        # Expect X to be a DataFrame and make a copy to avoid side effects
        X_df = (X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns)).copy()
        for col in self.columns:
            min_val = self.bounds[col]["min"]
            max_val = self.bounds[col]["max"]
            X_df[col] = np.where(X_df[col] > max_val, max_val,
                                 np.where(X_df[col] < min_val, min_val, X_df[col]))
        return X_df
