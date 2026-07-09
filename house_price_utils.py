"""Shared utilities for the House Price multiple linear regression workflow.

This module collects the data-preparation, modelling and evaluation steps
that were duplicated across the notebook so they can be reused instead of
copy-pasted.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import statsmodels.regression.linear_model as sm

TEST_SIZE = 0.20
RANDOM_STATE = 100


def load_dataset(path):
    """Read the house price dataset from a CSV file."""
    return pd.read_csv(path)


def fill_missing_median(df, columns):
    """Fill missing values of the given numeric columns with their median."""
    for column in columns:
        df[column] = df[column].fillna(df[column].median())
    return df


def fill_missing_mode(df, columns):
    """Fill missing values of the given categorical columns with their mode."""
    for column in columns:
        df[column] = df[column].fillna(df[column].mode()[0])
    return df


def split_features_target(df, feature_columns, target_column):
    """Split a dataframe into a feature matrix ``x`` and a target vector ``y``."""
    x = df[feature_columns]
    y = df[target_column]
    return x, y


def split_train_test(x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Split features/target into train and test sets with shared defaults."""
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_linear_regression(x_train, y_train):
    """Fit a scikit-learn ``LinearRegression`` model."""
    model = LinearRegression()
    model.fit(x_train, y_train)
    return model


def evaluate_r2(model, x_test, y_test):
    """Predict on the test set and return the R^2 score."""
    y_pred = model.predict(x_test)
    return r2_score(y_test, y_pred)


def fit_ols(y_train, x_train):
    """Fit a statsmodels OLS model for detailed regression diagnostics."""
    return sm.OLS(endog=y_train, exog=x_train).fit()
