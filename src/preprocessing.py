# src/preprocessing.py

import pandas as pd

def preprocess_data(df):
    """
    - Handles missing values
    - Encodes categorical variables
    """

    # Fill missing values (basic strategy)
    df = df.fillna(df.mean(numeric_only=True))

    # Encode categorical variables
    df_encoded = pd.get_dummies(df, drop_first=True)

    return df_encoded


def split_features_target(df, target_column="performance"):
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    return X, y