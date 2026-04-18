# src/model.py

from sklearn.ensemble import RandomForestClassifier

def train_model(X_train, y_train):
    """
    Train Random Forest Model
    """
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    return model