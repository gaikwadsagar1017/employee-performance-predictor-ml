# main.py

from src.data_generator import generate_employee_data
from src.preprocessing import preprocess_data, split_features_target
from src.model import train_model
from src.evaluate import evaluate_model, plot_confusion_matrix

from sklearn.model_selection import train_test_split

# Step 1: Generate Data
df = generate_employee_data()

# Step 2: Preprocess
df_processed = preprocess_data(df)

# Step 3: Split
X, y = split_features_target(df_processed)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Train
model = train_model(X_train, y_train)

# Step 5: Evaluate
acc, cm = evaluate_model(model, X_test, y_test)

# Step 6: Plot
plot_confusion_matrix(cm)