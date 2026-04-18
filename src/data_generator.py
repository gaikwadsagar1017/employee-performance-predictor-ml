# src/data_generator.py

import pandas as pd
import numpy as np
import os

def generate_employee_data(n_samples=500, save_path="data/employee_data.csv"):
    np.random.seed(42)

    df = pd.DataFrame({
        'age': np.random.randint(22, 60, n_samples),
        'experience': np.random.randint(1, 20, n_samples),
        'salary': np.random.randint(20000, 150000, n_samples),
        'training_hours': np.random.randint(10, 100, n_samples),
        'projects_completed': np.random.randint(1, 10, n_samples),
        'department': np.random.choice(['HR', 'IT', 'Sales'], n_samples)
    })

    # Create performance score
    df['performance_score'] = (
        df['experience'] * 0.3 +
        df['training_hours'] * 0.2 +
        df['projects_completed'] * 0.5
    )

    # Convert to categories
    df['performance'] = pd.cut(
        df['performance_score'],
        bins=[0, 30, 60, 100],
        labels=['Low', 'Medium', 'High']
    )

    df.drop(columns=['performance_score'], inplace=True)

    # --------------------------
    # SAVE TO CSV
    # --------------------------
    os.makedirs("data", exist_ok=True)  # ensure folder exists
    df.to_csv(save_path, index=False)

    print(f"✅ Dataset saved at: {save_path}")

    return df


if __name__ == "__main__":
    generate_employee_data()