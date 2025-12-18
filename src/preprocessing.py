import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(csv_path):
    data = pd.read_csv(csv_path)

    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y
