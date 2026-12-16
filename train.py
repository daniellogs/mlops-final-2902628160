import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def load_data():
    data_path = Path("data/ai4i2020.csv")
    df = pd.read_csv(data_path)

    rename_columns = {
        "Air temperature [K]": "air_temp_k",
        "Process temperature [K]": "process_temp_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min",
    }
    df = df.rename(columns=rename_columns)

    feature_columns = [
        "air_temp_k",
        "process_temp_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    ]
    target_column = "Machine failure"

    X = df[feature_columns]
    y = df[target_column]
    return X, y


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = float(accuracy_score(y_test, predictions))
    f1 = float(f1_score(y_test, predictions))

    joblib.dump(model, "model.joblib")

    metrics = {
        "accuracy": accuracy,
        "f1_score": f1
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Training complete. Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}")
