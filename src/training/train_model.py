import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

def load_data():

    train = pd.read_csv(ROOT_DIR / "data" / "processed" / "bank_train.csv")

    X = train.drop("y", axis=1)
    y = train["y"]

    return X, y


def train_model(X, y):

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10
    )

    model.fit(X, y)

    return model


def evaluate(model):

    test = pd.read_csv(ROOT_DIR / "data" / "processed" / "bank_test.csv")

    X_test = test.drop("y", axis=1)
    y_test = test["y"]

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    print("accuracy:", acc)


def save_model(model):

    joblib.dump(model, ROOT_DIR / "models" /"bank_model.pkl")


def main():

    X, y = load_data()

    model = train_model(X, y)

    evaluate(model)

    save_model(model)


if __name__ == "__main__":
    main()