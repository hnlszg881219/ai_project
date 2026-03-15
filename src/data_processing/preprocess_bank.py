import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

def load_data(path):
    """加载原始数据"""
    df = pd.read_csv(path, sep=';')
    return df


def clean_data(df):
    """处理缺失值"""
    df = df.fillna("unknown")
    return df


def encode_features(df):
    """类别变量编码"""
    categorical_cols = [
        "job", "marital", "education",
        "housing", "loan", "contact"
    ]
    df = pd.get_dummies(df, columns=categorical_cols)

    return df


def scale_features(df):
    """数值特征标准化"""
    numeric_cols = ["age", "balance", "duration", "campaign"]

    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df


def split_data(df):
    X = df.drop("y", axis=1)
    y = df["y"].map({"yes": 1, "no": 0})
    return train_test_split(X, y, test_size=0.2, random_state=42)


def save_data(X_train, X_test, y_train, y_test):
    train = X_train.copy()
    train["y"] = y_train

    test = X_test.copy()
    test["y"] = y_test
    train.to_csv(ROOT_DIR / "data" / "processed" /  "bank_train.csv", index=False)
    test.to_csv(ROOT_DIR / "data" / "processed" / "bank_test.csv", index=False)


def run_pipeline():
    df = load_data(ROOT_DIR / "data" / "raw" / "bank_marketing" / "data.csv")
    df = clean_data(df)
    df = encode_features(df)
    df = scale_features(df)
    df = convert(df)

    X_train, X_test, y_train, y_test = split_data(df)

    save_data(X_train, X_test, y_train, y_test)

def convert(df):
    df["default"] = df["default"].map({"yes": 1, "no": 0})
    month_map = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4,
        "may": 5, "jun": 6, "jul": 7, "aug": 8,
        "sep": 9, "oct": 10, "nov": 11, "dec": 12
    }
    df["month"] = df["month"].map(month_map)

    status_map = {
        "success": 1,
        "failure": 2,
        "unknown": 0,
        "other": 3
    }

    df["poutcome"] = df["poutcome"].map(status_map)

    return df

if __name__ == "__main__":
    run_pipeline()