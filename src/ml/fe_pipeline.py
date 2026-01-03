import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

MAX_SEQ_LENGTH = 20

def label_and_balance(df):
    # Expect label column from synthetic negative sampling (POS-only system)
    if "label" not in df.columns:
        raise ValueError("Dataset must include 'label' column. Expected from synthetic negative sampling.")
    
    high = df[df["label"] == 1].copy()
    low = df[df["label"] == 0].copy()
    
    # Balance to 3:1 ratio if needed
    if len(low) < len(high) * 3:
        low = low.sample(n=len(high) * 3, replace=True, random_state=42).copy()
    elif len(low) > len(high) * 3:
        low = low.sample(n=len(high) * 3, replace=False, random_state=42).copy()
    
    train_df = pd.concat([high, low], ignore_index=True).sample(frac=1, random_state=42)
    return train_df

def encode_ids(train_df, encoders=None):
    if encoders is None:
        encoders = {}
        for col in ["user_id", "product_id"]:
            encoder = LabelEncoder()
            values = train_df[col].astype(str).tolist()
            values.append("unknown")
            encoder.fit(values)
            train_df[f"{col}_encoded"] = encoder.transform(np.where(train_df[col].astype(str).isin(encoder.classes_), train_df[col].astype(str), "unknown"))
            encoders[col] = encoder
    else:
        for col in ["user_id", "product_id"]:
            encoder = encoders[col]
            # Handle unknown values
            known_mask = train_df[col].astype(str).isin(encoder.classes_)
            encoded_values = np.where(known_mask, train_df[col].astype(str), "unknown")
            # If "unknown" is not in classes, use first class as fallback
            if "unknown" not in encoder.classes_:
                encoded_values = np.where(known_mask, encoded_values, encoder.classes_[0])
            train_df[f"{col}_encoded"] = encoder.transform(encoded_values)
    return train_df, encoders

def one_hot_and_columns(train_df, training_columns=None):
    train_df = pd.get_dummies(train_df, columns=["gender", "category"], prefix=["gender", "cat"])
    if training_columns is None:
        training_columns = train_df.drop("label", axis=1).columns if "label" in train_df.columns else train_df.columns
        joblib.dump(training_columns, "training_columns.joblib")
    else:
        # Align columns with training columns (add missing, remove extra)
        for col in training_columns:
            if col not in train_df.columns:
                train_df[col] = 0
        train_df = train_df[[c for c in train_df.columns if c in training_columns or c == "label"]]
    return train_df, training_columns

def scale_and_time_features(train_df, price_scaler=None):
    if price_scaler is None:
        price_scaler = MinMaxScaler()
        train_df["price_scaled"] = price_scaler.fit_transform(train_df[["price"]])
        joblib.dump(price_scaler, "price_scaler.joblib")
    else:
        train_df["price_scaled"] = price_scaler.transform(train_df[["price"]])
    train_df["hour_sin"] = np.sin(2 * np.pi * train_df["hour"] / 24.0)
    train_df["hour_cos"] = np.cos(2 * np.pi * train_df["hour"] / 24.0)
    train_df["day_sin"] = np.sin(2 * np.pi * train_df["day_of_week"] / 7.0)
    train_df["day_cos"] = np.cos(2 * np.pi * train_df["day_of_week"] / 7.0)
    # Add month seasonality features
    if "date" in train_df.columns:
        train_df["date"] = pd.to_datetime(train_df["date"])
        train_df["month"] = train_df["date"].dt.month
    elif "month" not in train_df.columns:
        # Fallback: assume current month if not available
        train_df["month"] = pd.Timestamp.now().month
    train_df["month_sin"] = np.sin(2 * np.pi * train_df["month"] / 12.0)
    train_df["month_cos"] = np.cos(2 * np.pi * train_df["month"] / 12.0)
    return train_df

def prepare_sequences(train_df):
    train_df["date"] = pd.to_datetime(train_df["date"])
    train_df["timestamp"] = (train_df["date"] - train_df["date"].min()).dt.days
    train_df = train_df.sort_values(by=["user_id_encoded", "date"])
    def get_history(series, window=MAX_SEQ_LENGTH):
        hist = []
        out = []
        for v in series:
            out.append(hist[-window:].copy())
            hist.append(v)
        return out
    train_df["product_history"] = train_df.groupby("user_id_encoded")["product_id_encoded"].transform(lambda x: get_history(x) if len(x) > 0 else [[]] * len(x))
    train_df["timestamp_history"] = train_df.groupby("user_id_encoded")["timestamp"].transform(lambda x: get_history(x) if len(x) > 0 else [[]] * len(x))
    def time_diffs(row):
        cur = row["timestamp"]
        hist = row["timestamp_history"]
        return [cur - t for t in hist]
    train_df["time_diff_history"] = train_df.apply(lambda r: time_diffs(r) if len(r["timestamp_history"]) > 0 else [0] * MAX_SEQ_LENGTH, axis=1)
    return train_df

def engineer_advanced_features(train_df, aux_scalers=None, training_stats=None):
    if training_stats is None:
        # Compute from current data
        pop = train_df["product_id_encoded"].value_counts().to_dict()
        act = train_df["user_id_encoded"].value_counts().to_dict()
        train_df["product_popularity"] = train_df["product_id_encoded"].map(pop).fillna(0)
        train_df["user_activity"] = train_df["user_id_encoded"].map(act).fillna(0)
        if "timestamp" in train_df.columns:
            train_df["recency"] = train_df.groupby("user_id_encoded")["timestamp"].diff().fillna(0)
        else:
            train_df["recency"] = 0
    else:
        # Use training statistics
        train_df["product_popularity"] = train_df["product_id_encoded"].map(training_stats.get("product_popularity", {})).fillna(0)
        train_df["user_activity"] = train_df["user_id_encoded"].map(training_stats.get("user_activity", {})).fillna(0)
        train_df["recency"] = 0  # Set to 0 for eval
    
    for col in ["product_popularity", "user_activity", "recency"]:
        train_df[col] = np.clip(train_df[col], 0, None)
        train_df[col] = np.log1p(train_df[col])
    
    if aux_scalers is None:
        scalers = {}
        for col in ["product_popularity", "user_activity", "recency"]:
            sc = MinMaxScaler()
            train_df[col] = sc.fit_transform(train_df[[col]])
            scalers[col] = sc
        joblib.dump(scalers, "aux_scalers.joblib")
    else:
        for col in ["product_popularity", "user_activity", "recency"]:
            sc = aux_scalers[col]
            train_df[col] = sc.transform(train_df[[col]])
    
    return train_df

def split_data(train_df):
    X_train_full, X_temp, y_train_full, y_temp = train_test_split(train_df, train_df["label"], test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    return (X_train_full, y_train_full), (X_val, y_val), (X_test, y_test)
