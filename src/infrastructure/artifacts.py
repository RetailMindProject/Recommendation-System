import joblib
import tensorflow as tf
import os
from src.ml.custom_layers import TimeDecayAttentionLayer
from src.ml.config import MODEL_VERSION

model = None
encoders = None
training_columns = None
price_scaler = None
aux_scalers = {}
model_version_loaded = None

def reload_artifacts():
    global model, encoders, training_columns, price_scaler, aux_scalers, model_version_loaded
    model = tf.keras.models.load_model(
        "final_recommendation_model.keras",
        custom_objects={"TimeDecayAttentionLayer": TimeDecayAttentionLayer}
    )
    
    # Check model version compatibility
    # Verify numerical_features input shape matches expected (10 features for v2/v3)
    numerical_input = [inp for inp in model.inputs if inp.name == "numerical_features"][0]
    expected_features = 10  # v2/v3: price, hour_sin, hour_cos, day_sin, day_cos, month_sin, month_cos, pop, act, rec
    actual_features = numerical_input.shape[-1]
    if actual_features != expected_features:
        raise ValueError(
            f"Model version mismatch: Expected {expected_features} numerical features (v2/v3), "
            f"but model has {actual_features}. "
            f"Please retrain with MODEL_VERSION={MODEL_VERSION}."
        )
    
    encoders = joblib.load("encoders.joblib")
    training_columns = joblib.load("training_columns.joblib")
    price_scaler = joblib.load("price_scaler.joblib")
    try:
        aux_scalers = joblib.load("aux_scalers.joblib")
    except:
        aux_scalers = {}
    
    # Try to load model version from metadata if available
    try:
        model_version_loaded = MODEL_VERSION  # Assume current version if loading succeeds
    except:
        model_version_loaded = None

reload_artifacts()
