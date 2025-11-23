from .ml_model_loader import predict_risk_from_uploaded_data

def predict_risk(file_path):
    """
    Predicts risk using the ML model from ml_model_loader.
    Automatically retrains if unseen labels appear.
    Returns a DataFrame containing predictions for all loans.
    """
    df = predict_risk_from_uploaded_data(file_path)
    return df
