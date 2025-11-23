import joblib
import pandas as pd
import numpy as np
from ml_training.train_model import train_and_save_model

def safe_transform(encoder, values):
    """
    Safely transforms categorical labels using a fitted LabelEncoder.
    Unseen labels are added dynamically before transforming.
    """
    try:
        return encoder.transform(values)
    except ValueError:
        unseen_labels = [v for v in values if v not in encoder.classes_]
        if unseen_labels:
            print(f"⚠️ Unseen labels found: {unseen_labels}")
            encoder.classes_ = np.concatenate([encoder.classes_, unseen_labels])
        return encoder.transform(values)

# Define constants
MODEL_PATH = "ml_training/model_outputs/risk_model.pkl"
ENC_SECTOR_PATH = "ml_training/model_outputs/enc_sector.pkl"
ENC_REGION_PATH = "ml_training/model_outputs/enc_region.pkl"
ENC_CREDIT_PATH = "ml_training/model_outputs/enc_credit.pkl"

# Declare globals (initialize as None first)
model = None
enc_sector = None
enc_region = None
enc_credit = None

# 🔹 Load model and encoders safely
def load_model_and_encoders():
    global model, enc_sector, enc_region, enc_credit
    try:
        model = joblib.load(MODEL_PATH)
        enc_sector = joblib.load(ENC_SECTOR_PATH)
        enc_region = joblib.load(ENC_REGION_PATH)
        enc_credit = joblib.load(ENC_CREDIT_PATH)
        print("✅ Model and encoders loaded successfully.")
    except FileNotFoundError as e:
        print(f"⚠️ Missing file: {e.filename}")
        model = None
        enc_sector = None
        enc_region = None
        enc_credit = None
    except Exception as e:
        print(f"⚠️ Failed to load model or encoders: {e}")
        model = None
        enc_sector = None
        enc_region = None
        enc_credit = None


# Load at startup
load_model_and_encoders()

def predict_risk_from_uploaded_data(csv_path):
    """
    Predicts risk for uploaded portfolio CSV.
    Automatically retrains model if unseen categories appear.
    Returns a cleaned DataFrame ready for results display.
    """
    global model, enc_sector, enc_region, enc_credit

    # Load and normalize CSV
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()

    # Standardize expected column names
    rename_map = {
        "loanid": "loanId",
        "borrower": "borrower",
        "sector": "sector",
        "region": "region",
        "creditrating": "creditRating",
        "loanamount": "loanAmount"
    }
    df.rename(columns=rename_map, inplace=True)

    # Ensure required columns exist
    required_cols = ["sector", "region", "creditRating", "loanAmount"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Convert loanAmount safely to float
    df["loanAmount"] = (
        df["loanAmount"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    # Encode categorical columns safely
    try:
        sector_encoded = safe_transform(enc_sector, df["sector"])
        region_encoded = safe_transform(enc_region, df["region"])
        credit_encoded = safe_transform(enc_credit, df["creditRating"])
    except Exception as e:
        print("🔄 Unseen categories detected — retraining model...")
        train_and_save_model(csv_path)
        load_model_and_encoders()
        return predict_risk_from_uploaded_data(csv_path)

    # ✅ Create feature DataFrame
    X_new = pd.DataFrame({
        "sector_enc": sector_encoded,
        "region_enc": region_encoded,
        "credit_enc": credit_encoded,
        "loanAmount": df["loanAmount"]
    })

    # ✅ Align features automatically with the model’s expected input
    try:
        if hasattr(model, "feature_names_in_"):
            expected_features = list(model.feature_names_in_)
            X_new = X_new[[col for col in expected_features if col in X_new.columns]]
        else:
            print("⚠️ Model missing feature_names_in_; using available columns as-is.")
    except Exception as e:
        print(f"⚠️ Feature alignment failed: {e}")

    # ✅ Predict safely
    try:
        df["predicted_risk_score"] = model.predict(X_new)
    except Exception as e:
        print(f"⚠️ Model prediction failed: {e}")
        raise

    # Derived metrics
    df["estimated_emissions"] = df["loanAmount"] * (1 + df["predicted_risk_score"]) * 0.1
    df["estimated_loss"] = df["loanAmount"] * df["predicted_risk_score"] * 0.05

    # Risk category mapping
    df["risk_category"] = df["predicted_risk_score"].apply(
        lambda x: "Low Risk" if x < 0.3 else ("Medium Risk" if x < 0.6 else "High Risk")
    )

    # Select clean columns for display
    display_cols = [
        "loanId", "borrower", "sector", "region", "creditRating",
        "loanAmount", "predicted_risk_score", "risk_category",
        "estimated_emissions", "estimated_loss"
    ]
    df = df[display_cols].copy()

    # Round for better table readability
    df["predicted_risk_score"] = df["predicted_risk_score"].round(2)
    df["estimated_emissions"] = df["estimated_emissions"].round(2)
    df["estimated_loss"] = df["estimated_loss"].round(2)

    print("✅ Prediction completed successfully.")
    print(df.head())

    return df
