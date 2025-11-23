import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import os

def train_and_save_model(new_data_path=None):
    """
    Train and save the ML model and encoders.
    Supports incremental learning by merging new data with old training data.
    """
    TRAINING_DATA_PATH = "ml_training/training_data.csv"
    MODEL_OUTPUT_DIR = "ml_training/model_outputs"

    # Create output directory if it doesn’t exist
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

    # Load new data
    if new_data_path:
        new_data = pd.read_csv(new_data_path)
        print(f"📥 Loaded new training data from: {new_data_path}")
    else:
        raise ValueError("No new training data provided.")

    # If existing data is present, merge with it
    if os.path.exists(TRAINING_DATA_PATH):
        old_data = pd.read_csv(TRAINING_DATA_PATH)
        print(f"📂 Found existing training data with {len(old_data)} rows.")
        training_data = pd.concat([old_data, new_data], ignore_index=True).drop_duplicates()
        print(f"🔁 Merged training data now has {len(training_data)} rows.")
    else:
        print("🆕 No existing training data found. Starting fresh.")
        training_data = new_data

    # Save merged data
    training_data.to_csv(TRAINING_DATA_PATH, index=False)
    print("💾 Updated training data saved to:", TRAINING_DATA_PATH)

    # Encoding categorical columns
    enc_sector = LabelEncoder()
    enc_region = LabelEncoder()
    enc_credit = LabelEncoder()

    training_data["sector_enc"] = enc_sector.fit_transform(training_data["sector"])
    training_data["region_enc"] = enc_region.fit_transform(training_data["region"])
    training_data["credit_enc"] = enc_credit.fit_transform(training_data["credit_rating"])

    df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()
    df = df.rename(columns={"loanamount": "loanAmount"})  # keep same naming for consistency

    # Train model
    X = training_data[["sector_enc", "region_enc", "credit_enc"]]
    y = training_data["risk_score"]

    model = RandomForestRegressor(random_state=42)
    model.fit(X, y)
    print("🤖 Model retrained successfully on updated dataset!")

    # Save model and encoders
    joblib.dump(model, os.path.join(MODEL_OUTPUT_DIR, "risk_model.pkl"))
    joblib.dump(enc_sector, os.path.join(MODEL_OUTPUT_DIR, "enc_sector.pkl"))
    joblib.dump(enc_region, os.path.join(MODEL_OUTPUT_DIR, "enc_region.pkl"))
    joblib.dump(enc_credit, os.path.join(MODEL_OUTPUT_DIR, "enc_credit.pkl"))

    print("✅ Model and encoders saved successfully.")
