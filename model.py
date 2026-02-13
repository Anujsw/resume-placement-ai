import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import utils

def train_model():
    # ================= LOAD DATA =================
    if not os.path.exists(utils.DATA_PATH):
        raise FileNotFoundError(f"❌ Dataset not found at {utils.DATA_PATH}")

    df = pd.read_excel(utils.DATA_PATH)
    print("✅ Dataset Loaded Successfully")

    # ================= TARGET COLUMN CHECK =================
    # Normalize column names for check
    # In utils we have TARGET_COL = "Placement_Status"
    # We should verify it exists
    if utils.TARGET_COL not in df.columns:
        # Try to find case-insensitive match
        for col in df.columns:
            if col.lower().replace(" ", "_") in ["placement_status", "placed"]:
                # If found but different casing, maybe rename? 
                # For now let's assume strictness or just fail if not found as 'Placement_Status'
                # But the original code had a search. Let's keep it robust.
                if col != utils.TARGET_COL:
                    df.rename(columns={col: utils.TARGET_COL}, inplace=True)
                break
        else:
             raise ValueError(f"❌ Target column '{utils.TARGET_COL}' not found in dataset")

    # ================= FEATURES =================
    # Drop identifier columns and the target itself from X
    # Ensure we don't try to drop columns that don't exist
    cols_to_drop = [c for c in utils.DROP_COLS if c in df.columns]
    X = df.drop(columns=cols_to_drop + [utils.TARGET_COL])
    y = df[utils.TARGET_COL]

    print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")

    # Identify numerical and categorical columns
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    # ================= PIPELINE =================
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced"
            ))
        ]
    )

    # ================= TRAIN =================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🚀 Training model...")
    model.fit(X_train, y_train)

    # ================= EVALUATION =================
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Training Completed. Accuracy: {acc:.4f}")

    # ================= SAVE MODEL =================
    os.makedirs(utils.MODEL_DIR, exist_ok=True)
    joblib.dump(model, utils.MODEL_PATH)
    print(f"✅ Model saved at: {utils.MODEL_PATH}")

if __name__ == "__main__":
    train_model()
