import os

# ================= PATHS =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

DATA_FILENAME = "Smart_Resume_Placement_Indian_Dataset.xlsx"
DATA_PATH = os.path.join(DATA_DIR, DATA_FILENAME)
MODEL_PATH = os.path.join(MODEL_DIR, "final_model.pkl")

# ================= COLUMNS =================
# Columns to drop during training and inference (Identifiers & High Cardinality)
DROP_COLS = [
    "Student_ID",
    "Full_Name",
    "College_Name",
    "LinkedIn_Profile",
    "GitHub_Profile",
    "Placement_Probability"
]

# Target Variable
TARGET_COL = "Placement_Status"

# Job Role Context
JOB_ROLE_COL_CANDIDATES = ["preferred_job_role", "job_role"]
