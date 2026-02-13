from flask import Flask, render_template, request, send_file, redirect, url_for
import pandas as pd
import joblib
import os
import io
import utils

app = Flask(__name__)
app.secret_key = "supersecretkey"  # Needed for flash messages if we add them, or session

# ================= LOAD MODEL =================
model = None
if os.path.exists(utils.MODEL_PATH):
    try:
        model = joblib.load(utils.MODEL_PATH)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
else:
    print(f"❌ Model not found at {utils.MODEL_PATH}. Please run 'python model.py' first.")

# ================= GLOBAL STATE =================
# In a production app, use a database or Redis.
# For this local prototype, we'll use a dictionary to simulate session/cache.
# We'll use a simple global object pattern.
class DataCache:
    def __init__(self):
        self.df = None
        self.results = None
        self.selected = None
        self.job_roles = []
        self.branches = []

cache = DataCache()

@app.route("/", methods=["GET", "POST"])
def index():
    # Initialize view variables
    results = cache.results
    job_roles = cache.job_roles
    branches = cache.branches
    selected_role = "All"
    selected_branches = []
    
    # Check if model is loaded. If not, try reloading (in case training finished)
    global model
    if model is None and os.path.exists(utils.MODEL_PATH):
        model = joblib.load(utils.MODEL_PATH)

    if request.method == "POST":
        selected_role = request.form.get("job_role", "All")
        selected_branches = request.form.getlist("branch")
        try:
            vacant_seats = int(request.form.get("vacant_seats", 5))
        except ValueError:
            vacant_seats = 5

        # ================= LOAD DATASET =================
        if "dataset" in request.files and request.files["dataset"].filename != "":
            try:
                cache.df = pd.read_excel(request.files["dataset"])
                # Extract initial dropdown options
                if cache.df is not None and not cache.df.empty:
                    # Detect Job Role Column
                    job_role_col = None
                    for col in cache.df.columns:
                        if col.lower().replace(" ", "_") in utils.JOB_ROLE_COL_CANDIDATES:
                            job_role_col = col
                            break
                    
                    if job_role_col:
                        cache.job_roles = ["All"] + sorted(cache.df[job_role_col].dropna().unique().tolist())
                    
                    if "Branch" in cache.df.columns:
                        cache.branches = sorted(cache.df["Branch"].dropna().unique().tolist())
                        
            except Exception as e:
                return f"❌ Error processing dataset: {e}"

        if cache.df is None:
             return render_template(
                "index.html",
                results=None,
                job_roles=[],
                branches=[],
                selected_role="All",
                selected_branches=[],
                error="Please upload a dataset first."
            )

        df = cache.df.copy()
        
        # ================= PROCESSING & FILTERING =================
        # 1. Identify Job Role Column again (or store it)
        job_role_col = None
        for col in df.columns:
             if col.lower().replace(" ", "_") in utils.JOB_ROLE_COL_CANDIDATES:
                job_role_col = col
                break
        
        if not job_role_col:
            return "❌ 'Job Role' column (e.g., 'Preferred Job Role') not found in dataset."

        # 2. Filter
        if selected_role != "All":
            df = df[df[job_role_col] == selected_role]

        if selected_branches:
            if "Branch" in df.columns:
                 df = df[df["Branch"].isin(selected_branches)]

        if df.empty:
            cache.results = pd.DataFrame()
            return render_template(
                "index.html",
                results=pd.DataFrame(),
                job_roles=cache.job_roles,
                branches=cache.branches,
                selected_role=selected_role,
                selected_branches=selected_branches
            )

        # ================= ML PREDICTION =================
        if model:
             # Prepare features
             # Drop identifier columns and 'Placement_Status' if present
             cols_to_drop = [c for c in utils.DROP_COLS if c in df.columns]
             if utils.TARGET_COL in df.columns:
                 cols_to_drop.append(utils.TARGET_COL)
             
             X = df.drop(columns=cols_to_drop)
             
             try:
                 probs = model.predict_proba(X)[:, 1] * 100
                 df["Predicted_Probability"] = probs
             except Exception as e:
                 return f"❌ Prediction Error: {e}. Check if dataset features match model requirements."

             # ================= RANKING =================
             df = df.sort_values("Predicted_Probability", ascending=False).reset_index(drop=True)
             df["Rank"] = df.index + 1
             df["Recommendation"] = "Waitlist"
             df.loc[:vacant_seats - 1, "Recommendation"] = "Select"

             df["Explanation"] = df["Recommendation"].apply(
                lambda x: "Strong academic & skill profile"
                if x == "Select"
                else "Lower probability compared to selected candidates"
             )
        else:
            return "❌ Model not loaded. Prediction cannot be performed."

        cache.results = df
        cache.selected = df[df["Recommendation"] == "Select"]
        results = df

        # Update lists in case they changed (dynamic) - mostly for the view
        job_roles = cache.job_roles
        branches = cache.branches

    return render_template(
        "index.html",
        results=results,
        job_roles=job_roles,
        branches=branches,
        selected_role=selected_role,
        selected_branches=selected_branches
    )


@app.route("/download")
def download():
    if cache.selected is None or cache.selected.empty:
        return redirect(url_for("index"))

    buffer = io.BytesIO()
    cache.selected.to_excel(buffer, index=False)
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="selected_candidates.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

if __name__ == "__main__":
    app.run(debug=True)
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
