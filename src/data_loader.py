"""
Data Loader & Preprocessing Module for Student Mental Burnout Project.
Handles synthetic data generation, raw data ingestion, missing value imputation,
duplicate removal, and clean dataset persistence.
"""

from pathlib import Path
import numpy as np
import pandas as pd

RAW_DATA_PATH = Path("data/raw/student_burnout_raw.csv")
PROCESSED_DATA_PATH = Path("data/processed/student_burnout_clean.csv")


def generate_synthetic_dataset(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    """
    Generates a realistic student mental health & burnout dataset grounded
    in empirical relationships between academic pressure, sleep deprivation,
    social support, lifestyle, and mental health indicators.
    """
    np.random.seed(random_state)

    student_ids = [f"STU_{1000 + i}" for i in range(n_samples)]
    ages = np.random.choice(range(17, 27), size=n_samples, p=[0.10, 0.18, 0.22, 0.20, 0.12, 0.08, 0.04, 0.03, 0.02, 0.01])
    genders = np.random.choice(["Female", "Male", "Non-Binary"], size=n_samples, p=[0.50, 0.46, 0.04])
    academic_levels = np.random.choice(["High School", "Undergraduate", "Postgraduate"], size=n_samples, p=[0.20, 0.65, 0.15])

    # Core continuous and discrete lifestyle metrics
    study_hours = np.round(np.clip(np.random.normal(loc=5.8, scale=2.3, size=n_samples), 1.0, 14.0), 1)
    sleep_hours = np.round(np.clip(np.random.normal(loc=6.4, scale=1.4, size=n_samples), 3.0, 10.0), 1)
    academic_pressure = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.10, 0.20, 0.30, 0.25, 0.15])
    financial_stress = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.15, 0.25, 0.28, 0.20, 0.12])
    social_support = np.random.choice(["Low", "Medium", "High"], size=n_samples, p=[0.28, 0.44, 0.28])
    physical_activity = np.round(np.clip(np.random.gamma(shape=2.5, scale=1.5, size=n_samples), 0.0, 14.0), 1)
    screen_time = np.round(np.clip(np.random.normal(loc=5.5, scale=1.8, size=n_samples), 1.0, 12.0), 1)
    mental_health_history = np.random.choice(["Yes", "No"], size=n_samples, p=[0.25, 0.75])
    extracurricular = np.random.choice(["Low", "Moderate", "High"], size=n_samples, p=[0.35, 0.45, 0.20])

    # Map categorical support for realistic latent score calculation
    support_weights = {"Low": 0.0, "Medium": 1.0, "High": 2.2}
    history_weights = {"Yes": 1.5, "No": 0.0}

    latent_scores = []
    burnout_risk_labels = []

    for i in range(n_samples):
        sup_val = support_weights[social_support[i]]
        hist_val = history_weights[mental_health_history[i]]

        # Latent score combining workload, pressure, sleep deficit, and coping buffers
        score = (
            2.1 * academic_pressure[i]
            + 1.4 * financial_stress[i]
            + 0.55 * study_hours[i]
            - 1.55 * sleep_hours[i]
            - 1.1 * sup_val
            - 0.35 * physical_activity[i]
            + 0.4 * screen_time[i]
            + hist_val
            + np.random.normal(loc=0.0, scale=1.4)
        )
        latent_scores.append(score)

    latent_scores = np.array(latent_scores)
    # Calibrate percentiles for realistic class balance: ~32% Low, 38% Medium, 30% High
    p33 = np.percentile(latent_scores, 33)
    p70 = np.percentile(latent_scores, 70)

    for s in latent_scores:
        if s < p33:
            burnout_risk_labels.append("Low")
        elif s < p70:
            burnout_risk_labels.append("Medium")
        else:
            burnout_risk_labels.append("High")

    df = pd.DataFrame({
        "Student_ID": student_ids,
        "Age": ages,
        "Gender": genders,
        "Academic_Level": academic_levels,
        "Study_Hours_Per_Day": study_hours,
        "Sleep_Hours_Per_Day": sleep_hours,
        "Academic_Pressure": academic_pressure,
        "Financial_Stress": financial_stress,
        "Social_Support": social_support,
        "Physical_Activity_Hours_Per_Week": physical_activity,
        "Screen_Time_Hours_Per_Day": screen_time,
        "Mental_Health_History": mental_health_history,
        "Extracurricular_Involvement": extracurricular,
        "Burnout_Risk": burnout_risk_labels,
    })

    # Inject realistic real-world noise: missing values (approx 2% per column in select features)
    rng = np.random.default_rng(random_state)
    for col in ["Sleep_Hours_Per_Day", "Financial_Stress", "Social_Support", "Physical_Activity_Hours_Per_Week"]:
        mask = rng.random(n_samples) < 0.02
        df.loc[mask, col] = np.nan

    # Inject 15 duplicate rows to demonstrate clean-up
    duplicates = df.sample(n=15, random_state=random_state)
    df = pd.concat([df, duplicates], ignore_index=True)

    # Save to data/raw
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"[DataLoader] Generated synthetic dataset with {len(df)} rows at {RAW_DATA_PATH}")
    return df


def load_raw_data() -> pd.DataFrame:
    """Loads raw dataset from disk, generating it if absent."""
    if not RAW_DATA_PATH.exists():
        return generate_synthetic_dataset()
    return pd.read_csv(RAW_DATA_PATH)


def clean_dataset(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Cleans raw dataset by:
    1. Tracking and removing duplicate student records.
    2. Trimming strings and formatting categorical columns.
    3. Imputing missing numerical values with median.
    4. Imputing missing categorical values with mode.
    5. Validating logical value boundaries.
    6. Persisting cleaned data to PROCESSED_DATA_PATH.

    Returns:
        (clean_df, cleaning_report_dict)
    """
    if df is None:
        df = load_raw_data()

    raw_count = len(df)
    missing_before = df.isnull().sum().to_dict()

    # Step 1: Remove exact duplicates
    df_clean = df.drop_duplicates().copy()
    duplicates_removed = raw_count - len(df_clean)

    # Also handle duplicates in Student_ID if any
    df_clean = df_clean.drop_duplicates(subset=["Student_ID"], keep="first")

    # Step 2: Clean and trim text / categorical columns
    categorical_cols = [
        "Gender",
        "Academic_Level",
        "Social_Support",
        "Mental_Health_History",
        "Extracurricular_Involvement",
        "Burnout_Risk",
    ]
    for col in categorical_cols:
        if col in df_clean.columns and df_clean[col].dtype == object:
            df_clean[col] = df_clean[col].astype(str).str.strip().str.title()
            df_clean[col] = df_clean[col].replace("Nan", np.nan)

    # Step 3: Impute missing numerical columns with median
    numerical_cols = [
        "Age",
        "Study_Hours_Per_Day",
        "Sleep_Hours_Per_Day",
        "Academic_Pressure",
        "Financial_Stress",
        "Physical_Activity_Hours_Per_Week",
        "Screen_Time_Hours_Per_Day",
    ]
    imputed_counts = {}
    for col in numerical_cols:
        if col in df_clean.columns:
            n_missing = int(df_clean[col].isnull().sum())
            if n_missing > 0:
                median_val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(median_val)
                imputed_counts[col] = n_missing

    # Step 4: Impute missing categorical columns with mode
    for col in categorical_cols:
        if col in df_clean.columns:
            n_missing = int(df_clean[col].isnull().sum())
            if n_missing > 0:
                mode_val = df_clean[col].mode()[0]
                df_clean[col] = df_clean[col].fillna(mode_val)
                imputed_counts[col] = n_missing

    # Step 5: Logical bounds validation
    df_clean["Age"] = df_clean["Age"].clip(lower=15, upper=40).astype(int)
    df_clean["Study_Hours_Per_Day"] = df_clean["Study_Hours_Per_Day"].clip(lower=0.5, upper=16.0)
    df_clean["Sleep_Hours_Per_Day"] = df_clean["Sleep_Hours_Per_Day"].clip(lower=2.0, upper=12.0)
    df_clean["Academic_Pressure"] = df_clean["Academic_Pressure"].clip(lower=1, upper=5).astype(int)
    df_clean["Financial_Stress"] = df_clean["Financial_Stress"].clip(lower=1, upper=5).astype(int)
    df_clean["Physical_Activity_Hours_Per_Week"] = df_clean["Physical_Activity_Hours_Per_Week"].clip(lower=0.0, upper=24.0)
    df_clean["Screen_Time_Hours_Per_Day"] = df_clean["Screen_Time_Hours_Per_Day"].clip(lower=0.5, upper=16.0)

    # Save cleaned dataset
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_DATA_PATH, index=False)

    report = {
        "raw_rows": raw_count,
        "clean_rows": len(df_clean),
        "duplicates_removed": duplicates_removed,
        "missing_before": missing_before,
        "imputed_features": imputed_counts,
        "clean_missing_total": int(df_clean.isnull().sum().sum()),
    }

    print(f"[DataLoader] Cleaned dataset saved with {len(df_clean)} rows at {PROCESSED_DATA_PATH}")
    return df_clean, report


def load_clean_data() -> pd.DataFrame:
    """Loads cleaned processed dataset; runs pipeline if not present."""
    if not PROCESSED_DATA_PATH.exists():
        df_clean, _ = clean_dataset()
        return df_clean
    return pd.read_csv(PROCESSED_DATA_PATH)
