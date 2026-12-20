"""
End-to-end Pipeline Runner for Student Mental Burnout Project.
Executes data ingestion, data cleaning, model training, evaluation, and pipeline verification.
Usage:
    python run_pipeline.py
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import clean_dataset, load_clean_data
from src.train import train_and_evaluate_models
from src.predictor import predict_burnout, generate_recommendations


def main():
    print("=" * 70)
    print("  STUDENT MENTAL BURNOUT PREDICTION & ANALYSIS - PIPELINE RUNNER")
    print("=" * 70)

    # Step 1: Clean and Prepare Dataset
    print("\n[Step 1/4] Cleaning & preparing dataset...")
    df_clean, clean_report = clean_dataset()
    print(f" -> Raw Records: {clean_report['raw_rows']}")
    print(f" -> Clean Records: {clean_report['clean_rows']}")
    print(f" -> Duplicates Removed: {clean_report['duplicates_removed']}")
    print(f" -> Imputed Features: {clean_report['imputed_features']}")
    print(f" -> Total Remaining Nulls: {clean_report['clean_missing_total']}")

    # Step 2: Train and Compare ML Models
    print("\n[Step 2/4] Training and evaluating ML models...")
    metrics = train_and_evaluate_models()
    print(f" -> Winning Model: {metrics['best_model_name']}")
    print(f" -> Out-of-Sample Test Accuracy: {metrics['test_accuracy'] * 100:.2f}%")
    print(f" -> Out-of-Sample Macro F1 Score: {metrics['test_f1_macro']:.4f}")

    print("\n   Candidate Model Comparison:")
    for model_name, res in metrics["comparison_table"].items():
        print(f"    * {model_name:<34} | Test Acc: {res['test_accuracy']*100:.1f}% | CV F1: {res['cv_f1_mean']:.3f} (+/- {res['cv_f1_std']:.3f})")

    # Step 3: Run Inference Validation Check
    print("\n[Step 3/4] Testing real-time prediction engine...")
    sample_student = {
        "Age": 21,
        "Gender": "Female",
        "Academic_Level": "Undergraduate",
        "Study_Hours_Per_Day": 9.5,
        "Sleep_Hours_Per_Day": 4.5,
        "Academic_Pressure": 5,
        "Financial_Stress": 4,
        "Social_Support": "Low",
        "Physical_Activity_Hours_Per_Week": 1.0,
        "Screen_Time_Hours_Per_Day": 8.0,
        "Mental_Health_History": "Yes",
        "Extracurricular_Involvement": "Low",
    }
    result = predict_burnout(sample_student)
    recs = generate_recommendations(sample_student, result)
    print(f" -> Sample Student Prediction: {result['predicted_class']} Risk (Score: {result['composite_risk_score']}/100)")
    print(f" -> Class Probabilities: {result['probabilities']}")
    print(f" -> Stress Flags Detected: {len(recs['critical_flags'])}")

    # Step 4: Verification Complete
    print("\n[Step 4/4] Pipeline completed successfully!")
    print("=" * 70)
    print("  You can now launch the web dashboard using:")
    print("      streamlit run app.py")
    print("=" * 70)


if __name__ == "__main__":
    main()
