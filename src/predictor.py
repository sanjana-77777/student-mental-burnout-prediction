"""
Inference & Personalized Wellness Recommendation Engine.
Performs real-time burnout classification on individual student profiles,
computes risk probability distributions, and provides actionable coping recommendations.
"""

from pathlib import Path
import json
import joblib
import pandas as pd

PIPELINE_PATH = Path("models/burnout_pipeline.joblib")
METRICS_PATH = Path("models/model_metrics.json")


def load_predictor():
    """Loads the serialized pipeline and metadata."""
    if not PIPELINE_PATH.exists():
        from src.train import train_and_evaluate_models
        train_and_evaluate_models()
    
    pipeline = joblib.load(PIPELINE_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return pipeline, metrics


def predict_burnout(student_dict: dict) -> dict:
    """
    Given a single student's attribute dictionary, returns:
    - predicted_class: 'Low', 'Medium', or 'High'
    - probabilities: dict of class -> probability
    - composite_risk_score: 0-100 score reflecting risk severity
    """
    pipeline, metrics = load_predictor()
    input_df = pd.DataFrame([student_dict])
    
    predicted_class = pipeline.predict(input_df)[0]
    classes = list(pipeline.classes_)
    
    probs = {}
    if hasattr(pipeline, "predict_proba"):
        raw_probs = pipeline.predict_proba(input_df)[0]
        for cls_name, prob in zip(classes, raw_probs):
            probs[cls_name] = round(float(prob), 4)
    else:
        probs = {cls_name: (1.0 if cls_name == predicted_class else 0.0) for cls_name in classes}

    # Calculate 0-100 composite burnout risk index
    # Low weight: 0.1, Medium: 0.5, High: 1.0
    p_low = probs.get("Low", 0.0)
    p_med = probs.get("Medium", 0.0)
    p_high = probs.get("High", 0.0)
    composite_score = round(float((p_low * 15.0) + (p_med * 55.0) + (p_high * 95.0)), 1)
    composite_score = max(5.0, min(99.0, composite_score))

    return {
        "predicted_class": predicted_class,
        "probabilities": probs,
        "composite_risk_score": composite_score,
        "model_used": metrics.get("best_model_name", "Trained ML Model"),
    }


def generate_recommendations(student_dict: dict, prediction_result: dict) -> dict:
    """
    Produces evidence-based, customized self-care recommendations
    and identifies contributing risk flags based on user input.
    """
    risk_level = prediction_result["predicted_class"]
    study_hrs = float(student_dict.get("Study_Hours_Per_Day", 6))
    sleep_hrs = float(student_dict.get("Sleep_Hours_Per_Day", 7))
    acad_pressure = int(student_dict.get("Academic_Pressure", 3))
    fin_stress = int(student_dict.get("Financial_Stress", 3))
    social_sup = str(student_dict.get("Social_Support", "Medium"))
    phys_act = float(student_dict.get("Physical_Activity_Hours_Per_Week", 3))
    screen_time = float(student_dict.get("Screen_Time_Hours_Per_Day", 5))
    prior_mental_health = str(student_dict.get("Mental_Health_History", "No"))

    critical_flags = []
    protective_factors = []
    immediate_actions = []
    lifestyle_adjustments = []

    # Flag evaluations
    if sleep_hrs < 6.0:
        critical_flags.append(f"Sleep Deficit: Sleeping {sleep_hrs:.1f} hrs/day (Recommended: 7-9 hrs). Sleep deprivation sharply increases cortisol and emotional exhaustion.")
        immediate_actions.append("Establish a non-negotiable bedtime tonight; avoid screens 45 minutes prior to sleep.")
    elif sleep_hrs >= 7.5:
        protective_factors.append(f"Healthy Sleep Duration: {sleep_hrs:.1f} hrs/day protects cognitive focus and emotional regulation.")

    if study_hrs >= 8.0:
        critical_flags.append(f"Heavy Study Load: {study_hrs:.1f} hrs/day without regular restorative downtime risks cognitive fatigue.")
        lifestyle_adjustments.append("Implement the Pomodoro technique (50 min study, 10 min break) to limit continuous mental depletion.")
    elif study_hrs <= 5.0:
        protective_factors.append(f"Moderate Academic Workload: {study_hrs:.1f} hrs/day provides room for work-life balance.")

    if acad_pressure >= 4:
        critical_flags.append(f"Elevated Academic Pressure (Rated {acad_pressure}/5): Feeling high academic burden without sufficient coping outlets.")
        immediate_actions.append("Break down upcoming deadlines using the Eisenhower Matrix (urgent vs. important) and communicate with course advisors.")

    if fin_stress >= 4:
        critical_flags.append(f"Financial Pressure (Rated {fin_stress}/5): Monetary anxiety significantly compounds academic stress.")
        lifestyle_adjustments.append("Consult university student financial counseling or student emergency fund services.")

    if social_sup == "Low":
        critical_flags.append("Limited Social Support: Isolation is one of the strongest multipliers of acute mental burnout.")
        immediate_actions.append("Reach out to a trusted peer, family member, or campus community group today.")
    elif social_sup == "High":
        protective_factors.append("Strong Social Support System: Trusted peers and family serve as a vital emotional buffer.")

    if phys_act < 2.0:
        critical_flags.append(f"Low Physical Activity ({phys_act:.1f} hrs/week): A sedentary routine impedes neurochemical stress recovery.")
        lifestyle_adjustments.append("Integrate 20-30 minutes of brisk walking or light exercise 3-4 days a week.")
    else:
        protective_factors.append(f"Regular Exercise ({phys_act:.1f} hrs/week): Physical activity stimulates endorphins and relieves tension.")

    if screen_time >= 8.0:
        critical_flags.append(f"High Digital Screen Time ({screen_time:.1f} hrs/day): Excessive screen exposure strains focus and interferes with circadian rhythms.")
        lifestyle_adjustments.append("Try a 'Digital Sundown': turn off entertainment screens 1 hour before sleep.")

    if prior_mental_health == "Yes":
        critical_flags.append("Past Mental Health Challenges: Prior episodes indicate a higher vulnerability to recurring stress spikes.")

    # High-level summary text
    if risk_level == "High":
        summary = (
            "🚨 **Urgent Intervention Advised**: The current profile exhibits multiple compounding stressors "
            "(elevated pressure, sleep shortage, or social isolation). It is strongly recommended to immediately "
            "reduce non-critical commitments, practice structured rest, and consider speaking with a student mental health counselor."
        )
    elif risk_level == "Medium":
        summary = (
            "⚠️ **Pre-Burnout Warning Zone**: The student is managing moderate stress, but early signs of fatigue "
            "and lifestyle imbalances are present. Small preventative adjustments now (protecting sleep, delegating tasks, "
            "scheduling breaks) can prevent transition into severe burnout."
        )
    else:
        summary = (
            "✅ **Healthy & Resilient Profile**: The current routine shows a well-maintained balance with sufficient "
            "sleep, healthy study pacing, and protective coping factors. Continue these positive habits!"
        )

    # Fallback recommendations if student has no flags
    if not immediate_actions:
        immediate_actions.append("Keep maintaining your consistent daily routines and take brief relaxation breaks during study sessions.")
    if not lifestyle_adjustments:
        lifestyle_adjustments.append("Periodically review your workload ahead of midterms and finals to stay proactive.")

    return {
        "summary": summary,
        "critical_flags": critical_flags,
        "protective_factors": protective_factors,
        "immediate_actions": immediate_actions,
        "lifestyle_adjustments": lifestyle_adjustments,
    }
