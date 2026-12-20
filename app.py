"""
Streamlit Web Application: Student Mental Burnout Prediction & Analysis.
Interactive dashboard for EDA, real-time risk prediction, ML model diagnostics,
and personalized mental wellness recommendations.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_loader import clean_dataset, load_clean_data, load_raw_data
from src.eda import (
    BURNOUT_ORDER,
    BURNOUT_PALETTE,
    get_eda_summary_statistics,
    plot_burnout_distribution,
    plot_correlation_heatmap,
    plot_lifestyle_impact,
    plot_pressure_and_stress,
    plot_social_support_impact,
    plot_study_vs_sleep,
)
from src.predictor import generate_recommendations, predict_burnout
from src.train import METRICS_PATH, PIPELINE_PATH, train_and_evaluate_models

# Page Configuration
st.set_page_config(
    page_title="Student Mental Burnout Prediction & Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4b5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1e293b;
    }
    .metric-lbl {
        font-size: 0.85rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .badge-low {
        background-color: #d1fae5;
        color: #065f46;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-med {
        background-color: #fef3c7;
        color: #92400e;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-high {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    .card-box {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_clean_data():
    return load_clean_data()


@st.cache_data
def get_raw_data():
    return load_raw_data()


@st.cache_data
def get_metrics_data():
    if not METRICS_PATH.exists():
        return train_and_evaluate_models()
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# Load Data & Model
df = get_clean_data()
raw_df = get_raw_data()
metrics = get_metrics_data()

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.image("https://images.unsplash.com/photo-1523240795612-9a054b0db644?auto=format&fit=crop&w=400&q=80", use_container_width=True)
    st.title(" Burnout Analyzer")
    st.markdown("**Student Mental Burnout Prediction & Analysis System**")
    st.markdown("---")

    st.subheader("⚡ Quick Student Presets")
    st.caption("Auto-fill the prediction form with realistic student profiles:")
    preset_choice = st.selectbox(
        "Select Profile Preset",
        [
            "Custom Input",
            "1. Well-Balanced Student (Low Risk)",
            "2. Overworked Exam Student (High Risk)",
            "3. Stressed Working Student (High Risk)",
            "4. Moderate Workload Student (Medium Risk)",
        ],
        index=0,
    )

    st.markdown("---")
    st.subheader("🛠️ Pipeline Controls")
    if st.button("🔄 Retrain ML Models"):
        with st.spinner("Retraining candidate models & computing cross-validation..."):
            new_metrics = train_and_evaluate_models()
            st.cache_data.clear()
            st.success(f"Model retrained! Best model: {new_metrics['best_model_name']}")
            st.rerun()

    st.caption(f"Active Model: **{metrics.get('best_model_name', 'Logistic Regression')}**")
    st.caption(f"Test Accuracy: **{metrics.get('test_accuracy', 0.80)*100:.1f}%**")
    st.markdown("---")
    st.info("💡 **Helpline Notice:** This application provides educational screening. If in distress, reach out to local mental health counselors.")

# Define preset values
presets = {
    "Custom Input": {
        "Age": 21, "Gender": "Female", "Academic_Level": "Undergraduate",
        "Study_Hours_Per_Day": 6.0, "Sleep_Hours_Per_Day": 6.5,
        "Academic_Pressure": 3, "Financial_Stress": 3,
        "Social_Support": "Medium", "Physical_Activity_Hours_Per_Week": 3.0,
        "Screen_Time_Hours_Per_Day": 5.5, "Mental_Health_History": "No",
        "Extracurricular_Involvement": "Moderate"
    },
    "1. Well-Balanced Student (Low Risk)": {
        "Age": 20, "Gender": "Male", "Academic_Level": "Undergraduate",
        "Study_Hours_Per_Day": 4.5, "Sleep_Hours_Per_Day": 8.0,
        "Academic_Pressure": 2, "Financial_Stress": 1,
        "Social_Support": "High", "Physical_Activity_Hours_Per_Week": 6.0,
        "Screen_Time_Hours_Per_Day": 3.5, "Mental_Health_History": "No",
        "Extracurricular_Involvement": "Moderate"
    },
    "2. Overworked Exam Student (High Risk)": {
        "Age": 22, "Gender": "Female", "Academic_Level": "Undergraduate",
        "Study_Hours_Per_Day": 11.0, "Sleep_Hours_Per_Day": 4.0,
        "Academic_Pressure": 5, "Financial_Stress": 3,
        "Social_Support": "Low", "Physical_Activity_Hours_Per_Week": 0.5,
        "Screen_Time_Hours_Per_Day": 8.5, "Mental_Health_History": "Yes",
        "Extracurricular_Involvement": "Low"
    },
    "3. Stressed Working Student (High Risk)": {
        "Age": 24, "Gender": "Non-Binary", "Academic_Level": "Postgraduate",
        "Study_Hours_Per_Day": 8.5, "Sleep_Hours_Per_Day": 4.5,
        "Academic_Pressure": 4, "Financial_Stress": 5,
        "Social_Support": "Low", "Physical_Activity_Hours_Per_Week": 1.0,
        "Screen_Time_Hours_Per_Day": 7.0, "Mental_Health_History": "Yes",
        "Extracurricular_Involvement": "Low"
    },
    "4. Moderate Workload Student (Medium Risk)": {
        "Age": 19, "Gender": "Male", "Academic_Level": "High School",
        "Study_Hours_Per_Day": 6.5, "Sleep_Hours_Per_Day": 6.0,
        "Academic_Pressure": 3, "Financial_Stress": 3,
        "Social_Support": "Medium", "Physical_Activity_Hours_Per_Week": 2.5,
        "Screen_Time_Hours_Per_Day": 6.0, "Mental_Health_History": "No",
        "Extracurricular_Involvement": "Moderate"
    },
}
active_vals = presets[preset_choice]

# ----------------- MAIN TITLE -----------------
st.markdown('<div class="main-title">🧠 Student Mental Burnout Prediction & Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">An end-to-end Data Science & Machine Learning platform to detect academic fatigue, explore risk factors, and empower student well-being.</div>', unsafe_allow_html=True)

# ----------------- TABS -----------------
tab_overview, tab_eda, tab_predict, tab_recs, tab_model = st.tabs([
    "📊 Overview & Dataset",
    "📈 Exploratory Data Analysis (EDA)",
    "🎯 Burnout Risk Predictor",
    "💡 Wellness Recommendations",
    "⚙️ Model Performance & Metrics",
])

# ================= TAB 1: OVERVIEW & DATASET =================
with tab_overview:
    st.subheader("📌 Project Background & Summary Metrics")
    st.markdown("""
    Academic burnout is an increasingly severe condition characterized by **chronic emotional exhaustion, depersonalization, and reduced academic efficacy**.
    This platform analyzes the multi-factorial triggers of student burnout—encompassing study workloads, sleep deprivation, academic stress, financial anxiety, and lifestyle habits.
    """)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{len(df):,}</div>
            <div class="metric-lbl">Cleaned Student Profiles</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        high_pct = (df["Burnout_Risk"] == "High").mean() * 100
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val" style="color: #e74c3c;">{high_pct:.1f}%</div>
            <div class="metric-lbl">High Burnout Rate</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        avg_sleep = df["Sleep_Hours_Per_Day"].mean()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{avg_sleep:.1f} hrs</div>
            <div class="metric-lbl">Avg Sleep / Day</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        avg_study = df["Study_Hours_Per_Day"].mean()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-val">{avg_study:.1f} hrs</div>
            <div class="metric-lbl">Avg Study / Day</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🧹 Data Cleaning & Preprocessing Report")

    clean_col1, clean_col2 = st.columns([1, 1])
    with clean_col1:
        st.markdown("##### 🔍 Data Quality Audit")
        st.markdown(f"- **Raw Record Count:** `{len(raw_df)}` rows")
        st.markdown(f"- **Deduplicated Record Count:** `{len(df)}` rows (Removed `{len(raw_df) - len(df)}` duplicate records)")
        st.markdown(f"- **Remaining Missing Values:** `{int(df.isnull().sum().sum())}` nulls")
        st.markdown("- **Imputation Strategy:** Continuous variables imputed via **Median**; Categoricals imputed via **Mode**.")
        st.markdown("- **Encoding:** One-Hot Encoding for categorical features inside Scikit-learn Pipeline (zero leakage).")

    with clean_col2:
        st.markdown("##### 🗂️ Data Dictionary")
        data_dict = pd.DataFrame({
            "Feature": [
                "Study_Hours_Per_Day", "Sleep_Hours_Per_Day", "Academic_Pressure",
                "Financial_Stress", "Social_Support", "Physical_Activity_Hours_Per_Week",
                "Screen_Time_Hours_Per_Day", "Mental_Health_History", "Burnout_Risk"
            ],
            "Type": ["Float", "Float", "Int (1-5)", "Int (1-5)", "Category", "Float", "Float", "Binary", "Target (3 classes)"],
            "Description": [
                "Daily study duration", "Daily sleep duration", "Subjective pressure (1=Low, 5=Extreme)",
                "Financial anxiety score", "Perceived peer/family support", "Weekly physical exercise hours",
                "Daily non-academic screen exposure", "Prior mental health consultation/diagnosis",
                "Low, Medium, or High risk of burnout"
            ]
        })
        st.dataframe(data_dict, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.subheader("📋 Interactive Dataset Explorer")
    filter_risk = st.multiselect(
        "Filter by Burnout Risk Category:",
        options=["Low", "Medium", "High"],
        default=["Low", "Medium", "High"],
    )
    filtered_df = df[df["Burnout_Risk"].isin(filter_risk)]
    st.dataframe(filtered_df.head(100), use_container_width=True)
    st.caption(f"Showing {min(100, len(filtered_df))} of {len(filtered_df)} filtered student entries.")


# ================= TAB 2: EXPLORATORY DATA ANALYSIS =================
with tab_eda:
    st.subheader("📈 Exploratory Data Analysis & Empirical Patterns")
    st.markdown("Discover the structural, lifestyle, and psychosocial correlates that separate thriving students from burned-out students.")

    eda_tab1, eda_tab2, eda_tab3 = st.tabs([
        "Workload & Sleep Balance",
        "Stress, Support & Demographics",
        "Correlation & Lifestyle Distributions",
    ])

    with eda_tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 1. Burnout Risk Level Distribution")
            fig_dist = plot_burnout_distribution(df)
            st.pyplot(fig_dist)
            st.info("📌 **Observation:** Burnout is relatively evenly divided across classes, with ~30% experiencing severe burnout risk requiring targeted intervention.")
        with c2:
            st.markdown("#### 2. Study Hours vs. Sleep Hours")
            fig_scatter = plot_study_vs_sleep(df)
            st.pyplot(fig_scatter)
            st.warning("⚠️ **Danger Zone:** Students in the bottom-right quadrant (>8h study, <6h sleep) overwhelmingly suffer from High Burnout Risk.")

    with eda_tab2:
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("#### 3. Academic Pressure & Financial Stress")
            fig_pressure = plot_pressure_and_stress(df)
            st.pyplot(fig_pressure)
            st.info("📌 **Observation:** Students in the High Burnout group experience ~4.1/5 mean academic pressure compared to only ~2.1/5 in the Low Burnout group.")
        with c4:
            st.markdown("#### 4. Social Support as a Protective Buffer")
            fig_social = plot_social_support_impact(df)
            st.pyplot(fig_social)
            st.success("🛡️ **Buffer Effect:** Students reporting 'High' social support have less than 15% high burnout risk, demonstrating strong emotional resilience.")

    with eda_tab3:
        c5, c6 = st.columns([1.1, 1])
        with c5:
            st.markdown("#### 5. Feature Correlation Heatmap")
            fig_corr = plot_correlation_heatmap(df)
            st.pyplot(fig_corr)
        with c6:
            st.markdown("#### 6. Physical Activity & Screen Time Impact")
            fig_lifestyle = plot_lifestyle_impact(df)
            st.pyplot(fig_lifestyle)

    st.markdown("---")
    st.subheader("📊 Summary Statistics by Burnout Risk")
    eda_stats = get_eda_summary_statistics(df)
    st.dataframe(eda_stats, use_container_width=True)


# ================= TAB 3: REAL-TIME PREDICTOR =================
with tab_predict:
    st.subheader("🎯 Real-Time Burnout Risk Assessment")
    st.markdown("Enter student characteristics and lifestyle metrics to compute the predicted burnout risk level (**Low, Medium, or High**) using the trained Machine Learning pipeline.")

    if preset_choice != "Custom Input":
        st.success(f"Loaded Profile Preset: **{preset_choice}**")

    with st.form(key="prediction_form"):
        col_input1, col_input2 = st.columns(2)

        with col_input1:
            st.markdown("##### 📚 Academic & Daily Routine")
            f_age = st.slider("Age", min_value=17, max_value=30, value=int(active_vals["Age"]))
            f_gender = st.selectbox("Gender", ["Female", "Male", "Non-Binary"], index=["Female", "Male", "Non-Binary"].index(active_vals["Gender"]))
            f_stage = st.selectbox("Academic Stage", ["High School", "Undergraduate", "Postgraduate"], index=["High School", "Undergraduate", "Postgraduate"].index(active_vals["Academic_Level"]))
            f_study = st.slider("Daily Study Hours", min_value=1.0, max_value=14.0, value=float(active_vals["Study_Hours_Per_Day"]), step=0.5)
            f_sleep = st.slider("Daily Sleep Hours", min_value=3.0, max_value=10.0, value=float(active_vals["Sleep_Hours_Per_Day"]), step=0.5)
            f_screen = st.slider("Daily Screen Time (Hours)", min_value=1.0, max_value=12.0, value=float(active_vals["Screen_Time_Hours_Per_Day"]), step=0.5)

        with col_input2:
            st.markdown("##### 🧘 Psychosocial & Wellness Factors")
            f_acad_press = st.select_slider("Academic Pressure (1 = Minimal, 5 = Overwhelming)", options=[1, 2, 3, 4, 5], value=int(active_vals["Academic_Pressure"]))
            f_fin_stress = st.select_slider("Financial Stress (1 = None, 5 = Severe)", options=[1, 2, 3, 4, 5], value=int(active_vals["Financial_Stress"]))
            f_social = st.selectbox("Perceived Social Support", ["Low", "Medium", "High"], index=["Low", "Medium", "High"].index(active_vals["Social_Support"]))
            f_phys = st.slider("Physical Activity (Hours / Week)", min_value=0.0, max_value=14.0, value=float(active_vals["Physical_Activity_Hours_Per_Week"]), step=0.5)
            f_mental = st.radio("Prior Mental Health Concerns?", ["No", "Yes"], index=["No", "Yes"].index(active_vals["Mental_Health_History"]), horizontal=True)
            f_extra = st.selectbox("Extracurricular Involvement", ["Low", "Moderate", "High"], index=["Low", "Moderate", "High"].index(active_vals["Extracurricular_Involvement"]))

        submit_btn = st.form_submit_button("🔍 Calculate Burnout Risk", use_container_width=True, type="primary")

    # Perform Prediction
    student_payload = {
        "Age": f_age,
        "Gender": f_gender,
        "Academic_Level": f_stage,
        "Study_Hours_Per_Day": f_study,
        "Sleep_Hours_Per_Day": f_sleep,
        "Academic_Pressure": f_acad_press,
        "Financial_Stress": f_fin_stress,
        "Social_Support": f_social,
        "Physical_Activity_Hours_Per_Week": f_phys,
        "Screen_Time_Hours_Per_Day": f_screen,
        "Mental_Health_History": f_mental,
        "Extracurricular_Involvement": f_extra,
    }

    # Store in session state for persistence across tabs
    st.session_state["current_student"] = student_payload
    prediction_result = predict_burnout(student_payload)
    recommendations_data = generate_recommendations(student_payload, prediction_result)
    st.session_state["current_pred"] = prediction_result
    st.session_state["current_recs"] = recommendations_data

    st.markdown("---")
    st.subheader("📋 Assessment Results")

    risk_badge = {
        "Low": ('<span class="badge-low">🟢 LOW BURNOUT RISK</span>', "#27ae60"),
        "Medium": ('<span class="badge-med">🟡 MEDIUM BURNOUT RISK</span>', "#f39c12"),
        "High": ('<span class="badge-high">🔴 HIGH BURNOUT RISK</span>', "#e74c3c"),
    }
    badge_html, color_hex = risk_badge[prediction_result["predicted_class"]]

    res_col1, res_col2 = st.columns([1.2, 1])

    with res_col1:
        st.markdown(f"### Predicted Status: {badge_html}", unsafe_allow_html=True)
        st.markdown(f"**Composite Severity Score:** `{prediction_result['composite_risk_score']} / 100`")
        st.progress(prediction_result["composite_risk_score"] / 100.0)
        st.markdown(recommendations_data["summary"])

    with res_col2:
        st.markdown("##### 📊 Probability Breakdown")
        for cls_name in BURNOUT_ORDER:
            prob_val = prediction_result["probabilities"].get(cls_name, 0.0)
            st.write(f"**{cls_name} Risk:** `{prob_val * 100:.1f}%`")
            st.progress(float(prob_val))

    st.markdown("---")
    st.markdown("#### 🔍 Stress Drivers & Protective Buffers")
    flag_c1, flag_c2 = st.columns(2)
    with flag_c1:
        st.markdown("##### ⚠️ Risk Factors Detected:")
        if recommendations_data["critical_flags"]:
            for item in recommendations_data["critical_flags"]:
                st.markdown(f"- 🔴 {item}")
        else:
            st.markdown("- *No critical risk red-flags detected in current inputs.*")

    with flag_c2:
        st.markdown("##### 🛡️ Protective Factors Identified:")
        if recommendations_data["protective_factors"]:
            for item in recommendations_data["protective_factors"]:
                st.markdown(f"- 🟢 {item}")
        else:
            st.markdown("- *Consider introducing protective routines like daily exercise, sleep recovery, or social engagement.*")


# ================= TAB 4: WELLNESS RECOMMENDATIONS =================
with tab_recs:
    st.subheader("💡 Evidence-Based Wellness & Coping Roadmap")
    st.markdown("Personalized coping strategies calibrated directly from the student's evaluated risk profile.")

    cur_pred = st.session_state.get("current_pred", prediction_result)
    cur_recs = st.session_state.get("current_recs", recommendations_data)

    st.info(f"Currently viewing recommendations for: **{cur_pred['predicted_class']} Risk Level** (Score: {cur_pred['composite_risk_score']}/100)")

    rec_col1, rec_col2 = st.columns(2)

    with rec_col1:
        st.markdown("### ⏱️ Immediate Next Steps (24 - 48 Hours)")
        for action in cur_recs["immediate_actions"]:
            st.markdown(f"""
            <div class="card-box" style="border-left: 4px solid #3b82f6;">
                <strong>⚡ Action:</strong> {action}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 📅 Sustainable Habit Adjustments (Weekly)")
        for habit in cur_recs["lifestyle_adjustments"]:
            st.markdown(f"""
            <div class="card-box" style="border-left: 4px solid #10b981;">
                <strong>🌱 Habit:</strong> {habit}
            </div>
            """, unsafe_allow_html=True)

    with rec_col2:
        st.markdown("### 🏛️ University & Mental Health Resources")
        st.markdown("""
        - 📞 **Campus Psychological Services (CAPS):** Free, confidential student counseling and crisis de-escalation.
        - 🤝 **Peer Tutoring & Academic Coaching:** Relieve homework bottlenecks before they escalate into chronic anxiety.
        - 🧘 **Mindfulness & Biofeedback Labs:** Learn breathing down-regulation and evidence-based stress mitigation techniques.
        - 🌐 **National Student Crisis Lines:**
          - **988 Suicide & Crisis Lifeline:** Call/Text `988` (Available 24/7, free & confidential).
          - **Crisis Text Line:** Text `HOME` to `741741`.
        """)

        st.markdown("### 📖 Recommended Productivity Frameworks")
        with st.expander("🍅 The Pomodoro Technique"):
            st.write("Study for 25 minutes uninterrupted, followed by a 5-minute complete brain break. Repeat 4 times, then take a restorative 30-minute break.")
        with st.expander("🍱 The Eisenhower Workload Matrix"):
            st.write("Categorize tasks into: (1) Urgent & Important, (2) Important but Not Urgent, (3) Urgent but Not Important, (4) Neither. Eliminate tasks in category 4.")
        with st.expander("🌙 Sleep Hygiene Essentials"):
            st.write("Keep bedtime consistent within a 30-minute window every day. Keep the bedroom dark, quiet, and cool. Stop screen exposure 45 minutes before sleep.")


# ================= TAB 5: MODEL PERFORMANCE & METRICS =================
with tab_model:
    st.subheader("⚙️ Machine Learning Pipeline Diagnostics")
    st.markdown("Transparency and rigorous empirical validation of the Scikit-learn classification engine.")

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric("Winning Algorithm", metrics.get("best_model_name", "Logistic Regression"))
    with m_col2:
        st.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0.80)*100:.2f}%")
    with m_col3:
        st.metric("Macro F1 Score", f"{metrics.get('test_f1_macro', 0.80):.4f}")
    with m_col4:
        st.metric("Evaluation Samples", f"{metrics.get('n_test_samples', 240)} students")

    st.markdown("---")
    st.markdown("### 🏆 Candidate Model Comparison (5-Fold Cross Validation)")
    comp_df = pd.DataFrame(metrics["comparison_table"]).T
    comp_df.columns = ["CV F1 (Mean)", "CV F1 (Std)", "Test Accuracy", "Test Macro F1", "Test Precision", "Test Recall"]
    st.dataframe(comp_df.style.format("{:.4f}").highlight_max(axis=0, color="#dcfce7"), use_container_width=True)

    diag_col1, diag_col2 = st.columns(2)

    with diag_col1:
        st.markdown("### 🔍 Test Set Confusion Matrix")
        cm_matrix = np.array(metrics["confusion_matrix"])
        fig_cm, ax_cm = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(
            cm_matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=BURNOUT_ORDER,
            yticklabels=BURNOUT_ORDER,
            cbar=False,
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Predicted Class", fontweight="bold")
        ax_cm.set_ylabel("True Class", fontweight="bold")
        ax_cm.set_title("Out-of-Sample Confusion Matrix", pad=12, fontweight="bold")
        st.pyplot(fig_cm)

    with diag_col2:
        st.markdown("### 📊 Top Feature Importances / Weights")
        feat_dict = metrics.get("feature_importances", {})
        if feat_dict:
            feat_series = pd.Series(feat_dict).sort_values(ascending=True)
            fig_feat, ax_feat = plt.subplots(figsize=(6, 4.5))
            feat_series.plot(kind="barh", color="#3b82f6", ax=ax_feat, edgecolor="#1d4ed8")
            ax_feat.set_xlabel("Feature Importance / Absolute Weight", fontweight="bold")
            ax_feat.set_title("Primary Predictive Features", pad=12, fontweight="bold")
            sns.despine(top=True, right=True)
            st.pyplot(fig_feat)

    st.markdown("---")
    st.markdown("### 📑 Detailed Classification Report")
    cls_dict = metrics.get("classification_report", {})
    if cls_dict:
        report_df = pd.DataFrame(cls_dict).T
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #9ca3af; font-size: 0.85rem; padding-bottom: 20px;">
    Student Mental Burnout Prediction & Analysis Project • Built with Streamlit, Scikit-learn, Pandas & Seaborn.
</div>
""", unsafe_allow_html=True)
