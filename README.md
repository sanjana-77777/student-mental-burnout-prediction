# 🧠 Student Mental Burnout Prediction & Analysis

A complete, beginner-friendly, and interactive Machine Learning & Data Science platform designed to analyze student lifestyle and psychological stressors, discover burnout patterns through EDA, and predict individual burnout risk (**Low**, **Medium**, or **High**) in real time.

---

## 📌 Project Overview

Academic burnout is an escalating global issue characterized by **emotional exhaustion, depersonalization, and reduced academic accomplishment**. 

This end-to-end data science project investigates the core drivers of student mental burnout:
- **Academic strain:** Daily study hours, academic pressure, course stages.
- **Physical & restorative habits:** Daily sleep duration, physical activity, screen exposure.
- **Psychosocial variables:** Financial stress, perceived social support, prior mental health challenges.

The project incorporates an end-to-end pipeline: **Data Generation & Cleaning ➔ Exploratory Data Analysis ➔ Supervised Machine Learning & 5-Fold Cross-Validation ➔ Interactive Streamlit Dashboard ➔ Tailored Wellness Recommendations**.

---

## 🛠️ Tech Stack

- **Frontend & Web UI:** [Streamlit](https://streamlit.io/)
- **Programming Language:** Python 3.13 / 3.14
- **Data Manipulation:** [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Data Visualization:** [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/)
- **Machine Learning & Pipeline:** [Scikit-learn](https://scikit-learn.org/)
- **Model Serialization:** [Joblib](https://joblib.readthedocs.io/)

---

## 📁 Project Architecture & Folder Structure

```
d:\IP\
├── data/
│   ├── raw/
│   │   └── student_burnout_raw.csv      # Raw dataset with simulated real-world noise & nulls
│   └── processed/
│       └── student_burnout_clean.csv    # Deduplicated, imputed, and validated dataset
├── models/
│   ├── burnout_pipeline.joblib          # Winning Scikit-learn Pipeline (Preprocessing + Model)
│   └── model_metrics.json               # Accuracy, F1 scores, Confusion Matrix, and feature weights
├── src/
│   ├── __init__.py                      # Module initialization
│   ├── data_loader.py                   # Data generation, missing value imputation, deduplication
│   ├── eda.py                           # Publication-grade Matplotlib/Seaborn visualization routines
│   ├── train.py                         # 5-fold cross validation, model comparison & serialization
│   └── predictor.py                     # Real-time inference engine & evidence-based recommendations
├── app.py                               # Interactive multi-tab Streamlit dashboard
├── run_pipeline.py                      # CLI script to execute the end-to-end pipeline
├── requirements.txt                     # Pinned project dependencies
└── README.md                            # Comprehensive project documentation
```

---

## 🚀 Quickstart Guide (Run Locally)

### 1. Clone or Open Project
Open terminal / PowerShell in the project directory:
```powershell
cd d:\IP
```

### 2. Set Up Python Virtual Environment
```powershell
# Create virtual environment
python -m venv .venv

# Activate environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Run the Data & Training Pipeline (Optional / Pre-run)
Execute the complete data cleaning, model benchmarking, and inference test:
```powershell
python run_pipeline.py
```

### 5. Launch the Streamlit Web Application
```powershell
streamlit run app.py
```
Open **http://localhost:8501** in your browser to view the interactive application!

---

## 📊 Key Features & Visualizations

1. **Overview & Dataset Explorer**:
   - High-level metric summary (Total Students, High Burnout %, Average Sleep & Study hours).
   - Data cleaning audit (duplicates removed, median/mode imputation tracking).
   - Interactive data table with multi-select risk filters.

2. **Exploratory Data Analysis (EDA)**:
   - **Burnout Distribution:** Visual breakdown of Low (~33%), Medium (~37%), and High (~30%) risk tiers.
   - **Study Hours vs. Sleep Hours:** Danger zone quadrant analysis showing the acute risk of $>8$ study hours paired with $<6$ hours of sleep.
   - **Stress Factors:** Comparison of Academic Pressure and Financial Stress ratings.
   - **Social Support Buffer:** Demonstrates that students with high social support have $<15\%$ high burnout prevalence.
   - **Correlation Heatmap & Lifestyle Boxplots:** Screen time and exercise correlations.

3. **Real-Time Burnout Risk Predictor**:
   - Dual-column input form with sliders, dropdowns, and rating selectors.
   - 4 one-click **Student Profile Presets** (e.g. *Overworked Exam Student*, *Well-Balanced Student*).
   - Immediate risk classification badge (**Low 🟢**, **Medium 🟡**, **High 🔴**).
   - Composite 0-100 severity index and probability distribution progress bars.

4. **Personalized Wellness & Coping Guidance**:
   - **Immediate Actions (24-48 Hours):** Sleep boundaries, deadline triage.
   - **Sustainable Habits (Weekly):** Pomodoro intervals, digital sundowns, physical activity.
   - **Crisis & University Helplines:** Campus CAPS, 988 Lifeline, Crisis Text Line.

5. **Model Evaluation & Diagnostics**:
   - 5-Fold Stratified Cross-Validation comparison table across Logistic Regression, Random Forest, and Gradient Boosting.
   - Out-of-sample Confusion Matrix heatmap.
   - Per-class Precision, Recall, and F1-score reports.
   - Top predictive feature weights chart.

---

## 📈 Model Performance Summary

| Candidate Model | Test Accuracy | Macro F1-Score | 5-Fold CV F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | **79.2%** | **0.796** | **0.817 ± 0.003** |
| Random Forest Classifier | 72.1% | 0.728 | 0.719 ± 0.023 |
| Gradient Boosting Classifier | 68.8% | 0.696 | 0.734 ± 0.033 |

*Note: The model is packaged into a self-contained Scikit-Learn `Pipeline` with `ColumnTransformer` (StandardScaler for numericals + OneHotEncoder for categoricals) to ensure strict featurization ordering and zero data leakage.*

---

## 🔒 License & Ethics
This project is for educational and screening purposes. It is not a substitute for formal psychiatric diagnosis or psychological intervention.
