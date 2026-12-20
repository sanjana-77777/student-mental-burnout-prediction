"""
Exploratory Data Analysis (EDA) Module for Student Mental Burnout Project.
Generates publication-quality visualizations using Matplotlib & Seaborn,
highlighting empirical relationships between academic pressure, sleep, study habits,
and mental burnout risk.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Standard palette for burnout categories
BURNOUT_PALETTE = {
    "Low": "#27ae60",     # Balanced Green
    "Medium": "#f39c12",  # Warning Amber
    "High": "#e74c3c",    # Alert Red
}
BURNOUT_ORDER = ["Low", "Medium", "High"]

# Set clean aesthetic defaults
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
})


def plot_burnout_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plots the overall count and percentage distribution of burnout risk categories."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    counts = df["Burnout_Risk"].value_counts().reindex(BURNOUT_ORDER)
    total = len(df)
    
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[BURNOUT_PALETTE[cat] for cat in counts.index],
        width=0.55,
        edgecolor="#333333",
        linewidth=0.8,
    )
    
    for bar in bars:
        height = bar.get_height()
        pct = (height / total) * 100
        ax.annotate(
            f"{int(height):,} ({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_title("Distribution of Student Burnout Risk Levels", pad=15, fontweight="bold")
    ax.set_ylabel("Number of Students")
    ax.set_xlabel("Burnout Risk Classification")
    ax.set_ylim(0, max(counts.values) * 1.15)
    sns.despine(top=True, right=True)
    fig.tight_layout()
    return fig


def plot_study_vs_sleep(df: pd.DataFrame) -> plt.Figure:
    """Scatter plot illustrating study hours vs sleep hours with burnout risk overlay."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for risk in BURNOUT_ORDER:
        sub = df[df["Burnout_Risk"] == risk]
        ax.scatter(
            sub["Study_Hours_Per_Day"],
            sub["Sleep_Hours_Per_Day"],
            c=BURNOUT_PALETTE[risk],
            label=f"{risk} Risk",
            alpha=0.65,
            edgecolors="none",
            s=45,
        )

    # Highlight danger quadrant: > 8h study, < 6h sleep
    ax.axvline(x=8.0, color="#c0392b", linestyle="--", alpha=0.5, label="High Workload Threshold (8h)")
    ax.axhline(y=6.0, color="#2980b9", linestyle="--", alpha=0.5, label="Min Healthy Sleep (6h)")
    ax.fill_between(
        [8.0, 15.0],
        0,
        6.0,
        color="#e74c3c",
        alpha=0.08,
        label="Critical Burnout Zone",
    )

    ax.set_title("Study Hours vs. Sleep Hours by Burnout Risk", pad=12, fontweight="bold")
    ax.set_xlabel("Study Hours per Day")
    ax.set_ylabel("Sleep Hours per Day")
    ax.set_xlim(0.5, 14.5)
    ax.set_ylim(2.5, 10.5)
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    sns.despine(top=True, right=True)
    fig.tight_layout()
    return fig


def plot_pressure_and_stress(df: pd.DataFrame) -> plt.Figure:
    """Compares average Academic Pressure and Financial Stress across burnout levels."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    grouped = df.groupby("Burnout_Risk")[["Academic_Pressure", "Financial_Stress"]].mean().reindex(BURNOUT_ORDER)
    
    x = np.arange(len(BURNOUT_ORDER))
    width = 0.35

    bar1 = ax.bar(x - width/2, grouped["Academic_Pressure"], width, label="Academic Pressure (1-5)", color="#3498db", edgecolor="#2980b9")
    bar2 = ax.bar(x + width/2, grouped["Financial_Stress"], width, label="Financial Stress (1-5)", color="#9b59b6", edgecolor="#8e44ad")

    for bar in list(bar1) + list(bar2):
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9,
        )

    ax.set_title("Mean Academic Pressure & Financial Stress by Burnout Risk", pad=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(BURNOUT_ORDER)
    ax.set_ylabel("Mean Score (Scale 1 to 5)")
    ax.set_ylim(0, 5.5)
    ax.legend(loc="upper left", frameon=True)
    sns.despine(top=True, right=True)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Draws a correlation matrix heatmap of numerical features."""
    num_cols = [
        "Age",
        "Study_Hours_Per_Day",
        "Sleep_Hours_Per_Day",
        "Academic_Pressure",
        "Financial_Stress",
        "Physical_Activity_Hours_Per_Week",
        "Screen_Time_Hours_Per_Day",
    ]
    # Add numerical target encoding for correlation reference
    temp_df = df[num_cols].copy()
    temp_df["Burnout_Rank"] = df["Burnout_Risk"].map({"Low": 1, "Medium": 2, "High": 3})

    corr = temp_df.corr()

    fig, ax = plt.subplots(figsize=(8.5, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-0.8,
        vmax=0.8,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap", pad=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_lifestyle_impact(df: pd.DataFrame) -> plt.Figure:
    """Boxplots comparing Physical Activity and Screen Time distributions across risk groups."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    sns.boxplot(
        x="Burnout_Risk",
        y="Physical_Activity_Hours_Per_Week",
        data=df,
        order=BURNOUT_ORDER,
        hue="Burnout_Risk",
        legend=False,
        palette=BURNOUT_PALETTE,
        ax=ax1,
        width=0.5,
    )
    ax1.set_title("Physical Activity by Burnout Level", pad=10, fontweight="bold")
    ax1.set_xlabel("Burnout Risk")
    ax1.set_ylabel("Hours / Week")

    sns.boxplot(
        x="Burnout_Risk",
        y="Screen_Time_Hours_Per_Day",
        data=df,
        order=BURNOUT_ORDER,
        hue="Burnout_Risk",
        legend=False,
        palette=BURNOUT_PALETTE,
        ax=ax2,
        width=0.5,
    )
    ax2.set_title("Screen Time by Burnout Level", pad=10, fontweight="bold")
    ax2.set_xlabel("Burnout Risk")
    ax2.set_ylabel("Hours / Day")

    sns.despine(top=True, right=True)
    fig.tight_layout()
    return fig


def plot_social_support_impact(df: pd.DataFrame) -> plt.Figure:
    """Stacked percentage bar chart showing burnout risk by social support tier."""
    cross = pd.crosstab(df["Social_Support"], df["Burnout_Risk"], normalize="index")[BURNOUT_ORDER] * 100
    support_order = ["Low", "Medium", "High"]
    cross = cross.reindex(support_order)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    cross.plot(
        kind="bar",
        stacked=True,
        color=[BURNOUT_PALETTE[col] for col in cross.columns],
        edgecolor="#333333",
        linewidth=0.6,
        ax=ax,
    )

    for p in ax.patches:
        width, height = p.get_width(), p.get_height()
        if height > 5:
            x, y = p.get_xy()
            ax.text(x + width/2, y + height/2, f"{height:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    ax.set_title("Burnout Risk Breakdown by Social Support Level", pad=12, fontweight="bold")
    ax.set_xlabel("Perceived Social Support")
    ax.set_ylabel("Proportion (%)")
    ax.set_ylim(0, 100)
    ax.legend(title="Burnout Risk", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=0)
    sns.despine(top=True, right=True)
    fig.tight_layout()
    return fig


def get_eda_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates grouped descriptive statistics for primary numeric metrics."""
    metrics = [
        "Study_Hours_Per_Day",
        "Sleep_Hours_Per_Day",
        "Academic_Pressure",
        "Financial_Stress",
        "Physical_Activity_Hours_Per_Week",
        "Screen_Time_Hours_Per_Day",
    ]
    summary = df.groupby("Burnout_Risk")[metrics].agg(["mean", "median", "std"]).round(2)
    return summary
