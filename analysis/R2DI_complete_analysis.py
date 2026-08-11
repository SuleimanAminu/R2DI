"""
R2DI: Resolution-Responsiveness-Deployability-Intelligence
==========================================================

Complete analysis workflow accompanying the manuscript:

"R2DI: a representation-independent architecture for
predictive ecological transition modelling in microbiomes"

Journal: Bioinformatics

This script reproduces the principal R2DI analyses, including:
    - taxonomic ecological-state modelling
    - functional ecological-state modelling
    - donor-recipient perturbation
    - ecological transition points (ETP)
    - minimal detectable contamination (MDC)
    - entropy-based uncertainty
    - transition archetypes
    - directional asymmetry (DeltaETP)
    - cross-representation comparisons
    - balanced-bootstrap sensitivity analysis
    - environmental sensitivity analysis
    - geographical-scale sensitivity analysis

Author:
    Suleiman Aminu et al.

License:
    MIT
"""

# ===========================================================
# LOAD DATA
# ===========================================================

import pandas as pd
import numpy as np

# Load species matrix
feature = pd.read_csv("TPM_clr_batch_corrected_v1.csv", index_col=0)

# Load metadata
meta = pd.read_csv("Merged_metadata.csv")

# -----------------------------------------------------------
# Align samples
# -----------------------------------------------------------

common = feature.columns.intersection(meta["Sample_ID"])

feature = feature[common]

meta = meta[meta["Sample_ID"].isin(common)].copy()

meta = meta.set_index("Sample_ID")

meta = meta.loc[feature.columns]

# -----------------------------------------------------------
# Create feature matrix
# -----------------------------------------------------------

X = feature.T.values

print("=" * 60)
print("Species matrix loaded successfully")
print("Samples :", X.shape[0])
print("Features:", X.shape[1])
print("=" * 60)

print(meta.head())

# ===========================================================
# DEFINE PREDICTION TARGET
# ===========================================================

# Available prediction targets
targets = {
    "Country": meta["Country"].values,
    "Group": meta["Group"].values,
    "Continent": meta["Continent"].values
}

# Select prediction target
TARGET = "Country"

if TARGET not in targets:
    raise ValueError(f"{TARGET} is not a valid target.")

y = targets[TARGET]

# -----------------------------------------------------------
# Summary
# -----------------------------------------------------------

target_summary = (
    pd.Series(y, name=TARGET)
    .value_counts()
    .rename_axis(TARGET)
    .reset_index(name="Samples")
)

print("="*60)
print(f"Prediction Target: {TARGET}")
print(target_summary)
print("="*60)

# Save summary
target_summary.to_csv(
    f"{TARGET}_Sample_Distribution (SPECIES).csv",
    index=False
)

# ===========================================================
# REPEATED STRATIFIED CROSS-VALIDATION
# ===========================================================

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    make_scorer
)

import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------------------------------
# Hold-out split
# -----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# -----------------------------------------------------------
# Random Forest
# -----------------------------------------------------------

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    max_features=0.5,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# -----------------------------------------------------------
# Repeated Stratified CV
# -----------------------------------------------------------

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=42
)

scoring = {
    "Accuracy":"accuracy",
    "Balanced Accuracy":"balanced_accuracy",
    "Precision":make_scorer(precision_score, average="macro"),
    "Recall":make_scorer(recall_score, average="macro"),
    "F1":make_scorer(f1_score, average="macro")
}

cv_results = cross_validate(
    rf,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=-1,
    return_train_score=False
)

# -----------------------------------------------------------
# Hold-out validation
# -----------------------------------------------------------

rf.fit(X_train,y_train)

pred = rf.predict(X_test)

holdout = {
    "Accuracy":accuracy_score(y_test,pred),
    "Balanced Accuracy":balanced_accuracy_score(y_test,pred),
    "Precision":precision_score(y_test,pred,average="macro"),
    "Recall":recall_score(y_test,pred,average="macro"),
    "F1":f1_score(y_test,pred,average="macro"),
    "Kappa":cohen_kappa_score(y_test,pred)
}

print("\nHold-out Validation")
print(pd.Series(holdout))

# -----------------------------------------------------------
# Save CV summary
# -----------------------------------------------------------

summary = []

for metric in scoring.keys():

    values = cv_results[f"test_{metric}"]

    summary.append({
        "Metric":metric,
        "Mean":values.mean(),
        "SD":values.std(),
        "Hold-out":holdout[metric]
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    "RF_CV_Performance(SPECIES).csv",
    index=False
)

print(summary)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================
# Create dataframe for plotting
# ==========================================================

plot_df = []

for metric in scoring.keys():

    scores = cv_results[f"test_{metric}"]

    for score in scores:

        plot_df.append({
            "Metric": metric,
            "Score": score
        })

plot_df = pd.DataFrame(plot_df)

# ==========================================================
# Plot settings
# ==========================================================

sns.set_theme(style="white", context="paper")

fig, ax = plt.subplots(figsize=(8.6,5.2))

# ==========================================================
# Boxplots
# ==========================================================

sns.boxplot(
    data=plot_df,
    x="Metric",
    y="Score",
    width=0.42,
    showfliers=False,
    color="white",
    linewidth=1.8,
    boxprops=dict(
        edgecolor="black",
        facecolor="white"
    ),
    whiskerprops=dict(
        color="black",
        linewidth=1.6
    ),
    capprops=dict(
        color="black",
        linewidth=1.6
    ),
    medianprops=dict(
        color="#C62828",
        linewidth=2.3
    ),
    ax=ax
)



# ==========================================================
# Hold-out performance
# ==========================================================

for i, metric in enumerate(scoring.keys()):

    ax.scatter(
        i,
        holdout[metric],
        marker="D",
        s=90,
        color="#B22222",
        edgecolor="black",
        linewidth=0.8,
        zorder=20,
        label="Independent hold-out" if i == 0 else None
    )

# ==========================================================
# Axis formatting
# ==========================================================

ax.set_ylim(0.80, 1.00)

ax.set_xlabel("")

ax.set_ylabel(
    "Performance Score",
    fontsize=14,
    fontweight="bold",
    labelpad=12
)

# Tick labels
ax.tick_params(
    axis="x",
    labelsize=12,
    width=2,
    length=5,
    color="black"
)

ax.tick_params(
    axis="y",
    labelsize=12,
    width=2,
    length=5,
    color="black"
)



ax.grid(False)

# ==========================================================
# Only keep left and bottom axes
# ==========================================================

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(2)
ax.spines["bottom"].set_linewidth(2)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

# ==========================================================
# Legend
# ==========================================================

ax.legend(
    frameon=False,
    fontsize=11,
    loc="upper right"
)

plt.tight_layout()

plt.savefig(
    "Figure_RF_CV_SPECIES.tiff",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

# ===========================================================
# BUILD R²DI INPUT TABLE
# ===========================================================

# Build unified feature table
feature_df = pd.DataFrame(
    X,
    index=meta.index,
    columns=feature.index
)

feature_df["Country"] = meta["Country"].values
feature_df["Group"] = meta["Group"].values
feature_df["Continent"] = meta["Continent"].values

print("=" * 60)
print("R²DI Input Table")
print(feature_df.shape)
print("=" * 60)

print(feature_df.iloc[:5, -3:])


print(feature.shape)

print(feature.index[:10])

print(feature.columns[:10])

# ===========================================================
# DEFINE R²DI FEATURE MATRIX
# ===========================================================

# Species feature matrix
feature_matrix = feature.copy()

# Sample metadata
sample_metadata = meta.copy()

print("=" * 60)
print("R²DI Architecture Input")
print("Feature matrix :", feature_matrix.shape)
print("Metadata       :", sample_metadata.shape)
print("=" * 60)

print("\nFirst 5 species")
print(feature_matrix.index[:5])

print("\nFirst 5 samples")
print(feature_matrix.columns[:5])

# ===========================================================
#  PREPARE R²DI REPRESENTATION
# ===========================================================

# -----------------------------------------------------------
# Convert feature matrix into sample representation
# -----------------------------------------------------------

X = feature_matrix.T.values

# Build architecture dataframe
architecture_df = pd.DataFrame(
    X,
    index=sample_metadata.index,
    columns=feature_matrix.index
)

# Attach metadata
architecture_df["Country"] = sample_metadata["Country"].values
architecture_df["Group"] = sample_metadata["Group"].values
architecture_df["Continent"] = sample_metadata["Continent"].values

print("=" * 60)
print("Architecture dataframe")
print(architecture_df.shape)
print("=" * 60)

print(architecture_df.iloc[:5, -3:])

# ===========================================================
#  BUILD SIMULATION DATAFRAME
# ===========================================================

# Copy architecture dataframe
pivot_df = architecture_df.copy()

# Biological feature columns
feature_cols = feature_matrix.index.tolist()

# Sample IDs
pivot_df["Sample_ID"] = pivot_df.index

print("=" * 60)
print("Simulation dataframe")
print(pivot_df.shape)
print("=" * 60)

print(pivot_df.iloc[:5, -4:])

# ===========================================================
#  SELECT COUNTRIES
# ===========================================================

# -----------------------------------------------------------
# Optional: set to None to use all available countries
# Otherwise provide a list of countries to analyse
# -----------------------------------------------------------

SELECTED_COUNTRIES = None

# Example:
# SELECTED_COUNTRIES = [
#     "USA",
#     "China",
#     "Singapore",
#     "Finland",
#     "Benin",
#     "Burkina Faso",
#     "South Africa"
# ]

# -----------------------------------------------------------
# Filter countries
# -----------------------------------------------------------

if SELECTED_COUNTRIES is None:

    countries = sorted(pivot_df["Country"].unique())

else:

    pivot_df = pivot_df[
        pivot_df["Country"].isin(SELECTED_COUNTRIES)
    ].copy()

    countries = sorted(SELECTED_COUNTRIES)

print("=" * 60)
print(f"Countries included ({len(countries)})")
print(countries)
print("=" * 60)

country_summary = (
    pivot_df.groupby("Country")
    .size()
    .reset_index(name="Samples")
)

print(country_summary)

country_summary.to_csv(
    "Country_Sample_Summary(SPECIES).csv",
    index=False
)

# ===========================================================
#  BIOLOGICAL FEATURES FOR SIMULATION
# ===========================================================

# Biological features only
feature_cols = feature_matrix.index.tolist()

# Check
print("=" * 60)
print("Number of biological features :", len(feature_cols))
print("First five features")
print(feature_cols[:5])
print("=" * 60)

# ===========================================================
#  PREPARE COUNTRY REPRESENTATIONS
# ===========================================================

import itertools

# -----------------------------------------------------------
# Blending settings
# -----------------------------------------------------------

blend_ratios = np.linspace(0, 1, 21)     # 0%,5%,...,100%

results = []

# -----------------------------------------------------------
# Store all country representations
# -----------------------------------------------------------

country_profiles = {}

for country in countries:

    country_profiles[country] = (
        pivot_df[pivot_df["Country"] == country]
        [feature_cols]
        .to_numpy()
    )

# -----------------------------------------------------------
# Summary
# -----------------------------------------------------------

summary = []

print("="*70)
print("Country representations")
print("="*70)

for country in countries:

    arr = country_profiles[country]

    summary.append({
        "Country":country,
        "Samples":arr.shape[0],
        "Features":arr.shape[1]
    })

    print(
        f"{country:18s} "
        f"Samples = {arr.shape[0]:4d} "
        f"Features = {arr.shape[1]}"
    )

summary = pd.DataFrame(summary)

#summary.to_csv(
    #"Country_Representation_Summary.csv",
   # index=False
#)

print("="*70)
print("Total Countries :",len(country_profiles))
print("="*70)

# ===========================================================
# R²DI SIMULATION ENGINE
# ===========================================================

from scipy.stats import entropy

results = []

for cA in countries:

    for cB in countries:

        if cA == cB:
            continue

        print(f"Simulating {cA} → {cB}")

        samples_A = country_profiles[cA]      # Donor
        samples_B = country_profiles[cB]      # Recipient

        n_samples = min(samples_A.shape[0], samples_B.shape[0])

        donor_idx = np.where(rf.classes_ == cA)[0][0]

        for alpha in blend_ratios:

            for i in range(n_samples):

                blend = (
                    alpha * samples_A[i] +
                    (1 - alpha) * samples_B[i]
                )

                proba = rf.predict_proba(
                    blend.reshape(1,-1)
                )[0]

                p_donor = proba[donor_idx]

                results.append({

                    "Country_A": cA,
                    "Country_B": cB,

                    "Blend_A": alpha,
                    "Blend_B": 1-alpha,

                    "Predicted": rf.classes_[np.argmax(proba)],

                    "P_donor": p_donor,

                    "Confidence": np.max(proba),

                    "Entropy": entropy(proba, base=2)

                })

blend_df = pd.DataFrame(results)

print("="*60)
print("Simulation completed")
print(blend_df.shape)
print("="*60)

print(blend_df.head())

blend_df.to_csv(
    "R2DI_Species_Simulation.csv",
    index=False
)

# ===========================================================
# ADD PAIR IDENTIFIER
# ===========================================================

blend_df["Pair"] = (
    blend_df["Country_A"] +
    " ↔ " +
    blend_df["Country_B"]
)

print(blend_df.head())

# ===========================================================
#  SUMMARIZE R²DI OUTPUTS
# ===========================================================

dose_summary = (
    blend_df
    .groupby(
        ["Country_A", "Country_B", "Blend_A"]
    )
    .agg(
        MeanDonorProbability=("P_donor", "mean"),
        SDDonorProbability=("P_donor", "std"),

        MeanEntropy=("Entropy", "mean"),
        SDEntropy=("Entropy", "std"),

        MeanConfidence=("Confidence", "mean"),
        SDConfidence=("Confidence", "std"),

        N=("P_donor", "count")
    )
    .reset_index()
)

print("=" * 60)
print("Dose-response summary")
print(dose_summary.shape)
print("=" * 60)

print(dose_summary.head())

# -----------------------------------------------------------
# Save outputs
# -----------------------------------------------------------

dose_summary.to_csv(
    "R2DI_Species_DoseResponse_Summary.csv",
    index=False
)

blend_df.to_csv(
    "R2DI_Species_AllSimulations.csv",
    index=False
)

print("\n✔ Saved:")
print(" - R2DI_Species_AllSimulations.csv")
print(" - R2DI_Species_DoseResponse_Summary.csv")

# ===========================================================
#  INSPECT DOSE–RESPONSE SUMMARY
# ===========================================================

print("=" * 60)
print("Dose-response summary")
print("=" * 60)

print(dose_summary.head(20))

print("\nColumns:")
print(dose_summary.columns.tolist())

print("\nNumber of Country Pairs:",
      dose_summary["Pair"].nunique() if "Pair" in dose_summary.columns
      else dose_summary.groupby(["Country_A","Country_B"]).ngroups)

print("\nNumber of Blend Levels:",
      dose_summary["Blend_A"].nunique())

print("=" * 60)

# ===========================================================
#  SIMULATION-DRIVEN ECOLOGICAL STATE TRANSITIONS
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import math
from scipy.interpolate import make_interp_spline

sns.set_theme(style="white")

# -----------------------------------------------------------
# Publication colour palette
# -----------------------------------------------------------

country_colors = {
    "Benin":"#7B3294",
    "Burkina Faso":"#D9A404",
    "China":"#E66101",
    "Finland":"#1B9E77",
    "Singapore":"#4CAF50",
    "South Africa":"#D73027",
    "USA":"#2C7FB8",
    "United Kingdom":"#CC79A7"
}

# -----------------------------------------------------------
# Pair labels
# -----------------------------------------------------------

dose_summary["Pair"] = (
    dose_summary["Country_A"] +
    " → " +
    dose_summary["Country_B"]
)

pairs = dose_summary["Pair"].unique()

# -----------------------------------------------------------
# Figure layout
# -----------------------------------------------------------

ncols = 4
nrows = math.ceil(len(pairs)/ncols)

fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(18,3.3*nrows),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

for i, pair in enumerate(pairs):

    ax = axes[i]

    sub = dose_summary[
        dose_summary["Pair"] == pair
    ].copy()

    recipient = sub.iloc[0]["Country_A"]

    colour = country_colors[recipient]

    x = sub["Blend_A"].values

    y = sub["MeanDonorProbability"].values

    upper = (
        sub["MeanDonorProbability"] +
        sub["SDDonorProbability"]
    ).values

    lower = (
        sub["MeanDonorProbability"] -
        sub["SDDonorProbability"]
    ).values

    # ------------------------------------------------------
    # Smooth interpolation
    # ------------------------------------------------------

    x_new = np.linspace(
        x.min(),
        x.max(),
        250
    )

    spline = make_interp_spline(x, y, k=3)

    spline_upper = make_interp_spline(
        x,
        upper,
        k=3
    )

    spline_lower = make_interp_spline(
        x,
        lower,
        k=3
    )

    y_new = spline(x_new)

    upper_new = spline_upper(x_new)

    lower_new = spline_lower(x_new)

    # ------------------------------------------------------
    # Confidence ribbon
    # ------------------------------------------------------

    ax.fill_between(
        x_new,
        lower_new,
        upper_new,
        color=colour,
        alpha=0.12
    )

    # ------------------------------------------------------
    # Main trajectory
    # ------------------------------------------------------

    ax.plot(
        x_new,
        y_new,
        color=colour,
        lw=4
    )

    # ------------------------------------------------------
    # MDC Threshold
    # ------------------------------------------------------

    ax.axhline(
        0.80,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8
    )

    # ------------------------------------------------------
    # Panel formatting
    # ------------------------------------------------------

    ax.set_title(
        pair,
        fontsize=13,
        fontweight="bold",
        color=colour,
        pad=8
    )

    ax.set_xlim(0,1)
    ax.set_ylim(0,1.02)

    ax.set_xticks([0,0.25,0.50,0.75,1.00])
    ax.set_xticklabels(
        ["0","0.25","0.50","0.75","1.00"],
        fontsize=11
    )

    ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0])
    ax.set_yticklabels(
        ["0","0.2","0.4","0.6","0.8","1.0"],
        fontsize=11
    )

    ax.tick_params(
        axis="both",
        width=1.2,
        length=4
    )

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)

# -----------------------------------------------------------
# Remove empty panels
# -----------------------------------------------------------

for j in range(i+1,len(axes)):
    axes[j].remove()

# -----------------------------------------------------------
# Global labels
# -----------------------------------------------------------

fig.supxlabel(
    "Donor Fraction (α)",
    fontsize=18,
    fontweight="bold",
    y=0.03
)

fig.supylabel(
    "Donor-State Probability",
    fontsize=18,
    fontweight="bold",
    x=0.04
)

fig.suptitle(
    "",
    fontsize=22,
    fontweight="bold",
    y=0.995
)

plt.tight_layout(rect=[0.05,0.05,1,0.985])

#plt.savefig(
    #"Figure2A_R2DI_DonorState_Transitions.tiff",
    #dpi=600,
    #bbox_inches="tight"
#)

plt.show()

# ===========================================================
# R²DI TRANSITION INDEX (RTI)
# ===========================================================

import numpy as np
import pandas as pd

transition_metrics = []

for pair in dose_summary["Pair"].unique():

    sub = (
        dose_summary[dose_summary["Pair"] == pair]
        .sort_values("Blend_A")
        .reset_index(drop=True)
    )

    alpha = sub["Blend_A"].values
    entropy = sub["MeanEntropy"].values
    donor = sub["MeanDonorProbability"].values

    # -----------------------------
    # Peak entropy
    # -----------------------------
    peak_idx = np.argmax(entropy)

    peak_entropy = entropy[peak_idx]

    alpha_peak = alpha[peak_idx]

    # -----------------------------
    # Width (80% of peak)
    # -----------------------------
    threshold = 0.80 * peak_entropy

    above = alpha[entropy >= threshold]

    if len(above) > 0:
        width = above.max() - above.min()
    else:
        width = 0

    # -----------------------------
    # Entropy AUC
    # -----------------------------
    auc = np.trapz(entropy, alpha)

    # -----------------------------
    # Maximum donor probability slope
    # -----------------------------
    slope = np.gradient(donor, alpha)

    max_slope = np.max(np.abs(slope))

    transition_metrics.append({

        "Pair": pair,

        "PeakEntropy": peak_entropy,

        "AlphaPeak": alpha_peak,

        "TransitionWidth": width,

        "EntropyAUC": auc,

        "MaxSlope": max_slope

    })

transition_metrics = pd.DataFrame(transition_metrics)

transition_metrics.to_csv(
    "R2DI_Species_Transition_Index.csv",
    index=False
)

print(transition_metrics.head())

"""Figures for Species Simulations"""

# ===========================================================
# SIMULATION-DRIVEN ECOLOGICAL STATE TRANSITIONS
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import math
from scipy.interpolate import make_interp_spline

sns.set_theme(style="white")

# -----------------------------------------------------------
# Publication colour palette
# -----------------------------------------------------------

country_colors = {
    "Benin":"#7B3294",
    "Burkina Faso":"#D9A404",
    "China":"#E66101",
    "Finland":"#1B9E77",
    "Singapore":"#4CAF50",
    "South Africa":"#D73027",
    "USA":"#2C7FB8",
    "United Kingdom":"#CC79A7"
}

# -----------------------------------------------------------
# Pair labels
# -----------------------------------------------------------

dose_summary["Pair"] = (
    dose_summary["Country_A"] +
    " → " +
    dose_summary["Country_B"]
)

pairs = dose_summary["Pair"].unique()

# -----------------------------------------------------------
# Figure layout
# -----------------------------------------------------------

ncols = 4
nrows = math.ceil(len(pairs)/ncols)

fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(18,3.3*nrows),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

for i, pair in enumerate(pairs):

    ax = axes[i]

    sub = dose_summary[
        dose_summary["Pair"] == pair
    ].copy()

    recipient = sub.iloc[0]["Country_A"]

    colour = country_colors[recipient]

    x = sub["Blend_A"].values

    y = sub["MeanDonorProbability"].values

    upper = (
        sub["MeanDonorProbability"] +
        sub["SDDonorProbability"]
    ).values

    lower = (
        sub["MeanDonorProbability"] -
        sub["SDDonorProbability"]
    ).values

    # ------------------------------------------------------
    # Smooth interpolation
    # ------------------------------------------------------

    x_new = np.linspace(
        x.min(),
        x.max(),
        250
    )

    spline = make_interp_spline(x, y, k=3)

    spline_upper = make_interp_spline(
        x,
        upper,
        k=3
    )

    spline_lower = make_interp_spline(
        x,
        lower,
        k=3
    )

    y_new = spline(x_new)

    upper_new = spline_upper(x_new)

    lower_new = spline_lower(x_new)

    # ------------------------------------------------------
    # Confidence ribbon
    # ------------------------------------------------------

    ax.fill_between(
        x_new,
        lower_new,
        upper_new,
        color=colour,
        alpha=0.12
    )

    # ------------------------------------------------------
    # Main trajectory
    # ------------------------------------------------------

    ax.plot(
        x_new,
        y_new,
        color=colour,
        lw=4
    )

    # ------------------------------------------------------
    # MDC Threshold
    # ------------------------------------------------------

    ax.axhline(
        0.80,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8
    )

    # ------------------------------------------------------
    # Panel formatting
    # ------------------------------------------------------

    ax.set_title(
        pair,
        fontsize=13,
        fontweight="bold",
        color=colour,
        pad=8
    )

    ax.set_xlim(0,1)
    ax.set_ylim(0,1.02)

    ax.set_xticks([0,0.25,0.50,0.75,1.00])
    ax.set_xticklabels(
        ["0","0.25","0.50","0.75","1.00"],
        fontsize=11
    )

    ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0])
    ax.set_yticklabels(
        ["0","0.2","0.4","0.6","0.8","1.0"],
        fontsize=11
    )

    ax.tick_params(
        axis="both",
        width=1.2,
        length=4
    )

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)

# -----------------------------------------------------------
# Remove empty panels
# -----------------------------------------------------------

for j in range(i+1,len(axes)):
    axes[j].remove()

# -----------------------------------------------------------
# Global labels
# -----------------------------------------------------------

fig.supxlabel(
    "Donor Fraction (α)",
    fontsize=18,
    fontweight="bold",
    y=0.03
)

fig.supylabel(
    "Donor-State Probability",
    fontsize=18,
    fontweight="bold",
    x=0.04
)

fig.suptitle(
    "",
    fontsize=22,
    fontweight="bold",
    y=0.995
)

plt.tight_layout(rect=[0.05,0.05,1,0.985])

plt.savefig(
    "Figure_R2DI_Species_DonorState_Transitions-all.tiff",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

# ===========================================================
# CLUSTER DONOR-STATE TRAJECTORIES
# ===========================================================

import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt

# -----------------------------------------------------------
# Interpolate every trajectory to common grid
# -----------------------------------------------------------

alpha_grid = np.linspace(0,1,100)

trajectory_matrix = []
pair_names = []

for pair in dose_summary["Pair"].unique():

    sub = (
        dose_summary[dose_summary["Pair"]==pair]
        .sort_values("Blend_A")
    )

    spline = make_interp_spline(
        sub["Blend_A"],
        sub["MeanDonorProbability"],
        k=3
    )

    y = spline(alpha_grid)

    trajectory_matrix.append(y)

    pair_names.append(pair)

trajectory_matrix = np.array(trajectory_matrix)

print(trajectory_matrix.shape)

import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram

# ==========================================================
# Hierarchical clustering
# ==========================================================

Z = linkage(
    trajectory_matrix,
    method="ward",
    metric="euclidean"
)

# ==========================================================
# Plot
# ==========================================================

fig, ax = plt.subplots(figsize=(15,6))

dendrogram(
    Z,
    labels=pair_names,
    leaf_rotation=90,
    leaf_font_size=8,
    color_threshold=0,          # make all branches the same color
    above_threshold_color="black",
    ax=ax
)

# Make all branches thicker
for line in ax.get_lines():
    line.set_linewidth(1.5)

# ==========================================================
# Formatting
# ==========================================================

ax.set_ylabel(
    "Ward Distance",
    fontsize=14,
    fontweight="bold",
    labelpad=10
)

ax.set_xlabel("")

# Remove top/right borders
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Thicker left/bottom axes
ax.spines["left"].set_linewidth(2)
ax.spines["bottom"].set_linewidth(2)

# Black axes
ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

# Tick formatting
ax.tick_params(
    axis="x",
    labelsize=12,
    width=1.5,
    length=4,
    color="black"
)

ax.tick_params(
    axis="y",
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

# Remove grid
ax.grid(False)

plt.tight_layout()

# ==========================================================
# Save figure
# ==========================================================

plt.savefig(
    "Figure_species_Hierarchical_Clustering.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.savefig(
    "Figure_SX_Hierarchical_Clustering.pdf",
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

# ===========================================================
# ASSIGN TRANSITION ARCHETYPES
# ===========================================================

clusters = fcluster(
    Z,
    t=5,
    criterion="maxclust"
)

cluster_df = pd.DataFrame({

    "Pair":pair_names,

    "Cluster":clusters

})

print(cluster_df.sort_values("Cluster"))

cluster_df.to_csv(
    "Species_Transition_Archetypes.csv",
    index=False
)

# ===========================================================
# Figure
# Canonical Donor-State Transition Archetypes
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.spatial.distance import cdist
from scipy.interpolate import make_interp_spline

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, axes = plt.subplots(
    2,
    3,
    figsize=(14, 8),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

panel_labels = ["A", "B", "C", "D", "E"]

# -----------------------------------------------------------
# Plot each archetype
# -----------------------------------------------------------

for i, cluster in enumerate(sorted(cluster_df.Cluster.unique())):

    ax = axes[i]

    members = (
        cluster_df[
            cluster_df.Cluster == cluster
        ]
        .reset_index(drop=True)
    )

    member_idx = [
        pair_names.index(p)
        for p in members["Pair"]
    ]

    member_curves = trajectory_matrix[member_idx]

    centroid = member_curves.mean(axis=0)

    distances = cdist(
        member_curves,
        centroid.reshape(1, -1),
        metric="euclidean"
    ).flatten()

    medoid = np.argmin(distances)

    representative = members.iloc[medoid]["Pair"]

    sub = (
        dose_summary[
            dose_summary["Pair"] == representative
        ]
        .sort_values("Blend_A")
    )

    x = sub["Blend_A"].values

    y = sub["MeanDonorProbability"].values

    upper = (
        sub["MeanDonorProbability"] +
        sub["SDDonorProbability"]
    ).values

    lower = (
        sub["MeanDonorProbability"] -
        sub["SDDonorProbability"]
    ).values

    x_new = np.linspace(0, 1, 300)

    spline = make_interp_spline(x, y, k=3)
    spline_upper = make_interp_spline(x, upper, k=3)
    spline_lower = make_interp_spline(x, lower, k=3)

    y_new = spline(x_new)
    upper_new = spline_upper(x_new)
    lower_new = spline_lower(x_new)

    donor = representative.split(" → ")[0]

    colour = country_colors[donor]

    # -------------------------------------------------------
    # Confidence ribbon
    # -------------------------------------------------------

    ax.fill_between(
        x_new,
        lower_new,
        upper_new,
        color=colour,
        alpha=0.10,
        zorder=1
    )

    # -------------------------------------------------------
    # Main trajectory
    # -------------------------------------------------------

    ax.plot(
        x_new,
        y_new,
        color=colour,
        linewidth=4,
        solid_capstyle="round",
        zorder=3
    )

    # -------------------------------------------------------
    # MDC threshold
    # -------------------------------------------------------

    ax.axhline(
        0.80,
        color="0.55",
        linestyle=(0, (4, 2)),
        linewidth=0.8,
        zorder=0
    )

    # -------------------------------------------------------
    # Panel label
    # -------------------------------------------------------

    ax.text(
        -0.12,
        1.05,
        panel_labels[i],
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold"
    )

    # -------------------------------------------------------
    # Title
    # -------------------------------------------------------

    ax.set_title(
        f"Archetype {cluster}\n(n = {len(members)})",
        fontsize=13,
        fontweight="bold",
        color="black",
        pad=8
    )

    # -------------------------------------------------------
    # Representative pair
    # -------------------------------------------------------

    ax.text(
        0.03,
        0.05,
        representative,
        transform=ax.transAxes,
        fontsize=8.5,
        style="italic",
        ha="left",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="0.80",
            linewidth=0.8,
            alpha=0.95
        )
    )

    # -------------------------------------------------------
    # Axes
    # -------------------------------------------------------

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.set_xticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    ax.tick_params(
        axis="both",
        labelsize=10,
        width=1.5,
        length=4,
        color="black"
    )

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(2)
    ax.spines["bottom"].set_linewidth(2)

    ax.spines["left"].set_color("black")
    ax.spines["bottom"].set_color("black")

# -----------------------------------------------------------
# Hide unused subplot
# -----------------------------------------------------------

for j in range(len(cluster_df.Cluster.unique()), len(axes)):
    axes[j].axis("off")

# -----------------------------------------------------------
# Global labels
# -----------------------------------------------------------

fig.supxlabel(
    "Donor Fraction (α)",
    fontsize=18,
    fontweight="bold",
    y=0.04
)

fig.supylabel(
    "Donor-State Probability",
    fontsize=18,
    fontweight="bold",
    x=0.04
)



# -----------------------------------------------------------
# Layout
# -----------------------------------------------------------

fig.subplots_adjust(
    left=0.09,
    right=0.98,
    bottom=0.12,
    top=0.82,
    wspace=0.13,
    hspace=0.90
)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_Species_Canonical_Donor_State_Archetypes.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
# FIGURE- ENTROPY TRAJECTORIES
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import math
from scipy.interpolate import make_interp_spline

sns.set_theme(style="white")

# -----------------------------------------------------------
# Same colour palette as Figure 2A
# -----------------------------------------------------------

country_colors = {
    "Benin":"#7B3294",
    "Burkina Faso":"#D9A404",
    "China":"#E66101",
    "Finland":"#1B9E77",
    "Singapore":"#4CAF50",
    "South Africa":"#D73027",
    "USA":"#2C7FB8",
    "United Kingdom":"#CC79A7"
}

# -----------------------------------------------------------
# Pair labels
# -----------------------------------------------------------

dose_summary["Pair"] = (
    dose_summary["Country_A"] +
    " → " +
    dose_summary["Country_B"]
)

pairs = dose_summary["Pair"].unique()

# -----------------------------------------------------------
# Layout
# -----------------------------------------------------------

ncols = 4
nrows = math.ceil(len(pairs)/ncols)

fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(18,3.3*nrows),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

# Maximum possible entropy
max_entropy = np.log2(len(countries))

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

for i, pair in enumerate(pairs):

    ax = axes[i]

    sub = (
        dose_summary[dose_summary["Pair"] == pair]
        .sort_values("Blend_A")
        .reset_index(drop=True)
    )

    recipient = sub.iloc[0]["Country_A"]

    colour = country_colors[recipient]

    x = sub["Blend_A"].values

    y = sub["MeanEntropy"].values

    upper = (
        sub["MeanEntropy"] +
        sub["SDEntropy"]
    ).values

    lower = (
        sub["MeanEntropy"] -
        sub["SDEntropy"]
    ).values

    # ---------------------------------------------
    # Smooth interpolation
    # ---------------------------------------------

    x_new = np.linspace(0,1,250)

    spline = make_interp_spline(x,y,k=3)
    spline_upper = make_interp_spline(x,upper,k=3)
    spline_lower = make_interp_spline(x,lower,k=3)

    y_new = spline(x_new)
    upper_new = spline_upper(x_new)
    lower_new = spline_lower(x_new)

    # ---------------------------------------------
    # Ribbon
    # ---------------------------------------------

    ax.fill_between(
        x_new,
        lower_new,
        upper_new,
        color=colour,
        alpha=0.12
    )

    # ---------------------------------------------
    # Curve
    # ---------------------------------------------

    ax.plot(
        x_new,
        y_new,
        color=colour,
        lw=4
    )

    # ---------------------------------------------
    # Maximum entropy reference
    # ---------------------------------------------

    ax.axhline(
        max_entropy,
        color="gray",
        ls="--",
        lw=1.2,
        alpha=0.8
    )

    # ---------------------------------------------
    # Peak entropy
    # ---------------------------------------------

    peak = np.argmax(y)

    ax.scatter(
        x[peak],
        y[peak],
        s=70,
        marker="o",
        color="gold",
        edgecolor="black",
        linewidth=0.6,
        zorder=5
    )

    # ---------------------------------------------
    # Titles
    # ---------------------------------------------

    ax.set_title(
        pair,
        fontsize=13,
        fontweight="bold",
        color=colour
    )

    ax.set_xlim(0,1)

    ax.set_ylim(0,max_entropy+0.2)

    ax.set_xticks([0,0.25,0.50,0.75,1.00])

    ax.set_xticklabels(
        ["0","0.25","0.50","0.75","1.00"],
        fontsize=11
    )

    ax.tick_params(
        labelsize=11,
        width=1.2
    )

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)

# Remove empty panels
for j in range(i+1,len(axes)):
    axes[j].remove()

fig.supxlabel(
    "Donor Fraction (α)",
    fontsize=18,
    fontweight="bold"
)

fig.supylabel(
    "Entropy",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(rect=[0.05,0.05,1,0.985])

plt.savefig(
    "Figure_Specie_EntropyTrajectories-all.tiff",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

# ===========================================================
# Figure
# Canonical Ecological Uncertainty Archetypes
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.spatial.distance import cdist
from scipy.interpolate import make_interp_spline

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, axes = plt.subplots(
    2,
    3,
    figsize=(14,8),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

panel_labels = ["A","B","C","D","E"]

# -----------------------------------------------------------
# Plot each archetype
# -----------------------------------------------------------

for i, cluster in enumerate(sorted(cluster_df.Cluster.unique())):

    ax = axes[i]

    members = (
        cluster_df[
            cluster_df.Cluster == cluster
        ]
        .reset_index(drop=True)
    )

    member_idx = [
        pair_names.index(p)
        for p in members["Pair"]
    ]

    member_curves = trajectory_matrix[member_idx]

    centroid = member_curves.mean(axis=0)

    distances = cdist(
        member_curves,
        centroid.reshape(1,-1),
        metric="euclidean"
    ).flatten()

    medoid = np.argmin(distances)

    representative = members.iloc[medoid]["Pair"]

    # -------------------------------------------------------
    # Entropy trajectory
    # -------------------------------------------------------

    sub = (
        dose_summary[
            dose_summary["Pair"] == representative
        ]
        .sort_values("Blend_A")
    )

    x = sub["Blend_A"].values

    y = sub["MeanEntropy"].values

    upper = (
        sub["MeanEntropy"] +
        sub["SDEntropy"]
    ).values

    lower = (
        sub["MeanEntropy"] -
        sub["SDEntropy"]
    ).values

    x_new = np.linspace(0,1,300)

    spline = make_interp_spline(x,y,k=3)
    spline_upper = make_interp_spline(x,upper,k=3)
    spline_lower = make_interp_spline(x,lower,k=3)

    y_new = spline(x_new)
    upper_new = spline_upper(x_new)
    lower_new = spline_lower(x_new)

    donor = representative.split(" → ")[0]

    colour = country_colors[donor]

    # -------------------------------------------------------
    # Confidence ribbon
    # -------------------------------------------------------

    ax.fill_between(
        x_new,
        lower_new,
        upper_new,
        color=colour,
        alpha=0.10,
        zorder=1
    )

    # -------------------------------------------------------
    # Main trajectory
    # -------------------------------------------------------

    ax.plot(
        x_new,
        y_new,
        color=colour,
        linewidth=4,
        solid_capstyle="round",
        zorder=3
    )

    # -------------------------------------------------------
    # Peak entropy
    # -------------------------------------------------------

    peak = np.argmax(y_new)

    ax.scatter(
        x_new[peak],
        y_new[peak],
        s=90,
        color="gold",
        edgecolor="black",
        linewidth=0.8,
        zorder=5
    )

    # -------------------------------------------------------
    # Panel label
    # -------------------------------------------------------

    ax.text(
        -0.12,
        1.05,
        panel_labels[i],
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold"
    )

    # -------------------------------------------------------
    # Title
    # -------------------------------------------------------

    ax.set_title(
        f"Archetype {cluster}\n(n = {len(members)})",
        fontsize=13,
        fontweight="bold",
        color="black",
        pad=8
    )

    # -------------------------------------------------------
    # Representative pair
    # -------------------------------------------------------

    ax.text(
        0.03,
        0.05,
        representative,
        transform=ax.transAxes,
        fontsize=8.5,
        style="italic",
        ha="left",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="0.80",
            linewidth=0.8,
            alpha=0.95
        )
    )

    # -------------------------------------------------------
    # Axes
    # -------------------------------------------------------

    ax.set_xlim(0,1)

    ymax = np.log2(len(countries))
    ax.set_ylim(0, ymax + 0.15)

    ax.set_xticks([0,0.25,0.50,0.75,1.00])

    ax.tick_params(
        axis="both",
        labelsize=10,
        width=1.5,
        length=4,
        color="black"
    )

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(2)
    ax.spines["bottom"].set_linewidth(2)

    ax.spines["left"].set_color("black")
    ax.spines["bottom"].set_color("black")

# -----------------------------------------------------------
# Hide unused subplot
# -----------------------------------------------------------

for j in range(len(cluster_df.Cluster.unique()), len(axes)):
    axes[j].axis("off")

# -----------------------------------------------------------
# Global labels
# -----------------------------------------------------------

fig.supxlabel(
    "Donor Fraction (α)",
    fontsize=18,
    fontweight="bold",
    y=0.04
)

fig.supylabel(
    "Ecological Uncertainty (bits)",
    fontsize=18,
    fontweight="bold",
    x=0.04
)



# -----------------------------------------------------------
# Layout
# -----------------------------------------------------------

fig.subplots_adjust(
    left=0.09,
    right=0.98,
    bottom=0.12,
    top=0.82,
    wspace=0.13,
    hspace=0.90
)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_Species_Canonical_Uncertainty_Archetypes.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

"""Metrices"""

# ===========================================================
# BLOCK XX — ECOLOGICAL TRANSITION POINT (ETP)
# ===========================================================

import numpy as np
import pandas as pd

etp_results = []

for pair in blend_df["Pair"].unique():

    sub = (
        blend_df[
            blend_df["Pair"] == pair
        ]
        .sort_values("Blend_A")
        .reset_index(drop=True)
    )

    donor = sub.iloc[0]["Country_A"]
    recipient = sub.iloc[0]["Country_B"]

    preds = sub["Predicted"].values
    alpha = sub["Blend_A"].values

    etp = np.nan
    switch_from = None
    switch_to = None

    # -----------------------------------------------
    # First ecological state transition
    # -----------------------------------------------

    for i in range(1, len(preds)):

        if preds[i] != preds[i-1]:

            etp = alpha[i]

            switch_from = preds[i-1]
            switch_to = preds[i]

            break

    etp_results.append({

        "Pair": pair,

        "Donor": donor,

        "Recipient": recipient,

        "ETP": etp,

        "Switch_From": switch_from,

        "Switch_To": switch_to

    })

etp_df = pd.DataFrame(etp_results)

print("="*60)
print("Ecological Transition Point")
print("="*60)

print(etp_df.head())

etp_df.to_csv(
    "R2DI_Species_ETP_Table.csv",
    index=False
)

print("\nSaved:")
print("R2DI_ETP_Table.csv")

# ===========================================================
# Ecological Transition Point (ETP)
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Build ETP matrix
# -----------------------------------------------------------

countries = sorted(
    set(etp_df["Donor"]) |
    set(etp_df["Recipient"])
)

etp_matrix = pd.DataFrame(
    np.nan,
    index=countries,
    columns=countries
)

for _, row in etp_df.iterrows():

    etp_matrix.loc[
        row["Recipient"],
        row["Donor"]
    ] = row["ETP"]

# Blank diagonal
np.fill_diagonal(
    etp_matrix.values,
    np.nan
)

# -----------------------------------------------------------
# Colormap
# -----------------------------------------------------------

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("#F5F5F5")      # light grey diagonal

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.6, 8))

hm = sns.heatmap(

    etp_matrix,

    cmap=cmap,

    vmin=0,
    vmax=1,

    square=True,

    annot=True,
    fmt=".2f",

    linewidths=0.5,
    linecolor="white",

    annot_kws={
        "fontsize":10,
        "fontweight":"bold"
    },

    cbar_kws={
        "shrink":0.90,
        "pad":0.05
    },

    ax=ax
)

# -----------------------------------------------------------
# Axis labels
# -----------------------------------------------------------

ax.set_xlabel(
    "Donor Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

ax.set_ylabel(
    "Recipient Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

# No title
ax.set_title("")

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(
    axis="x",
    rotation=45,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

ax.tick_params(
    axis="y",
    rotation=0,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

# -----------------------------------------------------------
# Colorbar
# -----------------------------------------------------------

cbar = hm.collections[0].colorbar

cbar.set_label(
    "Transition Point (α)",
    fontsize=13,
    fontweight="bold"
)

cbar.ax.tick_params(
    labelsize=11,
    width=1.2,
    length=4
)

# -----------------------------------------------------------
# Black outer border
# -----------------------------------------------------------

for spine in ax.spines.values():

    spine.set_visible(True)
    spine.set_linewidth(2)
    spine.set_color("black")

# -----------------------------------------------------------
# Tight layout
# -----------------------------------------------------------

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_species_Ecological_Transition_Point.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
# MINIMAL DETECTABLE CONTAMINATION (MDC)
# ===========================================================

import numpy as np
import pandas as pd

mdc_results = []

for pair in blend_df["Pair"].unique():

    sub = (
        blend_df[
            blend_df["Pair"] == pair
        ]
        .sort_values("Blend_A")
    )

    donor = sub.iloc[0]["Country_A"]
    recipient = sub.iloc[0]["Country_B"]

    summary = (
        sub
        .groupby("Blend_A")["P_donor"]
        .mean()
        .reset_index()
    )

    alpha = summary["Blend_A"].values
    donor_prob = summary["P_donor"].values

    mdc = np.nan

    idx = np.where(
        donor_prob >= 0.80
    )[0]

    if len(idx) > 0:

        mdc = alpha[idx[0]]

    mdc_results.append({

        "Pair": pair,

        "Donor": donor,

        "Recipient": recipient,

        "MDC": mdc

    })

mdc_df = pd.DataFrame(mdc_results)

print("="*60)
print("Minimal Detectable Contamination")
print("="*60)

print(mdc_df.head())

mdc_df.to_csv(
    "R2DI_species_MDC_Table.csv",
    index=False
)

print("\nSaved:")
print("R2DI_MDC_Table.csv")

# ===========================================================
# Figure 3A
# Minimal Detectable Contamination (MDC)
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Build MDC matrix
# -----------------------------------------------------------

countries = sorted(
    set(mdc_df["Donor"]) |
    set(mdc_df["Recipient"])
)

mdc_matrix = pd.DataFrame(
    np.nan,
    index=countries,
    columns=countries
)

for _, row in mdc_df.iterrows():

    mdc_matrix.loc[
        row["Recipient"],
        row["Donor"]
    ] = row["MDC"]

# Blank diagonal

np.fill_diagonal(
    mdc_matrix.values,
    np.nan
)

# -----------------------------------------------------------
# Colormap
# -----------------------------------------------------------

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("#F5F5F5")      # light gray diagonal

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.6,8))

hm = sns.heatmap(

    mdc_matrix,

    cmap=cmap,

    vmin=0,
    vmax=1,

    square=True,

    annot=True,
    fmt=".2f",

    linewidths=0.5,
    linecolor="white",

    annot_kws={
        "fontsize":10,
        "fontweight":"bold"
    },

    cbar_kws={
        "shrink":0.90,
        "pad":0.05
    },

    ax=ax
)

# -----------------------------------------------------------
# Axis labels
# -----------------------------------------------------------

ax.set_xlabel(
    "Donor Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

ax.set_ylabel(
    "Recipient Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

# No title
ax.set_title("")

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(
    axis="x",
    rotation=45,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

ax.tick_params(
    axis="y",
    rotation=0,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

# -----------------------------------------------------------
# Colour bar
# -----------------------------------------------------------

cbar = hm.collections[0].colorbar

cbar.set_label(
    "Minimal Detectable Contamination (α)",
    fontsize=13,
    fontweight="bold"
)

cbar.ax.tick_params(
    labelsize=11,
    width=1.2,
    length=4
)

# -----------------------------------------------------------
# Black outer border
# -----------------------------------------------------------

for spine in ax.spines.values():

    spine.set_visible(True)
    spine.set_linewidth(2)
    spine.set_color("black")

# -----------------------------------------------------------
# Tight layout
# -----------------------------------------------------------

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_Species_MDC_Matrix.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
#  TRANSITION vs DETECTION
# ===========================================================

transition_df = (

    etp_df.merge(

        mdc_df,

        on=["Pair","Donor","Recipient"]

    )

)

transition_df["DetectionLag"] = (

    transition_df["MDC"]

    -

    transition_df["ETP"]

)

print(transition_df.head())

transition_df.to_csv(

    "R2DI_Species_Transition_vs_Detection.csv",

    index=False

)

# ===========================================================
#  ECOLOGICAL DOMINANCE MATRIX (R²DI)
# Based on Ecological Transition Point (ETP)
# ===========================================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="white")

# -----------------------------------------------------------
# Countries
# -----------------------------------------------------------

countries = sorted(
    list(
        set(etp_df["Donor"]) |
        set(etp_df["Recipient"])
    )
)

dominance = pd.DataFrame(
    0,
    index=countries,
    columns=countries,
    dtype=int
)

# -----------------------------------------------------------
# Pairwise ecological competition
# -----------------------------------------------------------

for donor in countries:

    for recipient in countries:

        if donor == recipient:
            continue

        forward = etp_df[
            (etp_df["Donor"] == donor) &
            (etp_df["Recipient"] == recipient)
        ]

        reverse = etp_df[
            (etp_df["Donor"] == recipient) &
            (etp_df["Recipient"] == donor)
        ]

        if len(forward) == 0 or len(reverse) == 0:
            continue

        etp_forward = forward.iloc[0]["ETP"]
        etp_reverse = reverse.iloc[0]["ETP"]

        # --------------------------------------------
        # Lower ETP = stronger ecological dominance
        # --------------------------------------------

        if etp_forward < etp_reverse:

            dominance.loc[donor, recipient] = 1

        elif etp_reverse < etp_forward:

            dominance.loc[recipient, donor] = 1

# -----------------------------------------------------------
# Remove diagonal
# -----------------------------------------------------------

np.fill_diagonal(
    dominance.values,
    0
)

print(dominance)

# ===========================================================
# Figure
# Pairwise Ecological Dominance Strength
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Countries
# -----------------------------------------------------------

countries = sorted(
    list(
        set(etp_df["Donor"]) |
        set(etp_df["Recipient"])
    )
)

# -----------------------------------------------------------
# Dominance Margin Matrix
# Δ = ETP(recipient→donor) − ETP(donor→recipient)
# Positive Δ = donor dominates recipient
# -----------------------------------------------------------

dominance_margin = pd.DataFrame(
    np.nan,
    index=countries,
    columns=countries
)

for donor in countries:

    for recipient in countries:

        if donor == recipient:
            continue

        forward = etp_df[
            (etp_df["Donor"] == donor) &
            (etp_df["Recipient"] == recipient)
        ]

        reverse = etp_df[
            (etp_df["Donor"] == recipient) &
            (etp_df["Recipient"] == donor)
        ]

        if len(forward) == 0 or len(reverse) == 0:
            continue

        delta = (
            reverse.iloc[0]["ETP"] -
            forward.iloc[0]["ETP"]
        )

        dominance_margin.loc[
            donor,
            recipient
        ] = delta

# -----------------------------------------------------------
# Blank diagonal
# -----------------------------------------------------------

np.fill_diagonal(
    dominance_margin.values,
    np.nan
)

# -----------------------------------------------------------
# Colormap
# -----------------------------------------------------------

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("#F5F5F5")

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.6,8))

hm = sns.heatmap(

    dominance_margin,

    cmap=cmap,

    center=0,

    vmin=-1,
    vmax=1,

    square=True,

    annot=True,
    fmt=".2f",

    linewidths=0.5,
    linecolor="white",

    annot_kws={
        "fontsize":10,
        "fontweight":"bold"
    },

    cbar_kws={
        "shrink":0.90,
        "pad":0.05
    },

    ax=ax
)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(
    "Recipient Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

ax.set_ylabel(
    "Donor Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

# No title
ax.set_title("")

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(
    axis="x",
    rotation=45,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

ax.tick_params(
    axis="y",
    rotation=0,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

# -----------------------------------------------------------
# Colorbar
# -----------------------------------------------------------

cbar = hm.collections[0].colorbar

cbar.set_label(
    "Dominance Margin (ΔETP)",
    fontsize=13,
    fontweight="bold"
)

cbar.ax.tick_params(
    labelsize=11,
    width=1.2,
    length=4
)

# -----------------------------------------------------------
# Outer border
# -----------------------------------------------------------

for spine in ax.spines.values():

    spine.set_visible(True)
    spine.set_linewidth(2)
    spine.set_color("black")

# -----------------------------------------------------------
# Layout
# -----------------------------------------------------------

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_Species_Dominance_Strength.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# -----------------------------------------------------------
# Export matrix
# -----------------------------------------------------------

dominance_margin.to_csv(
    "Dominance_Species_Margin_Matrix.csv"
)

"""R2DI SIMULATION ON ARG-VF FUNCTIONAL MATRIX"""

# ===========================================================
# LOAD ARG–VF MECHANISM MATRIX
# ===========================================================

mechanism = pd.read_csv(
    "Mechanism_CLR_batch_corrected_v1.tsv"
)

# Sample IDs become the index
mechanism = mechanism.set_index(
    mechanism.columns[0]
)

print("="*60)
print("Mechanism matrix")
print("="*60)

print(mechanism.shape)

print()

print(mechanism.head())

# ===========================================================
#  ALIGN WITH METADATA
# ===========================================================

common = mechanism.index.intersection(meta.index)

mechanism = mechanism.loc[common]

meta_mechanism = meta.loc[common]

mechanism = mechanism.loc[meta_mechanism.index]

print("="*60)
print("Aligned mechanism matrix")
print("="*60)

print(mechanism.shape)

print(meta_mechanism.shape)

# ===========================================================
#  BUILD ARG–VF MECHANISM PROFILES
# ===========================================================

# -----------------------------------------------------------
# Matrix
# -----------------------------------------------------------

X_mechanism = mechanism.values

mechanism_names = mechanism.columns.tolist()

# -----------------------------------------------------------
# Samples × Mechanisms
# -----------------------------------------------------------

pivot_df_mechanism = pd.DataFrame(

    X_mechanism,

    index=mechanism.index,

    columns=mechanism_names

)

pivot_df_mechanism["Country"] = meta_mechanism["Country"].values
pivot_df_mechanism["Continent"] = meta_mechanism["Continent"].values
pivot_df_mechanism["Group"] = meta_mechanism["Group"].values

# -----------------------------------------------------------
# Country profiles
# -----------------------------------------------------------

countries_mechanism = sorted(
    meta_mechanism["Country"].unique()
)

mechanism_profiles = {}

for country in countries_mechanism:

    mechanism_profiles[country] = (

        pivot_df_mechanism[
            pivot_df_mechanism["Country"] == country
        ][mechanism_names].values

    )

print("="*60)
print("Mechanism representations")
print("="*60)

for c in countries_mechanism:

    print(

        f"{c:<20}",

        "Samples =",

        mechanism_profiles[c].shape[0],

        "Features =",

        mechanism_profiles[c].shape[1]

    )

print("="*60)
print("Total countries:",len(countries_mechanism))
print("="*60)

# ===========================================================
# REPEATED STRATIFIED CROSS-VALIDATION
# ARG–VF MECHANISM MATRIX
# ===========================================================

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    make_scorer
)

import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------------------------------
# Feature matrix
# -----------------------------------------------------------

X = mechanism.values
y = meta_mechanism["Country"].values

# -----------------------------------------------------------
# Hold-out split
# -----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    stratify=y,

    random_state=42

)

# -----------------------------------------------------------
# Random Forest
# -----------------------------------------------------------

rf_mechanism = RandomForestClassifier(

    n_estimators=500,

    max_depth=None,

    max_features=0.5,

    min_samples_leaf=1,

    class_weight="balanced",

    random_state=42,

    n_jobs=-1

)

# -----------------------------------------------------------
# Repeated Stratified Cross-Validation
# -----------------------------------------------------------

cv = RepeatedStratifiedKFold(

    n_splits=5,

    n_repeats=10,

    random_state=42

)

scoring = {

    "Accuracy":"accuracy",

    "Balanced Accuracy":"balanced_accuracy",

    "Precision":make_scorer(
        precision_score,
        average="macro"
    ),

    "Recall":make_scorer(
        recall_score,
        average="macro"
    ),

    "F1":make_scorer(
        f1_score,
        average="macro"
    )

}

cv_results = cross_validate(

    rf_mechanism,

    X_train,

    y_train,

    cv=cv,

    scoring=scoring,

    n_jobs=-1,

    return_train_score=False

)

# -----------------------------------------------------------
# Hold-out Validation
# -----------------------------------------------------------

rf_mechanism.fit(

    X_train,

    y_train

)

pred = rf_mechanism.predict(
    X_test
)

holdout = {

    "Accuracy":accuracy_score(
        y_test,
        pred
    ),

    "Balanced Accuracy":balanced_accuracy_score(
        y_test,
        pred
    ),

    "Precision":precision_score(
        y_test,
        pred,
        average="macro"
    ),

    "Recall":recall_score(
        y_test,
        pred,
        average="macro"
    ),

    "F1":f1_score(
        y_test,
        pred,
        average="macro"
    ),

    "Kappa":cohen_kappa_score(
        y_test,
        pred
    )

}

print("\nHold-out Validation")

print(
    pd.Series(holdout)
)

# -----------------------------------------------------------
# Save summary
# -----------------------------------------------------------

summary = []

for metric in scoring.keys():

    values = cv_results[
        f"test_{metric}"
    ]

    summary.append({

        "Metric":metric,

        "Mean":values.mean(),

        "SD":values.std(),

        "Hold-out":holdout[metric]

    })

summary = pd.DataFrame(summary)

summary.to_csv(

    "Mechanism_RF_CV_Performance.csv",

    index=False

)

print(summary)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================
# Create dataframe for plotting
# ==========================================================

plot_df = []

for metric in scoring.keys():

    scores = cv_results[f"test_{metric}"]

    for score in scores:

        plot_df.append({
            "Metric": metric,
            "Score": score
        })

plot_df = pd.DataFrame(plot_df)

# ==========================================================
# Plot settings
# ==========================================================

sns.set_theme(style="white", context="paper")

fig, ax = plt.subplots(figsize=(8.6,5.2))

# ==========================================================
# Boxplots
# ==========================================================

sns.boxplot(
    data=plot_df,
    x="Metric",
    y="Score",
    width=0.42,
    showfliers=False,
    color="white",
    linewidth=1.8,
    boxprops=dict(
        edgecolor="black",
        facecolor="white"
    ),
    whiskerprops=dict(
        color="black",
        linewidth=1.6
    ),
    capprops=dict(
        color="black",
        linewidth=1.6
    ),
    medianprops=dict(
        color="#C62828",
        linewidth=2.3
    ),
    ax=ax
)

# ==========================================================
# Hold-out performance
# ==========================================================

for i, metric in enumerate(scoring.keys()):

    ax.scatter(
        i,
        holdout[metric],
        marker="D",
        s=90,
        color="#B22222",
        edgecolor="black",
        linewidth=0.8,
        zorder=20,
        label="Independent hold-out" if i == 0 else None
    )

# ==========================================================
# Axis formatting
# ==========================================================

# Option 1 (recommended): automatic limits
ymin = min(
    plot_df["Score"].min(),
    min(holdout.values())
) - 0.01

ymax = max(
    plot_df["Score"].max(),
    max(holdout.values())
) + 0.005

ax.set_ylim(ymin, min(1.00, ymax))

# Option 2: if you want exactly the same scale as the species figure
# ax.set_ylim(0.80, 1.00)

ax.set_xlabel("")

ax.set_ylabel(
    "Mechanism Performance Score",
    fontsize=14,
    fontweight="bold",
    labelpad=12
)

# ==========================================================
# Tick formatting
# ==========================================================

ax.tick_params(
    axis="x",
    labelsize=12,
    width=2,
    length=5,
    color="black"
)

ax.tick_params(
    axis="y",
    labelsize=12,
    width=2,
    length=5,
    color="black"
)

# ==========================================================
# Remove gridlines
# ==========================================================

ax.grid(False)

# ==========================================================
# Keep only left and bottom axes
# ==========================================================

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(2)
ax.spines["bottom"].set_linewidth(2)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

# ==========================================================
# Legend
# ==========================================================

ax.legend(
    frameon=False,
    fontsize=11,
    loc="upper right"
)

plt.tight_layout()

# ==========================================================
# Save
# ==========================================================

plt.savefig(
    "Figure_RF_CV_MECHANISM.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
# R²DI SIMULATION ENGINE
# ARG–VF MECHANISM MATRIX
# ===========================================================

from scipy.stats import entropy

results_mechanism = []

for cA in countries_mechanism:

    for cB in countries_mechanism:

        if cA == cB:
            continue

        print(f"Simulating {cA} → {cB}")

        samples_A = mechanism_profiles[cA]      # Donor
        samples_B = mechanism_profiles[cB]      # Recipient

        n_samples = min(samples_A.shape[0], samples_B.shape[0])

        donor_idx = np.where(rf_mechanism.classes_ == cA)[0][0]

        for alpha in blend_ratios:

            for i in range(n_samples):

                blend = (
                    alpha * samples_A[i] +
                    (1 - alpha) * samples_B[i]
                )

                proba = rf_mechanism.predict_proba(
                    blend.reshape(1,-1)
                )[0]

                p_donor = proba[donor_idx]

                results_mechanism.append({

                    "Country_A": cA,
                    "Country_B": cB,

                    "Blend_A": alpha,
                    "Blend_B": 1-alpha,

                    "Predicted": rf_mechanism.classes_[np.argmax(proba)],

                    "P_donor": p_donor,

                    "Confidence": np.max(proba),

                    "Entropy": entropy(proba, base=2)

                })

blend_df_mechanism = pd.DataFrame(results_mechanism)

print("="*60)
print("Mechanism Simulation completed")
print(blend_df_mechanism.shape)
print("="*60)

print(blend_df_mechanism.head())

blend_df_mechanism.to_csv(
    "R2DI_Mechanism_Simulation.csv",
    index=False
)

# ===========================================================
# MECHANISM DOSE SUMMARY
# ===========================================================

dose_summary_mechanism = (
    blend_df_mechanism
    .groupby(
        ["Country_A","Country_B","Blend_A"]
    )
    .agg(
        MeanDonorProbability=("P_donor","mean"),
        SDDonorProbability=("P_donor","std"),
        MeanEntropy=("Entropy","mean"),
        SDEntropy=("Entropy","std")
    )
    .reset_index()
)

print("="*60)
print("Mechanism Dose Summary")
print("="*60)

print(dose_summary_mechanism.shape)
print(dose_summary_mechanism.head())

dose_summary_mechanism.to_csv(
    "Mechanism_DoseSummary.csv",
    index=False
)

# ===========================================================
#  ECOLOGICAL TRANSITION POINT (MECHANISMS)
# ===========================================================

import numpy as np
import pandas as pd

etp_results_mechanism = []

blend_df_mechanism["Pair"] = (
    blend_df_mechanism["Country_A"] +
    " → " +
    blend_df_mechanism["Country_B"]
)

for pair in blend_df_mechanism["Pair"].unique():

    sub = (
        blend_df_mechanism[
            blend_df_mechanism["Pair"] == pair
        ]
        .sort_values("Blend_A")
        .reset_index(drop=True)
    )

    donor = sub.iloc[0]["Country_A"]
    recipient = sub.iloc[0]["Country_B"]

    preds = sub["Predicted"].values
    alpha = sub["Blend_A"].values

    etp = np.nan
    switch_from = None
    switch_to = None

    for i in range(1, len(preds)):

        if preds[i] != preds[i-1]:

            etp = alpha[i]
            switch_from = preds[i-1]
            switch_to = preds[i]

            break

    etp_results_mechanism.append({

        "Pair":pair,

        "Donor":donor,

        "Recipient":recipient,

        "ETP":etp,

        "Switch_From":switch_from,

        "Switch_To":switch_to

    })

etp_df_mechanism = pd.DataFrame(
    etp_results_mechanism
)

print(etp_df_mechanism.head())

etp_df_mechanism.to_csv(
    "Mechanism_ETP_Table.csv",
    index=False
)

# ===========================================================
# MECHANISM MDC
# ===========================================================

mdc_results_mechanism = []

for pair in blend_df_mechanism["Pair"].unique():

    sub = (
        blend_df_mechanism[
            blend_df_mechanism["Pair"]==pair
        ]
        .sort_values("Blend_A")
    )

    donor = sub.iloc[0]["Country_A"]
    recipient = sub.iloc[0]["Country_B"]

    summary = (
        sub
        .groupby("Blend_A")["P_donor"]
        .mean()
        .reset_index()
    )

    alpha = summary["Blend_A"].values
    donor_prob = summary["P_donor"].values

    mdc = np.nan

    idx = np.where(
        donor_prob >= 0.80
    )[0]

    if len(idx)>0:

        mdc = alpha[idx[0]]

    mdc_results_mechanism.append({

        "Pair":pair,

        "Donor":donor,

        "Recipient":recipient,

        "MDC":mdc

    })

mdc_df_mechanism = pd.DataFrame(
    mdc_results_mechanism
)

print(mdc_df_mechanism.head())

mdc_df_mechanism.to_csv(
    "Mechanism_MDC_Table.csv",
    index=False
)

# ===========================================================
#  MECHANISM TRANSITION ASYMMETRY
# ===========================================================

import numpy as np
import pandas as pd

countries_mechanism = sorted(
    list(
        set(etp_df_mechanism["Donor"]) |
        set(etp_df_mechanism["Recipient"])
    )
)

dominance_margin_mechanism = pd.DataFrame(
    np.nan,
    index=countries_mechanism,
    columns=countries_mechanism
)

for donor in countries_mechanism:

    for recipient in countries_mechanism:

        if donor == recipient:
            continue

        forward = etp_df_mechanism[
            (etp_df_mechanism["Donor"]==donor) &
            (etp_df_mechanism["Recipient"]==recipient)
        ]

        reverse = etp_df_mechanism[
            (etp_df_mechanism["Donor"]==recipient) &
            (etp_df_mechanism["Recipient"]==donor)
        ]

        if len(forward)==0 or len(reverse)==0:
            continue

        delta = (
            reverse.iloc[0]["ETP"]
            -
            forward.iloc[0]["ETP"]
        )

        dominance_margin_mechanism.loc[
            donor,
            recipient
        ] = delta

np.fill_diagonal(
    dominance_margin_mechanism.values,
    0
)

print(dominance_margin_mechanism)

dominance_margin_mechanism.to_csv(
    "Mechanism_DominanceMargin.csv"
)

"""Figure ARG-VF R2DI SIMULATIONS"""

# ===========================================================
#  ARG–VF DONOR-STATE TRAJECTORIES
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import math
from scipy.interpolate import make_interp_spline

sns.set_theme(style="white")

country_colors = {
    "Benin":"#7B3294",
    "Burkina Faso":"#D9A404",
    "China":"#E66101",
    "Finland":"#1B9E77",
    "Singapore":"#4CAF50",
    "South Africa":"#D73027",
    "USA":"#2C7FB8",
    "United Kingdom":"#CC79A7"
}

dose_summary_mechanism["Pair"] = (
    dose_summary_mechanism["Country_A"] +
    " → " +
    dose_summary_mechanism["Country_B"]
)

pairs = dose_summary_mechanism["Pair"].unique()

ncols = 4
nrows = math.ceil(len(pairs)/ncols)

fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(18,3.3*nrows),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

for i,pair in enumerate(pairs):

    ax = axes[i]

    sub = (
        dose_summary_mechanism[
            dose_summary_mechanism["Pair"]==pair
        ]
        .sort_values("Blend_A")
    )

    donor = sub.iloc[0]["Country_A"]

    colour = country_colors[donor]

    x = sub["Blend_A"].values
    y = sub["MeanDonorProbability"].values

    upper = (
        sub["MeanDonorProbability"] +
        sub["SDDonorProbability"]
    ).values

    lower = (
        sub["MeanDonorProbability"] -
        sub["SDDonorProbability"]
    ).values

    x_new = np.linspace(0,1,250)

    spline = make_interp_spline(x,y,k=3)
    spline_upper = make_interp_spline(x,upper,k=3)
    spline_lower = make_interp_spline(x,lower,k=3)

    y_new = spline(x_new)
    upper_new = spline_upper(x_new)
    lower_new = spline_lower(x_new)

    ax.fill_between(
        x_new,
        lower_new,
        upper_new,
        color=colour,
        alpha=0.12
    )

    ax.plot(
        x_new,
        y_new,
        color=colour,
        lw=4
    )

    ax.axhline(
        0.80,
        color="gray",
        ls="--",
        lw=1
    )

    ax.set_title(
        pair,
        fontsize=12,
        weight="bold",
        color=colour
    )

    ax.set_xlim(0,1)
    ax.set_ylim(0,1.02)

for j in range(i+1,len(axes)):
    axes[j].axis("off")

fig.supxlabel(
    "Donor Fraction (α)",
    fontsize=17,
    fontweight="bold"
)

fig.supylabel(
    "Donor-State Probability",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "Figure_Mechanism_DonorTrajectories.tiff",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

# ===========================================================
# ARG–VF ENTROPY TRAJECTORIES
# ===========================================================

max_entropy = np.log2(len(countries_mechanism))

fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(18,3.3*nrows),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

for i,pair in enumerate(pairs):

    ax = axes[i]

    sub = (
        dose_summary_mechanism[
            dose_summary_mechanism["Pair"]==pair
        ]
        .sort_values("Blend_A")
    )

    donor = sub.iloc[0]["Country_A"]

    colour = country_colors[donor]

    x = sub["Blend_A"].values
    y = sub["MeanEntropy"].values

    upper = (
        sub["MeanEntropy"] +
        sub["SDEntropy"]
    ).values

    lower = (
        sub["MeanEntropy"] -
        sub["SDEntropy"]
    ).values

    x_new = np.linspace(0,1,250)

    spline = make_interp_spline(x,y,k=3)
    spline_upper = make_interp_spline(x,upper,k=3)
    spline_lower = make_interp_spline(x,lower,k=3)

    y_new = spline(x_new)
    upper_new = spline_upper(x_new)
    lower_new = spline_lower(x_new)

    ax.fill_between(
        x_new,
        lower_new,
        upper_new,
        color=colour,
        alpha=0.12
    )

    ax.plot(
        x_new,
        y_new,
        color=colour,
        lw=4
    )

    peak = np.argmax(y_new)

    ax.scatter(
        x_new[peak],
        y_new[peak],
        color="gold",
        edgecolor="black",
        s=70,
        zorder=5
    )

    ax.set_title(
        pair,
        fontsize=12,
        weight="bold",
        color=colour
    )

    ax.set_ylim(0,max_entropy+0.2)

for j in range(i+1,len(axes)):
    axes[j].axis("off")

fig.supxlabel(
    "Donor Fraction (α)",
    fontsize=17,
    fontweight="bold"
)

fig.supylabel(
    "Entropy",
    fontsize=17,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "Figure_Mechanism_EntropyTrajectories_all.tiff",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

# ===========================================================
#  MECHANISM TRAJECTORY MATRIX
# ===========================================================

import numpy as np

pairs = dose_summary_mechanism["Pair"].unique()

trajectory_matrix_mechanism = []

pair_names_mechanism = []

for pair in pairs:

    sub = (
        dose_summary_mechanism[
            dose_summary_mechanism["Pair"] == pair
        ]
        .sort_values("Blend_A")
    )

    trajectory_matrix_mechanism.append(

        sub["MeanDonorProbability"].values

    )

    pair_names_mechanism.append(pair)

trajectory_matrix_mechanism = np.array(
    trajectory_matrix_mechanism
)

print("="*60)
print("Trajectory matrix")
print("="*60)

print(trajectory_matrix_mechanism.shape)

# ===========================================================
# Figure
# Optimal Number of Archetypes (Mechanims)
# ===========================================================

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Compute silhouette scores
# -----------------------------------------------------------

scores = []

k_range = range(2,11)

for k in k_range:

    model = AgglomerativeClustering(
        n_clusters=k
    )

    labels = model.fit_predict(
        trajectory_matrix_mechanism
    )

    scores.append(
        silhouette_score(
            trajectory_matrix_mechanism,
            labels
        )
    )

best_idx = np.argmax(scores)
best_k = list(k_range)[best_idx]

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(6.4,4.6))

ax.plot(
    k_range,
    scores,
    color="#4C72B0",
    linewidth=2.4,
    marker="o",
    markersize=6,
    markerfacecolor="#4C72B0",
    markeredgecolor="#4C72B0"
)

# -----------------------------------------------------------
# Highlight optimum
# -----------------------------------------------------------

ax.scatter(
    best_k,
    scores[best_idx],
    s=140,
    color="#B22222",
    edgecolor="black",
    linewidth=0.8,
    zorder=5,
    label=f"Optimal k = {best_k}"
)

# Optional annotation

ax.annotate(
    f"k = {best_k}",
    xy=(best_k, scores[best_idx]),
    xytext=(best_k+0.3, scores[best_idx]+0.004),
    fontsize=11,
    fontweight="bold",
    arrowprops=dict(
        arrowstyle="-",
        lw=1
    )
)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(
    "Number of Archetypes",
    fontsize=14,
    fontweight="bold",
    labelpad=10
)

ax.set_ylabel(
    "Silhouette Score",
    fontsize=14,
    fontweight="bold",
    labelpad=10
)

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.set_xticks(list(k_range))

ax.tick_params(
    axis="both",
    labelsize=11,
    width=1.8,
    length=5,
    color="black"
)

# -----------------------------------------------------------
# Remove grid
# -----------------------------------------------------------

ax.grid(False)

# -----------------------------------------------------------
# Axes
# -----------------------------------------------------------

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(2)
ax.spines["bottom"].set_linewidth(2)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

# -----------------------------------------------------------
# Legend
# -----------------------------------------------------------

ax.legend(
    frameon=False,
    fontsize=10,
    loc="upper right"
)

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_Mechanism_Optimal_Archetypes.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)



plt.show()

print(f"Optimal k = {best_k}")

# ===========================================================
#  CLUSTER MECHANISM TRAJECTORIES
# ===========================================================

model = AgglomerativeClustering(
    n_clusters=best_k
)

cluster_labels = model.fit_predict(
    trajectory_matrix_mechanism
)

cluster_df_mechanism = pd.DataFrame({

    "Pair":pair_names_mechanism,

    "Cluster":cluster_labels+1

})

print(cluster_df_mechanism.head())

cluster_df_mechanism.to_csv(
    "Mechanism_Clusters.csv",
    index=False
)

# ===========================================================
# Figure
# Canonical Functional Transition Archetypes
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.spatial.distance import cdist
from scipy.interpolate import make_interp_spline

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12,8),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

panel_labels = ["A","B","C","D"]

# -----------------------------------------------------------
# Plot archetypes
# -----------------------------------------------------------

for i, cluster in enumerate(sorted(cluster_df_mechanism.Cluster.unique())):

    ax = axes[i]

    members = (
        cluster_df_mechanism[
            cluster_df_mechanism.Cluster == cluster
        ]
        .reset_index(drop=True)
    )

    member_idx = [
        pair_names_mechanism.index(p)
        for p in members["Pair"]
    ]

    member_curves = trajectory_matrix_mechanism[member_idx]

    centroid = member_curves.mean(axis=0)

    distances = cdist(
        member_curves,
        centroid.reshape(1,-1),
        metric="euclidean"
    ).flatten()

    medoid = np.argmin(distances)

    representative = members.iloc[medoid]["Pair"]

    # -------------------------------------------------------
    # Representative trajectory
    # -------------------------------------------------------

    sub = (
        dose_summary_mechanism[
            dose_summary_mechanism["Pair"] == representative
        ]
        .sort_values("Blend_A")
    )

    x = sub["Blend_A"].values

    y = sub["MeanDonorProbability"].values

    upper = (
        sub["MeanDonorProbability"] +
        sub["SDDonorProbability"]
    ).values

    lower = (
        sub["MeanDonorProbability"] -
        sub["SDDonorProbability"]
    ).values

    x_new = np.linspace(0,1,300)

    spline = make_interp_spline(x,y,k=3)
    spline_upper = make_interp_spline(x,upper,k=3)
    spline_lower = make_interp_spline(x,lower,k=3)

    y_new = spline(x_new)
    upper_new = spline_upper(x_new)
    lower_new = spline_lower(x_new)

    donor = representative.split(" → ")[0]

    colour = country_colors[donor]

    # -------------------------------------------------------
    # Ribbon
    # -------------------------------------------------------

    ax.fill_between(
        x_new,
        lower_new,
        upper_new,
        color=colour,
        alpha=0.10,
        zorder=1
    )

    # -------------------------------------------------------
    # Main trajectory
    # -------------------------------------------------------

    ax.plot(
        x_new,
        y_new,
        color=colour,
        linewidth=4,
        solid_capstyle="round",
        zorder=3
    )

    # -------------------------------------------------------
    # MDC threshold
    # -------------------------------------------------------

    ax.axhline(
        0.80,
        color="0.55",
        linestyle=(0,(4,2)),
        linewidth=0.8,
        zorder=0
    )

    # -------------------------------------------------------
    # Panel label
    # -------------------------------------------------------

    ax.text(
        -0.12,
        1.05,
        panel_labels[i],
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold"
    )

    # -------------------------------------------------------
    # Title
    # -------------------------------------------------------

    ax.set_title(
        f"Functional Archetype {cluster}\n(n = {len(members)})",
        fontsize=13,
        fontweight="bold",
        color="black",
        pad=8
    )

    # -------------------------------------------------------
    # Representative
    # -------------------------------------------------------

    ax.text(
        0.03,
        0.05,
        representative,
        transform=ax.transAxes,
        fontsize=8.5,
        style="italic",
        ha="left",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="0.80",
            linewidth=0.8,
            alpha=0.95
        )
    )

    # -------------------------------------------------------
    # Axes
    # -------------------------------------------------------

    ax.set_xlim(0,1)
    ax.set_ylim(0,1.02)

    ax.set_xticks([0,0.25,0.50,0.75,1.00])
    ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0])

    ax.tick_params(
        axis="both",
        labelsize=10,
        width=1.5,
        length=4,
        color="black"
    )

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(2)
    ax.spines["bottom"].set_linewidth(2)

    ax.spines["left"].set_color("black")
    ax.spines["bottom"].set_color("black")

# -----------------------------------------------------------
# Global labels
# -----------------------------------------------------------

fig.supxlabel(
    "Donor Fraction (α)",
    fontsize=18,
    fontweight="bold",
    y=0.04
)

fig.supylabel(
    "Donor-State Probability",
    fontsize=18,
    fontweight="bold",
    x=0.04
)



# -----------------------------------------------------------
# Layout
# -----------------------------------------------------------

fig.subplots_adjust(
    left=0.09,
    right=0.98,
    bottom=0.12,
    top=0.84,
    wspace=0.18,
    hspace=0.80
)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_Mechanism_Archetypes.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)



plt.show()

# ===========================================================
# Figure
# Canonical Functional Uncertainty Archetypes
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.spatial.distance import cdist
from scipy.interpolate import make_interp_spline

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12,8),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

panel_labels = ["A","B","C","D"]

max_entropy = np.log2(len(countries_mechanism))

# -----------------------------------------------------------
# Plot archetypes
# -----------------------------------------------------------

for i, cluster in enumerate(sorted(cluster_df_mechanism.Cluster.unique())):

    ax = axes[i]

    members = (
        cluster_df_mechanism[
            cluster_df_mechanism.Cluster == cluster
        ]
        .reset_index(drop=True)
    )

    member_idx = [
        pair_names_mechanism.index(p)
        for p in members["Pair"]
    ]

    member_curves = trajectory_matrix_mechanism[member_idx]

    centroid = member_curves.mean(axis=0)

    distances = cdist(
        member_curves,
        centroid.reshape(1,-1),
        metric="euclidean"
    ).flatten()

    medoid = np.argmin(distances)

    representative = members.iloc[medoid]["Pair"]

    # -------------------------------------------------------
    # Representative trajectory
    # -------------------------------------------------------

    sub = (
        dose_summary_mechanism[
            dose_summary_mechanism["Pair"] == representative
        ]
        .sort_values("Blend_A")
    )

    x = sub["Blend_A"].values

    y = sub["MeanEntropy"].values

    upper = (
        sub["MeanEntropy"] +
        sub["SDEntropy"]
    ).values

    lower = (
        sub["MeanEntropy"] -
        sub["SDEntropy"]
    ).values

    x_new = np.linspace(0,1,300)

    spline = make_interp_spline(x,y,k=3)
    spline_upper = make_interp_spline(x,upper,k=3)
    spline_lower = make_interp_spline(x,lower,k=3)

    y_new = spline(x_new)
    upper_new = spline_upper(x_new)
    lower_new = spline_lower(x_new)

    donor = representative.split(" → ")[0]

    colour = country_colors[donor]

    # -------------------------------------------------------
    # Confidence ribbon
    # -------------------------------------------------------

    ax.fill_between(
        x_new,
        lower_new,
        upper_new,
        color=colour,
        alpha=0.10,
        zorder=1
    )

    # -------------------------------------------------------
    # Main trajectory
    # -------------------------------------------------------

    ax.plot(
        x_new,
        y_new,
        color=colour,
        linewidth=4,
        solid_capstyle="round",
        zorder=3
    )

    # -------------------------------------------------------
    # Peak entropy
    # -------------------------------------------------------

    peak = np.argmax(y_new)

    ax.scatter(
        x_new[peak],
        y_new[peak],
        s=90,
        color="gold",
        edgecolor="black",
        linewidth=0.8,
        zorder=5
    )

    # Optional: vertical guide at peak
    ax.axvline(
        x_new[peak],
        color="0.6",
        linestyle=(0,(3,2)),
        linewidth=0.8,
        zorder=0
    )

    # -------------------------------------------------------
    # Panel label
    # -------------------------------------------------------

    ax.text(
        -0.12,
        1.05,
        panel_labels[i],
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold"
    )

    # -------------------------------------------------------
    # Title
    # -------------------------------------------------------

    ax.set_title(
        f"Functional Archetype {cluster}\n(n = {len(members)})",
        fontsize=13,
        fontweight="bold",
        color="black",
        pad=8
    )

    # -------------------------------------------------------
    # Representative
    # -------------------------------------------------------

    ax.text(
        0.03,
        0.05,
        representative,
        transform=ax.transAxes,
        fontsize=8.5,
        style="italic",
        ha="left",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="0.80",
            linewidth=0.8,
            alpha=0.95
        )
    )

    # -------------------------------------------------------
    # Axes
    # -------------------------------------------------------

    ax.set_xlim(0,1)
    ax.set_ylim(0,max_entropy+0.15)

    ax.set_xticks([0,0.25,0.50,0.75,1.00])

    ax.tick_params(
        axis="both",
        labelsize=10,
        width=1.5,
        length=4,
        color="black"
    )

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(2)
    ax.spines["bottom"].set_linewidth(2)

    ax.spines["left"].set_color("black")
    ax.spines["bottom"].set_color("black")

# -----------------------------------------------------------
# Global labels
# -----------------------------------------------------------

fig.supxlabel(
    "Donor Fraction (α)",
    fontsize=18,
    fontweight="bold",
    y=0.04
)

fig.supylabel(
    "Ecological Uncertainty (bits)",
    fontsize=18,
    fontweight="bold",
    x=0.04
)


# -----------------------------------------------------------
# Layout
# -----------------------------------------------------------

fig.subplots_adjust(
    left=0.09,
    right=0.98,
    bottom=0.12,
    top=0.84,
    wspace=0.18,
    hspace=0.80
)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_Mechanism_Entropy_Archetypes.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
# Figure
# Functional Ecological Transition Point (ETP)
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Build ETP matrix
# -----------------------------------------------------------

countries_mechanism = sorted(
    set(etp_df_mechanism["Donor"]) |
    set(etp_df_mechanism["Recipient"])
)

etp_matrix = pd.DataFrame(
    np.nan,
    index=countries_mechanism,
    columns=countries_mechanism
)

for _, row in etp_df_mechanism.iterrows():

    etp_matrix.loc[
        row["Recipient"],
        row["Donor"]
    ] = row["ETP"]

# Blank diagonal

np.fill_diagonal(
    etp_matrix.values,
    np.nan
)

# -----------------------------------------------------------
# Colormap
# -----------------------------------------------------------

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("#F5F5F5")      # light gray diagonal

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.6,8))

hm = sns.heatmap(

    etp_matrix,

    cmap=cmap,

    vmin=0,
    vmax=1,

    square=True,

    annot=True,
    fmt=".2f",

    linewidths=0.5,
    linecolor="white",

    annot_kws={
        "fontsize":10,
        "fontweight":"bold"
    },

    cbar_kws={
        "shrink":0.90,
        "pad":0.05
    },

    ax=ax
)

# -----------------------------------------------------------
# Axis labels
# -----------------------------------------------------------

ax.set_xlabel(
    "Donor Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

ax.set_ylabel(
    "Recipient Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

# No title (caption describes the figure)

ax.set_title("")

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(
    axis="x",
    rotation=45,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

ax.tick_params(
    axis="y",
    rotation=0,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

# -----------------------------------------------------------
# Colorbar
# -----------------------------------------------------------

cbar = hm.collections[0].colorbar

cbar.set_label(
    "Transition Point (α)",
    fontsize=13,
    fontweight="bold"
)

cbar.ax.tick_params(
    labelsize=11,
    width=1.2,
    length=4
)

# -----------------------------------------------------------
# Black outer border
# -----------------------------------------------------------

for spine in ax.spines.values():

    spine.set_visible(True)
    spine.set_linewidth(2)
    spine.set_color("black")

# -----------------------------------------------------------
# Layout
# -----------------------------------------------------------

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_Functional_ETP.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
# Figure
# Functional Minimal Detectable Contamination (MDC)
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Build MDC matrix
# -----------------------------------------------------------

mdc_matrix_mechanism = pd.DataFrame(
    np.nan,
    index=countries_mechanism,
    columns=countries_mechanism
)

for _, row in mdc_df_mechanism.iterrows():

    mdc_matrix_mechanism.loc[
        row["Recipient"],
        row["Donor"]
    ] = row["MDC"]

# Blank diagonal

np.fill_diagonal(
    mdc_matrix_mechanism.values,
    np.nan
)

# -----------------------------------------------------------
# Colormap
# -----------------------------------------------------------

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("#F5F5F5")      # light gray diagonal

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.6,8))

hm = sns.heatmap(

    mdc_matrix_mechanism,

    cmap=cmap,

    vmin=0,
    vmax=1,

    square=True,

    annot=True,
    fmt=".2f",

    linewidths=0.5,
    linecolor="white",

    annot_kws={
        "fontsize":10,
        "fontweight":"bold"
    },

    cbar_kws={
        "shrink":0.90,
        "pad":0.05
    },

    ax=ax
)

# -----------------------------------------------------------
# Axis labels
# -----------------------------------------------------------

ax.set_xlabel(
    "Donor Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

ax.set_ylabel(
    "Recipient Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

# No title
ax.set_title("")

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(
    axis="x",
    rotation=45,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

ax.tick_params(
    axis="y",
    rotation=0,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

# -----------------------------------------------------------
# Colour bar
# -----------------------------------------------------------

cbar = hm.collections[0].colorbar

cbar.set_label(
    "Minimal Detectable Contamination (α)",
    fontsize=13,
    fontweight="bold"
)

cbar.ax.tick_params(
    labelsize=11,
    width=1.2,
    length=4
)

# -----------------------------------------------------------
# Black outer border
# -----------------------------------------------------------

for spine in ax.spines.values():

    spine.set_visible(True)
    spine.set_linewidth(2)
    spine.set_color("black")

# -----------------------------------------------------------
# Layout
# -----------------------------------------------------------

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_mechanism_MDC.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)



plt.show()

# ===========================================================
# Figure
# Functional Ecological Transition Asymmetry
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Blank diagonal
# -----------------------------------------------------------

dominance_plot = dominance_margin_mechanism.copy()

np.fill_diagonal(
    dominance_plot.values,
    np.nan
)

# -----------------------------------------------------------
# Colormap
# -----------------------------------------------------------

cmap = plt.cm.RdBu_r.copy()
cmap.set_bad("#F5F5F5")      # light gray diagonal

# -----------------------------------------------------------
# Plot
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.6,8))

max_abs = np.nanmax(np.abs(dominance_plot.values))

hm = sns.heatmap(

    dominance_plot,

    cmap=cmap,

    center=0,

    vmin=-max_abs,
    vmax=max_abs,

    square=True,

    annot=True,
    fmt=".2f",

    linewidths=0.5,
    linecolor="white",

    annot_kws={
        "fontsize":10,
        "fontweight":"bold"
    },

    cbar_kws={
        "shrink":0.90,
        "pad":0.05
    },

    ax=ax
)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(
    "Recipient Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

ax.set_ylabel(
    "Donor Country",
    fontsize=16,
    fontweight="bold",
    labelpad=12
)

# Caption serves as title
ax.set_title("")

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(
    axis="x",
    rotation=45,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

ax.tick_params(
    axis="y",
    rotation=0,
    labelsize=11,
    width=1.5,
    length=4,
    color="black"
)

# -----------------------------------------------------------
# Colour bar
# -----------------------------------------------------------

cbar = hm.collections[0].colorbar

cbar.set_label(
    "Dominance Margin (ΔETP)",
    fontsize=13,
    fontweight="bold"
)

cbar.ax.tick_params(
    labelsize=11,
    width=1.2,
    length=4
)

# -----------------------------------------------------------
# Black outer border
# -----------------------------------------------------------

for spine in ax.spines.values():

    spine.set_visible(True)
    spine.set_linewidth(2)
    spine.set_color("black")

# -----------------------------------------------------------
# Layout
# -----------------------------------------------------------

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Figure_Mechanism_Dominance_Strength.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

"""CORRELATIONS BETWEEN SPECIES AND MECHANISMS

ETP COMPARISONS
"""

# ===========================================================
# STEP 1 — CHECK IDENTIFIERS
# ===========================================================

print("Species")
print(etp_df[["Donor","Recipient"]].head())

print("\nMechanisms")
print(etp_df_mechanism[["Donor","Recipient"]].head())


# ===========================================================
# STEP 2 — MERGE SPECIES AND FUNCTION
# ===========================================================

comparison_etp = (

    etp_df[
        ["Donor","Recipient","ETP"]
    ]

    .merge(

        etp_df_mechanism[
            ["Donor","Recipient","ETP"]
        ],

        on=["Donor","Recipient"],

        suffixes=(
            "_Species",
            "_Function"
        )

    )

)

print("="*60)
print("Species vs Functional ETP")
print("="*60)

print(comparison_etp.shape)

print()

print(comparison_etp.head())


# ===========================================================
# STEP 3 — CHECK FOR NaNs
# ===========================================================

print(

comparison_etp.isna().sum()

)

print()

print(

comparison_etp.describe()

)

### Statistical Analysis
# ===========================================================
# STEP 4 — WILCOXON TEST
# ===========================================================

from scipy.stats import wilcoxon

stat,p = wilcoxon(

    comparison_etp["ETP_Species"],

    comparison_etp["ETP_Function"]

)

print("="*60)

print("Species vs Functional ETP")

print("="*60)

print(f"Statistic = {stat:.3f}")

print(f"P-value   = {p:.6f}")


# ===========================================================
# STEP 5 — PEARSON CORRELATION
# ===========================================================

from scipy.stats import pearsonr

r,p = pearsonr(

    comparison_etp["ETP_Species"],

    comparison_etp["ETP_Function"]

)

print("="*60)

print(f"Pearson r = {r:.4f}")

print(f"P-value   = {p:.6e}")

print("="*60)


# ===========================================================
# STEP 6 — RMSE
# ===========================================================

from sklearn.metrics import mean_squared_error
import numpy as np

rmse = np.sqrt(

    mean_squared_error(

        comparison_etp["ETP_Species"],

        comparison_etp["ETP_Function"]

    )

)

print(f"RMSE = {rmse:.4f}")

"""Figure ETP comparisons"""

# ===========================================================
# Figure
# Species vs Functional Ecological Transition Point
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Small jitter to reduce overlap
# -----------------------------------------------------------

np.random.seed(42)

x = comparison_etp["ETP_Species"].values
y = comparison_etp["ETP_Function"].values

x_jitter = x + np.random.normal(0, 0.008, len(x))
y_jitter = y + np.random.normal(0, 0.008, len(y))

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(3.8,3.6))

# -----------------------------------------------------------
# Regression line
# -----------------------------------------------------------

sns.regplot(

    x=x,
    y=y,

    scatter=False,

    ci=None,

    line_kws=dict(
        color="#B22222",
        linewidth=2.2
    ),

    ax=ax
)

# -----------------------------------------------------------
# Scatter points
# -----------------------------------------------------------

ax.scatter(

    x_jitter,

    y_jitter,

    s=36,

    color="#4C72B0",

    edgecolor="black",

    linewidth=0.35,

    alpha=0.85,

    zorder=3

)

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

ax.text(

    0.05,

    0.96,

    f"r = {r:.2f}\nRMSE = {rmse:.2f}",

    transform=ax.transAxes,

    ha="left",

    va="top",

    fontsize=8.5,

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.75",

        linewidth=0.8,

        alpha=0.95

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(

    "Species ETP",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

ax.set_ylabel(

    "Functional ETP",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

# Caption explains the figure

ax.set_title("")

# -----------------------------------------------------------
# Limits
# -----------------------------------------------------------

ax.set_xlim(-0.02,0.95)
ax.set_ylim(-0.02,0.37)

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(

    axis="both",

    labelsize=9,

    width=1.4,

    length=3.5,

    color="black"

)

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.8)
ax.spines["bottom"].set_linewidth(1.8)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout(pad=0.5)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Correlations_Species_vs_Functional_ETP.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
# Figure
# Distribution of ΔETP
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="paper")

delta_mean = comparison_etp["Delta_ETP"].mean()

fig, ax = plt.subplots(figsize=(5.2,4.2))

# -----------------------------------------------------------
# Histogram
# -----------------------------------------------------------

sns.histplot(

    comparison_etp["Delta_ETP"],

    bins=12,

    stat="count",

    kde=True,

    color="#4C72B0",

    alpha=0.65,

    edgecolor="white",

    linewidth=0.5,

    line_kws=dict(
        linewidth=2,
        color="#1F3B73"
    ),

    ax=ax
)

# -----------------------------------------------------------
# Mean
# -----------------------------------------------------------

ax.axvline(

    delta_mean,

    color="#B22222",

    linestyle=(0,(4,2)),

    linewidth=2,

    zorder=5

)

# -----------------------------------------------------------
# Mean annotation
# -----------------------------------------------------------

ax.text(

    delta_mean + 0.015,

    ax.get_ylim()[1]*0.93,

    f"Mean = {delta_mean:.3f}",

    fontsize=9,

    color="#B22222",

    ha="left",

    va="top",

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.8",

        alpha=0.95

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(

    "ΔETP (Species − Functional)",

    fontsize=12,

    fontweight="bold",

    labelpad=8

)

ax.set_ylabel(

    "Frequency",

    fontsize=12,

    fontweight="bold",

    labelpad=8

)

# Caption will describe the figure

ax.set_title("")

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(

    axis="both",

    labelsize=10,

    width=1.5,

    length=4,

    color="black"

)

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(2)
ax.spines["bottom"].set_linewidth(2)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Coorelation_Figure_Delta_ETP_Distribution.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
# Figure
# Paired Species vs Functional Ecological Transition Points
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="paper")

np.random.seed(42)

fig, ax = plt.subplots(figsize=(4.2,5.0))

# -----------------------------------------------------------
# Small horizontal jitter
# -----------------------------------------------------------

x_species = np.random.normal(1.00, 0.015, len(comparison_etp))
x_function = np.random.normal(2.00, 0.015, len(comparison_etp))

# -----------------------------------------------------------
# Paired lines
# -----------------------------------------------------------

for i, row in comparison_etp.iterrows():

    ax.plot(

        [x_species[i], x_function[i]],

        [

            row["ETP_Species"],

            row["ETP_Function"]

        ],

        color="0.65",

        linewidth=1.2,

        alpha=0.65,

        zorder=1

    )

# -----------------------------------------------------------
# Species
# -----------------------------------------------------------

ax.scatter(

    x_species,

    comparison_etp["ETP_Species"],

    s=42,

    color="#D73027",

    edgecolor="black",

    linewidth=0.3,

    zorder=3

)

# -----------------------------------------------------------
# Functional
# -----------------------------------------------------------

ax.scatter(

    x_function,

    comparison_etp["ETP_Function"],

    s=42,

    color="#1B9E77",

    edgecolor="black",

    linewidth=0.3,

    zorder=3

)

# -----------------------------------------------------------
# Axes
# -----------------------------------------------------------

ax.set_xticks([1,2])

ax.set_xticklabels(

    ["Species","Functional"],

    fontsize=12,

    fontweight="bold"

)

ax.set_ylabel(

    "Ecological Transition Point",

    fontsize=13,

    fontweight="bold",

    labelpad=8

)

# Caption explains the figure

ax.set_title("")

# -----------------------------------------------------------
# Limits
# -----------------------------------------------------------

ax.set_xlim(0.9,2.1)

ax.set_ylim(-0.05,0.93)

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(

    axis="both",

    labelsize=11,

    width=1.5,

    length=4,

    color="black"

)

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(2)
ax.spines["bottom"].set_linewidth(2)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Correlations_Figure_Paired_ETP.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

"""MDC COMPARISONS"""

# ===========================================================
# STEP 1 — SPECIES vs FUNCTIONAL MDC
# ===========================================================

comparison_mdc = (

    mdc_df[
        ["Donor","Recipient","MDC"]
    ]

    .merge(

        mdc_df_mechanism[
            ["Donor","Recipient","MDC"]
        ],

        on=["Donor","Recipient"],

        suffixes=(
            "_Species",
            "_Function"
        )

    )

)

print("="*60)
print("Species vs Functional MDC")
print("="*60)

print(comparison_mdc.shape)
print()
print(comparison_mdc.head())

# ===========================================================
# STEP 2 — CHECK MDC
# ===========================================================

print(comparison_mdc.isna().sum())

print()

print(comparison_mdc.describe())

# ===========================================================
# STEP 3 — WILCOXON TEST
# ===========================================================

from scipy.stats import wilcoxon

tmp = comparison_mdc.dropna()

stat, p = wilcoxon(

    tmp["MDC_Species"],

    tmp["MDC_Function"]

)

print("="*60)

print("Species vs Functional MDC")

print("="*60)

print(f"Statistic = {stat:.3f}")

print(f"P-value   = {p:.6f}")

# ===========================================================
# STEP 4 — CORRELATION
# ===========================================================

from scipy.stats import pearsonr

r, p = pearsonr(

    tmp["MDC_Species"],

    tmp["MDC_Function"]

)

print("="*60)

print(f"Pearson r = {r:.4f}")

print(f"P-value   = {p:.6e}")

print("="*60)


# ===========================================================
# STEP 5 — ΔMDC
# ===========================================================

tmp["Delta_MDC"] = (

    tmp["MDC_Species"]

    -

    tmp["MDC_Function"]

)

print("="*60)

print("ΔMDC")

print("="*60)

print(

tmp["Delta_MDC"].describe()

)

"""MDC FIGURES COMPARISONS"""

# ===========================================================
# Figure
# Species vs Functional MDC
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# RMSE
# -----------------------------------------------------------

rmse = np.sqrt(
    mean_squared_error(
        tmp["MDC_Species"],
        tmp["MDC_Function"]
    )
)

# -----------------------------------------------------------
# Small jitter to reduce overlap
# -----------------------------------------------------------

np.random.seed(42)

x = tmp["MDC_Species"].values
y = tmp["MDC_Function"].values

x_jitter = x + np.random.normal(0,0.008,len(x))
y_jitter = y + np.random.normal(0,0.008,len(y))

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(3.8,3.6))

# -----------------------------------------------------------
# Regression line
# -----------------------------------------------------------

sns.regplot(

    x=x,
    y=y,

    scatter=False,

    ci=None,

    line_kws=dict(
        color="#B22222",
        linewidth=2.2
    ),

    ax=ax
)

# -----------------------------------------------------------
# Scatter
# -----------------------------------------------------------

ax.scatter(

    x_jitter,

    y_jitter,

    s=36,

    color="#4C72B0",

    edgecolor="black",

    linewidth=0.35,

    alpha=0.85,

    zorder=3

)

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

ax.text(

    0.05,

    0.96,

    f"r = {r:.2f}\nRMSE = {rmse:.2f}",

    transform=ax.transAxes,

    ha="left",

    va="top",

    fontsize=8.5,

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.75",

        linewidth=0.8,

        alpha=0.95

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(

    "Species MDC",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

ax.set_ylabel(

    "Functional MDC",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

# Caption explains the figure
ax.set_title("")

# -----------------------------------------------------------
# Limits
# -----------------------------------------------------------

xmin = min(tmp["MDC_Species"].min(), tmp["MDC_Function"].min()) - 0.03
xmax = max(tmp["MDC_Species"].max(), tmp["MDC_Function"].max()) + 0.03

ax.set_xlim(xmin, xmax)
ax.set_ylim(xmin, xmax)

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(

    axis="both",

    labelsize=9,

    width=1.4,

    length=3.5,

    color="black"

)

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.8)
ax.spines["bottom"].set_linewidth(1.8)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout(pad=0.5)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Correlations_Species_vs_Functional_MDC.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
# Figure
# Paired Species vs Functional MDC
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Reset index (avoids indexing errors)
# -----------------------------------------------------------

tmp = tmp.reset_index(drop=True)

# -----------------------------------------------------------
# Random jitter
# -----------------------------------------------------------

np.random.seed(42)

x_species = np.random.normal(
    1.00,
    0.015,
    len(tmp)
)

x_function = np.random.normal(
    2.00,
    0.015,
    len(tmp)
)

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(4.2,5.0))

# -----------------------------------------------------------
# Paired lines
# -----------------------------------------------------------

for i, row in tmp.iterrows():

    # Line colour according to direction of change
    if row["MDC_Function"] < row["MDC_Species"]:
        line_colour = "#1B9E77"       # Earlier functional MDC

    elif row["MDC_Function"] > row["MDC_Species"]:
        line_colour = "#D73027"       # Later functional MDC

    else:
        line_colour = "0.65"

    ax.plot(

        [x_species[i], x_function[i]],

        [

            row["MDC_Species"],

            row["MDC_Function"]

        ],

        color=line_colour,

        linewidth=1.3,

        alpha=0.65,

        zorder=1

    )

# -----------------------------------------------------------
# Species points
# -----------------------------------------------------------

ax.scatter(

    x_species,

    tmp["MDC_Species"],

    s=42,

    color="#D73027",

    edgecolor="black",

    linewidth=0.3,

    zorder=3

)

# -----------------------------------------------------------
# Functional points
# -----------------------------------------------------------

ax.scatter(

    x_function,

    tmp["MDC_Function"],

    s=42,

    color="#1B9E77",

    edgecolor="black",

    linewidth=0.3,

    zorder=3

)

# -----------------------------------------------------------
# Axes
# -----------------------------------------------------------

ax.set_xticks([1,2])

ax.set_xticklabels(

    ["Species","Functional"],

    fontsize=12,

    fontweight="bold"

)

ax.set_ylabel(

    "Minimal Detectable Contamination",

    fontsize=13,

    fontweight="bold",

    labelpad=8

)

# Figure caption explains the figure

ax.set_title("")

# -----------------------------------------------------------
# Limits
# -----------------------------------------------------------

ymin = min(

    tmp["MDC_Species"].min(),

    tmp["MDC_Function"].min()

) - 0.05

ymax = max(

    tmp["MDC_Species"].max(),

    tmp["MDC_Function"].max()

) + 0.05

ax.set_xlim(0.9,2.1)

ax.set_ylim(ymin,ymax)

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(

    axis="both",

    labelsize=11,

    width=1.5,

    length=4,

    color="black"

)

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(2)
ax.spines["bottom"].set_linewidth(2)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout()

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Correlation_Figure_Paired_MDC.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

"""ENTROPY COMPARSIONS"""

# ===========================================================
# STEP 1 — SPECIES vs FUNCTIONAL ENTROPY
# ===========================================================

entropy_species = (

    dose_summary
    .groupby(["Country_A","Country_B"])
    .agg(
        MeanEntropy=("MeanEntropy","mean"),
        PeakEntropy=("MeanEntropy","max")
    )
    .reset_index()

)

entropy_function = (

    dose_summary_mechanism
    .groupby(["Country_A","Country_B"])
    .agg(
        MeanEntropy=("MeanEntropy","mean"),
        PeakEntropy=("MeanEntropy","max")
    )
    .reset_index()

)

comparison_entropy = (

    entropy_species.merge(

        entropy_function,

        on=["Country_A","Country_B"],

        suffixes=(
            "_Species",
            "_Function"
        )

    )

)

print("="*60)
print("Species vs Functional Entropy")
print("="*60)

print(comparison_entropy.shape)

comparison_entropy.head()

# ===========================================================
# STEP 2 — WILCOXON TEST
# ===========================================================

from scipy.stats import wilcoxon

# Mean entropy
stat,p = wilcoxon(

    comparison_entropy["MeanEntropy_Species"],

    comparison_entropy["MeanEntropy_Function"]

)

print("="*60)
print("Mean Entropy")
print("="*60)

print(f"Statistic = {stat:.3f}")
print(f"P-value   = {p:.6f}")

# Peak entropy

stat,p = wilcoxon(

    comparison_entropy["PeakEntropy_Species"],

    comparison_entropy["PeakEntropy_Function"]

)

print("\n")

print("="*60)
print("Peak Entropy")
print("="*60)

print(f"Statistic = {stat:.3f}")
print(f"P-value   = {p:.6f}")


# ===========================================================
# STEP 3 — CORRELATIONS
# ===========================================================

from scipy.stats import pearsonr

r_mean,p_mean = pearsonr(

    comparison_entropy["MeanEntropy_Species"],

    comparison_entropy["MeanEntropy_Function"]

)

r_peak,p_peak = pearsonr(

    comparison_entropy["PeakEntropy_Species"],

    comparison_entropy["PeakEntropy_Function"]

)

print("="*60)

print(f"Mean entropy r = {r_mean:.3f}")

print(f"Peak entropy r = {r_peak:.3f}")

print("="*60)


# ===========================================================
# STEP 4 — DELTA ENTROPY
# ===========================================================

comparison_entropy["DeltaMeanEntropy"] = (

    comparison_entropy["MeanEntropy_Species"]

    -

    comparison_entropy["MeanEntropy_Function"]

)

comparison_entropy["DeltaPeakEntropy"] = (

    comparison_entropy["PeakEntropy_Species"]

    -

    comparison_entropy["PeakEntropy_Function"]

)

print(

comparison_entropy[

    ["DeltaMeanEntropy","DeltaPeakEntropy"]

].describe()

)

"""Entropy comparsion figures"""

# ===========================================================
# Figure
# Species vs Functional Mean Entropy
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# RMSE
# -----------------------------------------------------------

rmse = np.sqrt(

    mean_squared_error(

        comparison_entropy["MeanEntropy_Species"],

        comparison_entropy["MeanEntropy_Function"]

    )

)

# -----------------------------------------------------------
# Small jitter
# -----------------------------------------------------------

np.random.seed(42)

x = comparison_entropy["MeanEntropy_Species"].values
y = comparison_entropy["MeanEntropy_Function"].values

x_jitter = x + np.random.normal(0,0.008,len(x))
y_jitter = y + np.random.normal(0,0.008,len(y))

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(3.8,3.6))

# -----------------------------------------------------------
# Regression line
# -----------------------------------------------------------

sns.regplot(

    x=x,

    y=y,

    scatter=False,

    ci=None,

    line_kws=dict(

        color="#B22222",

        linewidth=2.2

    ),

    ax=ax

)

# -----------------------------------------------------------
# Scatter
# -----------------------------------------------------------

ax.scatter(

    x_jitter,

    y_jitter,

    s=36,

    color="#4C72B0",

    edgecolor="black",

    linewidth=0.35,

    alpha=0.85,

    zorder=3

)

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

ax.text(

    0.05,

    0.96,

    f"$r$ = {r_mean:.2f}\nRMSE = {rmse:.2f}",

    transform=ax.transAxes,

    ha="left",

    va="top",

    fontsize=8.5,

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.75",

        linewidth=0.8,

        alpha=0.95

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(

    "Species Mean Entropy",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

ax.set_ylabel(

    "Functional Mean Entropy",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

# Caption explains the figure

ax.set_title("")

# -----------------------------------------------------------
# Limits
# -----------------------------------------------------------

xmin = min(
    comparison_entropy["MeanEntropy_Species"].min(),
    comparison_entropy["MeanEntropy_Function"].min()
) - 0.05

xmax = max(
    comparison_entropy["MeanEntropy_Species"].max(),
    comparison_entropy["MeanEntropy_Function"].max()
) + 0.05

ax.set_xlim(xmin, xmax)
ax.set_ylim(xmin, xmax)

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(

    axis="both",

    labelsize=9,

    width=1.4,

    length=3.5,

    color="black"

)

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.8)
ax.spines["bottom"].set_linewidth(1.8)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout(pad=0.5)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Correlations_Species_vs_Functional_Entropy.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

"""ASSYMETRY"""

# ===========================================================
# STEP 1 — SPECIES vs FUNCTIONAL ASYMMETRY
# ===========================================================

species_asym = (
    dominance_margin
    .stack()
    .reset_index()
)

species_asym.columns = [
    "Donor",
    "Recipient",
    "Asymmetry_Species"
]

function_asym = (
    dominance_margin_mechanism
    .stack()
    .reset_index()
)

function_asym.columns = [
    "Donor",
    "Recipient",
    "Asymmetry_Function"
]

comparison_asym = (

    species_asym

    .merge(

        function_asym,

        on=["Donor","Recipient"]

    )

)

# remove self comparisons

comparison_asym = comparison_asym[
    comparison_asym["Donor"] != comparison_asym["Recipient"]
]

print(comparison_asym.shape)

comparison_asym.head()

# ===========================================================
# STEP 2 — STATISTICS
# ===========================================================

from scipy.stats import wilcoxon, pearsonr

stat, p = wilcoxon(

    comparison_asym["Asymmetry_Species"],

    comparison_asym["Asymmetry_Function"]

)

print("="*60)
print("Transition Asymmetry")
print("="*60)

print(f"Wilcoxon p = {p:.6f}")

r, p_corr = pearsonr(

    comparison_asym["Asymmetry_Species"],

    comparison_asym["Asymmetry_Function"]

)

print(f"Pearson r = {r:.3f}")

# ===========================================================
# Figure
# Species vs Functional Transition Asymmetry
# ===========================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

r, p = pearsonr(
    comparison_asym["Asymmetry_Species"],
    comparison_asym["Asymmetry_Function"]
)

rmse = np.sqrt(
    mean_squared_error(
        comparison_asym["Asymmetry_Species"],
        comparison_asym["Asymmetry_Function"]
    )
)

# -----------------------------------------------------------
# Small jitter
# -----------------------------------------------------------

np.random.seed(42)

x = comparison_asym["Asymmetry_Species"].values
y = comparison_asym["Asymmetry_Function"].values

x_jitter = x + np.random.normal(0, 0.008, len(x))
y_jitter = y + np.random.normal(0, 0.008, len(y))

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(3.8,3.6))

# -----------------------------------------------------------
# Regression line
# -----------------------------------------------------------

sns.regplot(

    x=x,
    y=y,

    scatter=False,

    ci=None,

    line_kws=dict(
        color="#B22222",
        linewidth=2.2
    ),

    ax=ax

)

# -----------------------------------------------------------
# Scatter
# -----------------------------------------------------------

ax.scatter(

    x_jitter,

    y_jitter,

    s=36,

    color="#4C72B0",

    edgecolor="black",

    linewidth=0.35,

    alpha=0.85,

    zorder=3

)

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

ax.text(

    0.05,

    0.96,

    f"$r$ = {r:.2f}\nRMSE = {rmse:.2f}",

    transform=ax.transAxes,

    ha="left",

    va="top",

    fontsize=8.5,

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.75",

        linewidth=0.8,

        alpha=0.95

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(

    "Species ΔETP",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

ax.set_ylabel(

    "Functional ΔETP",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

# Caption describes the figure
ax.set_title("")

# -----------------------------------------------------------
# Limits
# -----------------------------------------------------------

xmin = min(
    comparison_asym["Asymmetry_Species"].min(),
    comparison_asym["Asymmetry_Function"].min()
) - 0.05

xmax = max(
    comparison_asym["Asymmetry_Species"].max(),
    comparison_asym["Asymmetry_Function"].max()
) + 0.05

ax.set_xlim(xmin, xmax)
ax.set_ylim(xmin, xmax)

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(

    axis="both",

    labelsize=9,

    width=1.4,

    length=3.5,

    color="black"

)

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.8)
ax.spines["bottom"].set_linewidth(1.8)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout(pad=0.5)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Correlations_Species_vs_Functional_Asymmetry.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

""" MASTER SUMMARY TABLE"""

# ===========================================================
# SPECIES vs FUNCTIONAL
# ===========================================================

master = pd.DataFrame({

    "Metric":[

        "Transition Archetypes",
        "Mean ETP",
        "Mean MDC",
        "Mean Entropy",
        "Peak Entropy",
        "Mean Transition Asymmetry"

    ],

    "Species":[

        len(cluster_df.Cluster.unique()),

        comparison_etp["ETP_Species"].mean(),

        comparison_mdc["MDC_Species"].mean(),

        comparison_entropy["MeanEntropy_Species"].mean(),

        comparison_entropy["PeakEntropy_Species"].mean(),

        comparison_asym["Asymmetry_Species"].mean()

    ],

    "Function":[

        len(cluster_df_mechanism.Cluster.unique()),

        comparison_etp["ETP_Function"].mean(),

        comparison_mdc["MDC_Function"].mean(),

        comparison_entropy["MeanEntropy_Function"].mean(),

        comparison_entropy["PeakEntropy_Function"].mean(),

        comparison_asym["Asymmetry_Function"].mean()

    ]

})

master["Difference (Species−Function)"] = (

    master["Species"]

    -

    master["Function"]

)

master = master.round(3)

print("="*80)
print(master)
print("="*80)

master.to_csv(
    "correlations_Master_Comparison_Table.csv",
    index=False
)

"""BOOSTRAPPING AND VALIDATION

Balanced Dataset by selecting country with the lowest number of samples (Finland=8)
"""

# ===========================================================
#  BOOTSTRAP BALANCED DATASET
# ===========================================================

import numpy as np
import pandas as pd

# -----------------------------------------------------------
# Random seed
# -----------------------------------------------------------

rng = np.random.default_rng(42)

# -----------------------------------------------------------
# Smallest country sample size
# -----------------------------------------------------------

min_samples = min(
    len(country_profiles[c])
    for c in countries
)

print("="*60)
print(f"Bootstrap sample size = {min_samples}")
print("="*60)

# -----------------------------------------------------------
# Generate one balanced bootstrap dataset
# -----------------------------------------------------------

bootstrap_profiles = {}

for country in countries:

    X = country_profiles[country]

    # Sample WITH replacement
    idx = rng.choice(
        X.shape[0],
        size=min_samples,
        replace=True
    )

    bootstrap_profiles[country] = X[idx]

# -----------------------------------------------------------
# Check
# -----------------------------------------------------------

print("\nBalanced bootstrap dataset\n")

for country in countries:

    print(
        f"{country:<20}",
        bootstrap_profiles[country].shape
    )

# ===========================================================
#  ONE BOOTSTRAP R²DI SIMULATION
# ===========================================================

from scipy.stats import entropy

bootstrap_results = []

for donor in countries:

    for recipient in countries:

        if donor == recipient:
            continue

        donor_samples = bootstrap_profiles[donor]
        recipient_samples = bootstrap_profiles[recipient]

        donor_idx = np.where(
            rf.classes_ == donor
        )[0][0]

        for alpha in blend_ratios:

            for i in range(min_samples):

                # ---------------------------------------
                # Synthetic blending
                # ---------------------------------------

                blend = (

                    alpha * donor_samples[i]

                    +

                    (1-alpha) * recipient_samples[i]

                )

                proba = rf.predict_proba(

                    blend.reshape(1,-1)

                )[0]

                p_donor = proba[donor_idx]

                bootstrap_results.append({

                    "Country_A": donor,

                    "Country_B": recipient,

                    "Blend_A": alpha,

                    "P_donor": p_donor,

                    "Confidence": np.max(proba),

                    "Entropy": entropy(proba, base=2),

                    "Predicted": rf.classes_[np.argmax(proba)]

                })

bootstrap_df = pd.DataFrame(bootstrap_results)

print("="*60)
print("Bootstrap simulation completed")
print("="*60)

print(bootstrap_df.shape)

bootstrap_df.head()

# ===========================================================
# BOOTSTRAP DOSE–RESPONSE SUMMARY
# ===========================================================

bootstrap_summary = (
    bootstrap_df
    .groupby(
        ["Country_A","Country_B","Blend_A"]
    )
    .agg(
        MeanDonorProbability=("P_donor","mean"),
        SDDonorProbability=("P_donor","std"),
        MeanEntropy=("Entropy","mean"),
        SDEntropy=("Entropy","std")
    )
    .reset_index()
)

print("="*60)
print("Bootstrap summary")
print("="*60)

print(bootstrap_summary.head())

bootstrap_summary.to_csv(
    "Sample_Bootstrap_Dose_Summary.csv",
    index=False
)

# ===========================================================
# ORIGINAL vs BOOTSTRAP COMPARISON
# ===========================================================

comparison = (

    dose_summary.merge(

        bootstrap_summary,

        on=["Country_A","Country_B","Blend_A"],

        suffixes=("_Original","_Bootstrap")

    )

)

# ----------------------------------------------------------
# Differences
# ----------------------------------------------------------

comparison["DeltaProbability"] = (

    comparison["MeanDonorProbability_Bootstrap"]

    -

    comparison["MeanDonorProbability_Original"]

)

comparison["DeltaEntropy"] = (

    comparison["MeanEntropy_Bootstrap"]

    -

    comparison["MeanEntropy_Original"]

)

print("="*60)
print("Comparison")
print("="*60)

print(comparison.head())

comparison.to_csv(
    "sample_Bootstrap_Comparison_with_original.csv",
    index=False
)



# ===========================================================
# BLOCK 5 — ROBUSTNESS STATISTICS
# ===========================================================

print("="*60)
print("Donor Probability")
print("="*60)

print(

comparison["DeltaProbability"]

.describe()

)

print("\n")

print("="*60)
print("Entropy")
print("="*60)

print(

comparison["DeltaEntropy"]

.describe()

)


# ===========================================================
# BLOCK 6 — CORRELATION
# ===========================================================

from scipy.stats import pearsonr

r_prob, p_prob = pearsonr(

    comparison["MeanDonorProbability_Original"],

    comparison["MeanDonorProbability_Bootstrap"]

)

r_entropy, p_entropy = pearsonr(

    comparison["MeanEntropy_Original"],

    comparison["MeanEntropy_Bootstrap"]

)

print("="*60)

print(f"Probability correlation = {r_prob:.4f}")

print(f"Entropy correlation    = {r_entropy:.4f}")

print("="*60)

# ===========================================================
# Figure
# Bootstrap Probability Robustness
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(3.8,3.6))

# -----------------------------------------------------------
# Scatter
# -----------------------------------------------------------

ax.scatter(

    comparison["MeanDonorProbability_Original"],

    comparison["MeanDonorProbability_Bootstrap"],

    s=24,

    color="#4C72B0",

    edgecolor="white",

    linewidth=0.25,

    alpha=0.75,

    zorder=3

)

# -----------------------------------------------------------
# Identity line
# -----------------------------------------------------------

ax.plot(

    [0,1],

    [0,1],

    linestyle="--",

    color="#B22222",

    linewidth=2,

    zorder=4

)

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

ax.text(

    0.05,

    0.96,

    f"$r$ = {r_prob:.3f}",

    transform=ax.transAxes,

    ha="left",

    va="top",

    fontsize=8.5,

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.75",

        linewidth=0.8,

        alpha=0.95

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(

    "Original Probability",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

ax.set_ylabel(

    "Balanced Subsample Probability",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

# Caption explains the figure

ax.set_title("")

# -----------------------------------------------------------
# Limits
# -----------------------------------------------------------

ax.set_xlim(-0.02,1.02)
ax.set_ylim(-0.02,1.02)

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(

    axis="both",

    labelsize=9,

    width=1.4,

    length=3.5,

    color="black"

)

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.8)
ax.spines["bottom"].set_linewidth(1.8)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout(pad=0.5)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Bootstrap_Probability_Robustness.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

# ===========================================================
# Figure
# Bootstrap Entropy Robustness
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="paper")

# -----------------------------------------------------------
# Figure
# -----------------------------------------------------------

fig, ax = plt.subplots(figsize=(3.8,3.6))

# -----------------------------------------------------------
# Scatter
# -----------------------------------------------------------

ax.scatter(

    comparison["MeanEntropy_Original"],

    comparison["MeanEntropy_Bootstrap"],

    s=24,

    color="#4C72B0",

    edgecolor="white",

    linewidth=0.25,

    alpha=0.75,

    zorder=3

)

# -----------------------------------------------------------
# Identity line
# -----------------------------------------------------------

lims = [

    comparison["MeanEntropy_Original"].min(),

    comparison["MeanEntropy_Original"].max()

]

ax.plot(

    lims,

    lims,

    linestyle="--",

    color="#B22222",

    linewidth=2,

    zorder=4

)

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

ax.text(

    0.05,

    0.96,

    f"$r$ = {r_entropy:.3f}",

    transform=ax.transAxes,

    ha="left",

    va="top",

    fontsize=8.5,

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.75",

        linewidth=0.8,

        alpha=0.95

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(

    "Original Entropy",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

ax.set_ylabel(

    "Balanced Subsample Entropy",

    fontsize=11,

    fontweight="bold",

    labelpad=6

)

# Caption explains the figure
ax.set_title("")

# -----------------------------------------------------------
# Limits
# -----------------------------------------------------------

padding = 0.02 * (lims[1] - lims[0])

ax.set_xlim(
    lims[0] - padding,
    lims[1] + padding
)

ax.set_ylim(
    lims[0] - padding,
    lims[1] + padding
)

# Equal scaling for direct comparison
ax.set_aspect("equal", adjustable="box")

# -----------------------------------------------------------
# Tick formatting
# -----------------------------------------------------------

ax.tick_params(

    axis="both",

    labelsize=9,

    width=1.4,

    length=3.5,

    color="black"

)

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.8)
ax.spines["bottom"].set_linewidth(1.8)

ax.spines["left"].set_color("black")
ax.spines["bottom"].set_color("black")

plt.tight_layout(pad=0.5)

# -----------------------------------------------------------
# Save
# -----------------------------------------------------------

plt.savefig(
    "Bootstrap_Entropy_Robustness.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

"""COUNTRY VS ENVIRONMENT ROBUSTNESS"""

# ===========================================================
# ENVIRONMENTAL ROBUSTNESS
# COUNTRY × ENVIRONMENT DISTRIBUTION
# ===========================================================

import pandas as pd

# -----------------------------------------------------------
# Cross-tabulation
# -----------------------------------------------------------

env_table = pd.crosstab(

    meta["Country"],

    meta["Group"]

)

print("="*70)
print("Country × Environment")
print("="*70)

print(env_table)

env_table.to_csv(
    "Country_Environment_Table.csv"
)

print("\nSaved:")
print("Country_Environment_Table.csv")

# ===========================================================
# ENVIRONMENTAL PROPORTIONS
# ===========================================================

env_percent = (

    env_table

    .div(env_table.sum(axis=1), axis=0)

    *100

).round(1)

print(env_percent)

env_percent.to_csv(
    "Country_Environment_Percentages.csv"
)

# ===========================================================
# SENSITIVITY ANALYSIS
# HOSPITAL SEWAGE ONLY
# ===========================================================

# -----------------------------------------------------------
# Keep only Hospital Sewage samples
# -----------------------------------------------------------

meta_sewage = meta[
    meta["Group"] == "Hosp_sewage"
].copy()

# Sample IDs are the index
samples_keep = meta_sewage.index

# Expression matrix
feature_matrix_sewage = feature_matrix[samples_keep]

print("="*60)
print("Hospital Sewage Dataset")
print("="*60)

print(meta_sewage["Country"].value_counts())

print()

print("Expression matrix:", feature_matrix_sewage.shape)

# ===========================================================
# BUILD COUNTRY PROFILES
# HOSPITAL SEWAGE ONLY
# ===========================================================

X_sewage = feature_matrix_sewage.T.values

feature_names = feature_matrix_sewage.index.tolist()

pivot_df_sewage = pd.DataFrame(
    X_sewage,
    columns=feature_names
)

pivot_df_sewage["Country"] = meta_sewage["Country"].values

countries_sewage = sorted(
    meta_sewage["Country"].unique()
)

country_profiles_sewage = {}

for country in countries_sewage:

    country_profiles_sewage[country] = (

        pivot_df_sewage[
            pivot_df_sewage["Country"] == country
        ][feature_names].values

    )

print("="*60)
print("Country representations")
print("="*60)

for c in countries_sewage:

    print(

        f"{c:<20}",

        country_profiles_sewage[c].shape

    )

# ===========================================================
# TRAIN RANDOM FOREST
# HOSPITAL SEWAGE ONLY
# ===========================================================

from sklearn.ensemble import RandomForestClassifier

rf_sewage = RandomForestClassifier(

    n_estimators=500,

    max_depth=None,

    max_features=0.5,

    class_weight="balanced",

    random_state=42,

    n_jobs=-1

)

rf_sewage.fit(

    X_sewage,

    meta_sewage["Country"]

)

print("="*60)

print(

    "Training accuracy:",

    rf_sewage.score(

        X_sewage,

        meta_sewage["Country"]

    )

)

print("="*60)

print(countries_sewage)

for c in countries_sewage:

    print(
        c,
        country_profiles_sewage[c].shape
    )

# ===========================================================
# HOSPITAL SEWAGE SENSITIVITY ANALYSIS
# R²DI SIMULATION ENGINE
# ===========================================================

from scipy.stats import entropy

blend_ratios = np.linspace(0,1,21)

results_sewage = []

for cA in countries_sewage:

    for cB in countries_sewage:

        if cA == cB:
            continue

        print(f"Simulating {cA} → {cB}")

        samples_A = country_profiles_sewage[cA]
        samples_B = country_profiles_sewage[cB]

        n_samples = min(
            samples_A.shape[0],
            samples_B.shape[0]
        )

        donor_idx = np.where(
            rf_sewage.classes_ == cA
        )[0][0]

        for alpha in blend_ratios:

            for i in range(n_samples):

                blend = (

                    alpha * samples_A[i]

                    +

                    (1-alpha) * samples_B[i]

                )

                proba = rf_sewage.predict_proba(

                    blend.reshape(1,-1)

                )[0]

                p_donor = proba[donor_idx]

                results_sewage.append({

                    "Country_A": cA,

                    "Country_B": cB,

                    "Blend_A": alpha,

                    "P_donor": p_donor,

                    "Confidence": np.max(proba),

                    "Entropy": entropy(
                        proba,
                        base=2
                    ),

                    "Predicted": rf_sewage.classes_[
                        np.argmax(proba)
                    ]

                })

blend_df_sewage = pd.DataFrame(
    results_sewage
)

print("="*60)
print("Hospital Sewage Simulation")
print("="*60)

print(blend_df_sewage.shape)

blend_df_sewage.head()

blend_df_sewage.to_csv(
    "HospitalSewage_R2DI_Simulation.csv",
    index=False
)

# ===========================================================
# HOSPITAL SEWAGE SUMMARY
# ===========================================================

dose_summary_sewage = (

    blend_df_sewage

    .groupby(

        ["Country_A","Country_B","Blend_A"]

    )

    .agg(

        MeanDonorProbability=("P_donor","mean"),

        SDDonorProbability=("P_donor","std"),

        MeanEntropy=("Entropy","mean"),

        SDEntropy=("Entropy","std")

    )

    .reset_index()

)

print(dose_summary_sewage.head())

# ===========================================================
# HOSPITAL SEWAGE vs ORIGINAL
# ===========================================================

comparison_sewage = (

    dose_summary.merge(

        dose_summary_sewage,

        on=[

            "Country_A",

            "Country_B",

            "Blend_A"

        ],

        suffixes=(

            "_Original",

            "_Sewage"

        )

    )

)

from scipy.stats import pearsonr

r_prob, _ = pearsonr(

    comparison_sewage["MeanDonorProbability_Original"],

    comparison_sewage["MeanDonorProbability_Sewage"]

)

r_entropy, _ = pearsonr(

    comparison_sewage["MeanEntropy_Original"],

    comparison_sewage["MeanEntropy_Sewage"]

)

print("="*60)

print(

    f"Probability correlation = {r_prob:.4f}"

)

print(

    f"Entropy correlation     = {r_entropy:.4f}"

)

print("="*60)

# ===========================================================
# Figure
# Hospital Sewage Probability Robustness
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="paper")

fig, ax = plt.subplots(figsize=(3.8,3.6))

# -----------------------------------------------------------
# Scatter
# -----------------------------------------------------------

ax.scatter(

    comparison_sewage["MeanDonorProbability_Original"],

    comparison_sewage["MeanDonorProbability_Sewage"],

    s=24,

    color="#4C72B0",

    edgecolor="white",

    linewidth=0.25,

    alpha=0.75,

    zorder=3

)

# -----------------------------------------------------------
# 1:1 reference
# -----------------------------------------------------------

ax.plot(

    [0,1],

    [0,1],

    "--",

    color="#B22222",

    linewidth=2,

    zorder=4

)

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

ax.text(

    0.05,

    0.96,

    f"$r$ = {r_prob:.3f}\nRMSE = {rmse_prob:.3f}",

    transform=ax.transAxes,

    fontsize=8.5,

    ha="left",

    va="top",

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.75",

        linewidth=0.8,

        alpha=0.95

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(

    "Original Probability",

    fontsize=11,

    fontweight="bold"

)

ax.set_ylabel(

    "Hospital Sewage Probability",

    fontsize=11,

    fontweight="bold"

)

ax.set_xlim(-0.02,1.02)
ax.set_ylim(-0.02,1.02)

ax.set_aspect("equal")

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.tick_params(

    axis="both",

    labelsize=9,

    width=1.4,

    length=3.5

)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.8)
ax.spines["bottom"].set_linewidth(1.8)

plt.tight_layout(pad=0.5)

plt.savefig(
    "HospitalSewage_Probability_Robustness.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

# ===========================================================
# Figure
# Hospital Sewage Entropy Robustness
# ===========================================================

fig, ax = plt.subplots(figsize=(3.8,3.6))

# -----------------------------------------------------------
# Scatter
# -----------------------------------------------------------

ax.scatter(

    comparison_sewage["MeanEntropy_Original"],

    comparison_sewage["MeanEntropy_Sewage"],

    s=24,

    color="#4C72B0",

    edgecolor="white",

    linewidth=0.25,

    alpha=0.75,

    zorder=3

)

# -----------------------------------------------------------
# 1:1 reference
# -----------------------------------------------------------

lims = [

    comparison_sewage["MeanEntropy_Original"].min(),

    comparison_sewage["MeanEntropy_Original"].max()

]

ax.plot(

    lims,

    lims,

    "--",

    color="#B22222",

    linewidth=2,

    zorder=4

)

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

ax.text(

    0.05,

    0.96,

    f"$r$ = {r_entropy:.3f}\nRMSE = {rmse_entropy:.3f}",

    transform=ax.transAxes,

    fontsize=8.5,

    ha="left",

    va="top",

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.75",

        linewidth=0.8,

        alpha=0.95

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(

    "Original Entropy",

    fontsize=11,

    fontweight="bold"

)

ax.set_ylabel(

    "Hospital Sewage Entropy",

    fontsize=11,

    fontweight="bold"

)

padding = 0.02 * (lims[1] - lims[0])

ax.set_xlim(
    lims[0]-padding,
    lims[1]+padding
)

ax.set_ylim(
    lims[0]-padding,
    lims[1]+padding
)

ax.set_aspect("equal")

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.tick_params(

    axis="both",

    labelsize=9,

    width=1.4,

    length=3.5

)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.8)
ax.spines["bottom"].set_linewidth(1.8)

plt.tight_layout(pad=0.5)

plt.savefig(
    "HospitalSewage_Entropy_Robustness.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

"""CONTINENT-LEVEL ROBUSTNESS"""

# ===========================================================
# CONTINENT-LEVEL R²DI
# BUILD CONTINENT PROFILES
# ===========================================================

# -----------------------------------------------------------
# Feature matrix
# -----------------------------------------------------------

X_continent = feature_matrix.T.values

feature_names = feature_matrix.index.tolist()

pivot_df_continent = pd.DataFrame(
    X_continent,
    columns=feature_names
)

pivot_df_continent["Continent"] = meta["Continent"].values

continents = sorted(
    meta["Continent"].unique()
)

continent_profiles = {}

for continent in continents:

    continent_profiles[continent] = (

        pivot_df_continent[
            pivot_df_continent["Continent"] == continent
        ][feature_names].values

    )

print("="*60)
print("Continent representations")
print("="*60)

for c in continents:

    print(

        f"{c:<20}",

        continent_profiles[c].shape

    )

# ===========================================================
#  TRAIN CONTINENT RF
# ===========================================================

from sklearn.ensemble import RandomForestClassifier

rf_continent = RandomForestClassifier(

    n_estimators=500,

    max_depth=None,

    max_features=0.5,

    class_weight="balanced",

    random_state=42,

    n_jobs=-1

)

rf_continent.fit(

    X_continent,

    meta["Continent"]

)

print("="*60)
print("Continent RF")
print("="*60)

print(

    "Training accuracy:",

    rf_continent.score(

        X_continent,

        meta["Continent"]

    )

)

# ===========================================================
#  CONTINENT R²DI SIMULATION
# ===========================================================

from scipy.stats import entropy

blend_ratios = np.linspace(0,1,21)

results_continent = []

for donor in continents:

    for recipient in continents:

        if donor == recipient:
            continue

        print(f"Simulating {donor} → {recipient}")

        samples_A = continent_profiles[donor]

        samples_B = continent_profiles[recipient]

        n_samples = min(
            samples_A.shape[0],
            samples_B.shape[0]
        )

        donor_idx = np.where(
            rf_continent.classes_ == donor
        )[0][0]

        for alpha in blend_ratios:

            for i in range(n_samples):

                blend = (

                    alpha * samples_A[i]

                    +

                    (1-alpha) * samples_B[i]

                )

                proba = rf_continent.predict_proba(

                    blend.reshape(1,-1)

                )[0]

                results_continent.append({

                    "Continent_A": donor,

                    "Continent_B": recipient,

                    "Blend_A": alpha,

                    "P_donor": proba[donor_idx],

                    "Confidence": np.max(proba),

                    "Entropy": entropy(
                        proba,
                        base=2
                    ),

                    "Predicted": rf_continent.classes_[
                        np.argmax(proba)
                    ]

                })

blend_df_continent = pd.DataFrame(
    results_continent
)

print("="*60)
print("Continent simulation")
print("="*60)

print(blend_df_continent.shape)

blend_df_continent.head()

# ===========================================================
#  CONTINENT SUMMARY
# ===========================================================

dose_summary_continent = (

    blend_df_continent

    .groupby(

        [

            "Continent_A",

            "Continent_B",

            "Blend_A"

        ]

    )

    .agg(

        MeanDonorProbability=("P_donor","mean"),

        SDDonorProbability=("P_donor","std"),

        MeanEntropy=("Entropy","mean"),

        SDEntropy=("Entropy","std")

    )

    .reset_index()

)

print(dose_summary_continent.head())

continent_summary = (
    dose_summary_continent
    .groupby("Blend_A")
    .agg(
        MeanProbability=("MeanDonorProbability","mean"),
        MeanEntropy=("MeanEntropy","mean")
    )
)

country_summary = (
    dose_summary
    .groupby("Blend_A")
    .agg(
        MeanProbability=("MeanDonorProbability","mean"),
        MeanEntropy=("MeanEntropy","mean")
    )
)

comparison_continent = (
    country_summary.merge(
        continent_summary,
        on="Blend_A",
        suffixes=("_Country","_Continent")
    )
)

from scipy.stats import pearsonr

r_prob,_ = pearsonr(

comparison_continent["MeanProbability_Country"],

comparison_continent["MeanProbability_Continent"]

)

r_entropy,_ = pearsonr(

comparison_continent["MeanEntropy_Country"],

comparison_continent["MeanEntropy_Continent"]

)

print("="*60)

print(f"Probability correlation = {r_prob:.4f}")

print(f"Entropy correlation     = {r_entropy:.4f}")

print("="*60)

# ===========================================================
#Figure
# Geographical Validation — Donor-State Probability
# ===========================================================

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="white", context="paper")

fig, ax = plt.subplots(figsize=(3.8,3.6))

# -----------------------------------------------------------
# Scatter
# -----------------------------------------------------------

ax.scatter(

    comparison_continent["MeanProbability_Country"],

    comparison_continent["MeanProbability_Continent"],

    s=24,

    color="#4C72B0",

    edgecolor="white",

    linewidth=0.25,

    alpha=0.75,

    zorder=3

)

# -----------------------------------------------------------
# 1:1 line
# -----------------------------------------------------------

ax.plot(

    [0,1],

    [0,1],

    "--",

    color="0.35",

    linewidth=2

)

# -----------------------------------------------------------
# Statistics
# -----------------------------------------------------------

ax.text(

    0.05,

    0.96,

    f"$r$ = {r_prob:.3f}\nRMSE = {rmse_prob:.3f}",

    transform=ax.transAxes,

    fontsize=8.5,

    ha="left",

    va="top",

    bbox=dict(

        boxstyle="round,pad=0.25",

        facecolor="white",

        edgecolor="0.75",

        linewidth=0.8

    )

)

# -----------------------------------------------------------
# Labels
# -----------------------------------------------------------

ax.set_xlabel(
    "Country Probability",
    fontsize=11,
    fontweight="bold"
)

ax.set_ylabel(
    "Continent Probability",
    fontsize=11,
    fontweight="bold"
)

ax.set_xlim(-0.02,1.02)
ax.set_ylim(-0.02,1.02)

ax.set_aspect("equal")

# -----------------------------------------------------------
# Style
# -----------------------------------------------------------

ax.grid(False)

ax.tick_params(
    axis="both",
    labelsize=9,
    width=1.4,
    length=3.5
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.spines["left"].set_linewidth(1.8)
ax.spines["bottom"].set_linewidth(1.8)

plt.tight_layout(pad=0.5)

plt.savefig(
    "Continent_Geographical_Probability_Validation.tiff",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)


plt.show()

