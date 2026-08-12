"""
Extensive regression analysis: Job roles / industries vs personality (Work Style) traits
Dataset: real O*NET 29.2 "Work Styles" database, 858 occupations, 16 traits, 13,728 ratings
Two directions are tested, since "regress industry on traits" and "regress traits on industry"
answer different questions:

  A) Trait ~ Industry   (OLS with industry dummy variables, one model per trait)
     -> How much of a trait's variation across the labor market is explained by
        which industry a job sits in?

  B) Industry ~ Traits  (multinomial logistic regression, one model overall)
     -> Given a personality profile, how accurately can we predict which industry
        a job belongs to? Which traits drive that prediction per industry?

  C) Canonical Correlation Analysis between the full trait set and industry set
     -> How correlated are the two multivariate systems as a whole?
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
import statsmodels.api as sm
import statsmodels.formula.api as smf

plt.rcParams.update({"font.size": 9, "figure.dpi": 160})

# ---------------------------------------------------------------------------
# 0. Load data: occupation x trait matrix + industry label per occupation
# ---------------------------------------------------------------------------
SOC_MAJOR_GROUPS = {
    "11": "Management", "13": "Business & Financial Operations", "15": "Computer & Mathematical",
    "17": "Architecture & Engineering", "19": "Life, Physical & Social Science", "21": "Community & Social Service",
    "23": "Legal", "25": "Education, Training & Library", "27": "Arts, Design, Entertainment, Sports & Media",
    "29": "Healthcare Practitioners & Technical", "31": "Healthcare Support", "33": "Protective Service",
    "35": "Food Preparation & Serving", "37": "Building & Grounds Cleaning & Maintenance",
    "39": "Personal Care & Service", "41": "Sales & Related", "43": "Office & Administrative Support",
    "45": "Farming, Fishing & Forestry", "47": "Construction & Extraction",
    "49": "Installation, Maintenance & Repair", "51": "Production", "53": "Transportation & Material Moving",
    "55": "Military Specific",
}

df = pd.read_csv("work_styles_parsed.csv")
df["data_value"] = df["data_value"].astype(float)
df["industry"] = df["soc_code"].str[:2].map(SOC_MAJOR_GROUPS)

pivot = df.pivot_table(index="soc_code", columns="element_name", values="data_value")
industry = df.drop_duplicates("soc_code").set_index("soc_code")["industry"].reindex(pivot.index)

# keep industries with enough occupations for stable modeling
counts = industry.value_counts()
keep = counts[counts >= 15].index
mask = industry.isin(keep)
X_traits = pivot.loc[mask]
y_industry = industry.loc[mask]
print(f"Modeling on {mask.sum()} occupations across {y_industry.nunique()} industries "
      f"(dropped {(~mask).sum()} occupations in industries with <15 occupations)\n")

traits = list(X_traits.columns)

# ---------------------------------------------------------------------------
# A. Trait ~ Industry  (one OLS / ANOVA model per trait, 16 models total)
# ---------------------------------------------------------------------------
print("=" * 78)
print("A) TRAIT ~ INDUSTRY  (does industry membership explain trait importance?)")
print("=" * 78)

anova_results = []
model_df = X_traits.copy()
model_df["industry"] = y_industry.values

for trait in traits:
    safe_col = "y"
    tmp = model_df[[trait, "industry"]].rename(columns={trait: safe_col})
    model = smf.ols(f"{safe_col} ~ C(industry)", data=tmp).fit()
    anova_results.append({
        "trait": trait,
        "r2": model.rsquared,
        "f_stat": model.fvalue,
        "p_value": model.f_pvalue,
        "n": int(model.nobs),
    })

anova_df = pd.DataFrame(anova_results).sort_values("r2", ascending=False)
pd.set_option("display.width", 120)
print(anova_df.to_string(index=False, formatters={"r2": "{:.3f}".format, "f_stat": "{:.1f}".format,
                                                    "p_value": "{:.2e}".format}))
print()
print("Interpretation: R^2 = share of a trait's variance across 858 occupations explained")
print("purely by which of the 22 industries the occupation belongs to.\n")

# ---------------------------------------------------------------------------
# B. Industry ~ Traits  (multinomial logistic regression, single model)
# ---------------------------------------------------------------------------
print("=" * 78)
print("B) INDUSTRY ~ TRAITS  (multinomial logistic regression, all 22 industries)")
print("=" * 78)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_traits.values)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_industry.values, test_size=0.25, random_state=42, stratify=y_industry.values
)

clf = LogisticRegression(max_iter=5000, C=1.0)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average="macro")
baseline = y_industry.value_counts(normalize=True).max()
print(f"Held-out test accuracy : {acc:.3f}  (n_test={len(y_test)})")
print(f"Macro F1 score         : {f1:.3f}")
print(f"Naive baseline (always guess largest industry): {baseline:.3f}")
print(f"Lift over baseline     : {acc/baseline:.2f}x\n")

# refit on full data for interpretable coefficients
clf_full = LogisticRegression(max_iter=5000, C=1.0)
clf_full.fit(X_scaled, y_industry.values)
coef_df = pd.DataFrame(clf_full.coef_, index=clf_full.classes_, columns=traits)

print("Top 3 traits driving prediction, per industry (standardized logistic coefficients):")
for ind in coef_df.index:
    top3 = coef_df.loc[ind].sort_values(ascending=False).head(3)
    print(f"  {ind:45s} " + ", ".join(f"{t} ({v:+.2f})" for t, v in top3.items()))
print()

# ---------------------------------------------------------------------------
# C. Canonical Correlation Analysis: trait system vs industry system
# ---------------------------------------------------------------------------
print("=" * 78)
print("C) CANONICAL CORRELATION ANALYSIS (traits vs industry dummy set)")
print("=" * 78)

industry_dummies = pd.get_dummies(y_industry).astype(float)
n_components = 5
cca = CCA(n_components=n_components)
X_c, Y_c = cca.fit_transform(X_scaled, industry_dummies.values)
canon_corrs = [np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1] for i in range(n_components)]
for i, c in enumerate(canon_corrs, 1):
    print(f"  Canonical correlation {i}: r = {c:.3f}")
print()

# ---------------------------------------------------------------------------
# Visualization 1: R^2 per trait (bar chart)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.5))
ordered = anova_df.sort_values("r2")
ax.barh(ordered["trait"], ordered["r2"], color="#2a78d6")
ax.set_xlabel("R^2 (variance explained by industry, OLS)")
ax.set_title("How much does industry explain each trait?\n(858 occupations, 22 industries)")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("reg_chart1_trait_r2.png")
plt.close()

# ---------------------------------------------------------------------------
# Visualization 2: confusion matrix heatmap
# ---------------------------------------------------------------------------
labels_sorted = sorted(y_industry.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels_sorted, normalize="true")
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(labels_sorted))); ax.set_xticklabels(labels_sorted, rotation=90, fontsize=7)
ax.set_yticks(range(len(labels_sorted))); ax.set_yticklabels(labels_sorted, fontsize=7)
ax.set_xlabel("Predicted industry"); ax.set_ylabel("Actual industry")
ax.set_title(f"Confusion matrix: predicting industry from personality traits\nTest accuracy = {acc:.2f}")
fig.colorbar(im, fraction=0.03, pad=0.02, label="Row-normalized proportion")
plt.tight_layout()
plt.savefig("reg_chart2_confusion_matrix.png")
plt.close()

# ---------------------------------------------------------------------------
# Visualization 3: standardized coefficient heatmap (industry x trait)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 8.5))
vmax = np.abs(coef_df.values).max()
im = ax.imshow(coef_df.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(len(traits))); ax.set_xticklabels(traits, rotation=90, fontsize=7)
ax.set_yticks(range(len(coef_df.index))); ax.set_yticklabels(coef_df.index, fontsize=7)
ax.set_title("Logistic regression coefficients\n(which traits push prediction toward each industry)")
fig.colorbar(im, fraction=0.03, pad=0.02, label="Standardized coefficient")
plt.tight_layout()
plt.savefig("reg_chart3_coefficient_heatmap.png")
plt.close()

# ---------------------------------------------------------------------------
# Visualization 4: PCA scatter of occupations colored by industry
# ---------------------------------------------------------------------------
pca = PCA(n_components=2)
pcs = pca.fit_transform(X_scaled)
fig, ax = plt.subplots(figsize=(9, 7))
cmap = plt.get_cmap("tab20")
for i, ind in enumerate(sorted(y_industry.unique())):
    m = y_industry.values == ind
    ax.scatter(pcs[m, 0], pcs[m, 1], s=18, color=cmap(i % 20), label=ind, alpha=0.8)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
ax.set_title("858 occupations in personality-trait space, colored by industry")
ax.legend(fontsize=6, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.tight_layout()
plt.savefig("reg_chart4_pca_scatter.png")
plt.close()

print("All charts saved: reg_chart1..4")
