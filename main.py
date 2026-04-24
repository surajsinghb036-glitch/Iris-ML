
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
 
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
 

BG      = "#0f1117"
SURFACE = "#161b22"
BORDER  = "#21262d"
TEXT    = "#e8e6df"
MUTED   = "#5a5855"
COLORS  = ["#7ab4e8", "#8ecf55", "#e0a84b"]
SPECIES = ["Iris setosa", "Iris versicolor", "Iris virginica"]
 
plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    SURFACE,
    "axes.edgecolor":    BORDER,
    "axes.labelcolor":   TEXT,
    "axes.titlecolor":   TEXT,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "axes.grid":         True,
    "grid.color":        BORDER,
    "grid.linewidth":    0.5,
    "xtick.color":       MUTED,
    "ytick.color":       MUTED,
    "text.color":        TEXT,
    "legend.facecolor":  SURFACE,
    "legend.edgecolor":  BORDER,
    "legend.fontsize":   10,
    "font.family":       "monospace",
    "figure.dpi":        120,
})
 
 

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
df["species_id"] = iris.target
 
print("=" * 60)
print("  IRIS FLOWER CLASSIFICATION PROJECT")
print("=" * 60)
print(f"\n{'Dataset shape:':<25} {df.shape}")
print(f"{'Features:':<25} {list(iris.feature_names)}")
print(f"{'Classes:':<25} {list(iris.target_names)}")
print(f"{'Samples per class:':<25} {dict(df['species'].value_counts())}")
print("\n── DESCRIPTIVE STATISTICS ──")
print(df.drop("species_id", axis=1).groupby("species").mean().round(2).to_string())
 
 

fig1 = plt.figure(figsize=(18, 14), facecolor=BG)
fig1.suptitle("IRIS DATASET — EXPLORATORY DATA ANALYSIS",
              fontsize=16, fontweight="bold", color=TEXT, y=0.98)
 
gs = gridspec.GridSpec(3, 4, figure=fig1, hspace=0.45, wspace=0.35)
 
feat_names = ["sepal length (cm)", "sepal width (cm)",
              "petal length (cm)", "petal width (cm)"]
short_names = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]
 

for i, (feat, short) in enumerate(zip(feat_names, short_names)):
    ax = fig1.add_subplot(gs[0, i])
    for j, (sp, col) in enumerate(zip(SPECIES, COLORS)):
        data = df[df["species"] == iris.target_names[j]][feat]
        ax.hist(data, bins=12, alpha=0.65, color=col, label=sp.split()[-1], edgecolor=BG, linewidth=0.5)
    ax.set_title(short, fontsize=11, pad=6)
    ax.set_xlabel("cm", fontsize=9, color=MUTED)
    ax.set_ylabel("Count", fontsize=9, color=MUTED)
    if i == 3:
        ax.legend(fontsize=8, loc="upper left")
 

pairs = [(2, 3), (0, 2), (0, 3)]
pair_labels = [("Petal Length", "Petal Width"),
               ("Sepal Length", "Petal Length"),
               ("Sepal Length", "Petal Width")]
 
for col_idx, ((xi, yi), (xlabel, ylabel)) in enumerate(zip(pairs, pair_labels)):
    ax = fig1.add_subplot(gs[1, col_idx])
    for j, (sp, color) in enumerate(zip(iris.target_names, COLORS)):
        mask = iris.target == j
        ax.scatter(iris.data[mask, xi], iris.data[mask, yi],
                   c=color, alpha=0.75, s=40, label=sp.capitalize(),
                   edgecolors="none")
    ax.set_xlabel(xlabel + " (cm)", fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel + " (cm)", fontsize=9, color=MUTED)
    ax.set_title(f"{xlabel} vs {ylabel}", fontsize=10)
    if col_idx == 0:
        ax.legend(fontsize=8)
 

ax_box = fig1.add_subplot(gs[1, 3])
for j, (sp, col) in enumerate(zip(iris.target_names, COLORS)):
    data = df[df["species"] == sp]["petal length (cm)"]
    bp = ax_box.boxplot(data, positions=[j], widths=0.5,
                        patch_artist=True, notch=False,
                        boxprops=dict(facecolor=col+"55", color=col, linewidth=1.2),
                        whiskerprops=dict(color=col, linewidth=1),
                        capprops=dict(color=col, linewidth=1.5),
                        medianprops=dict(color=TEXT, linewidth=2),
                        flierprops=dict(marker='o', color=col, markersize=4, alpha=0.5))
ax_box.set_xticks([0, 1, 2])
ax_box.set_xticklabels(["Setosa", "Versicolor", "Virginica"], fontsize=8)
ax_box.set_title("Petal Length Distribution", fontsize=10)
ax_box.set_ylabel("cm", fontsize=9, color=MUTED)
 

ax_heat = fig1.add_subplot(gs[2, :2])
corr = df[feat_names].corr()
im = ax_heat.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
ax_heat.set_xticks(range(4))
ax_heat.set_yticks(range(4))
ax_heat.set_xticklabels(["SepL", "SepW", "PetL", "PetW"], fontsize=9)
ax_heat.set_yticklabels(["SepL", "SepW", "PetL", "PetW"], fontsize=9)
ax_heat.set_title("Feature Correlation Matrix", fontsize=11)
for i in range(4):
    for j in range(4):
        ax_heat.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                     fontsize=9, color="white" if abs(corr.values[i,j]) > 0.5 else TEXT)
plt.colorbar(im, ax=ax_heat, fraction=0.04, pad=0.04)
 
ax_bar = fig1.add_subplot(gs[2, 2:])
x = np.arange(4)
w = 0.25
means = [df[df["species"]==sp][feat_names].mean().values for sp in iris.target_names]
for j, (sp, col, m) in enumerate(zip(iris.target_names, COLORS, means)):
    bars = ax_bar.bar(x + j*w, m, w, label=sp.capitalize(),
                      color=col+"88", edgecolor=col, linewidth=0.8)
ax_bar.set_xticks(x + w)
ax_bar.set_xticklabels(["Sepal L", "Sepal W", "Petal L", "Petal W"], fontsize=9)
ax_bar.set_title("Mean Feature Values by Species", fontsize=11)
ax_bar.set_ylabel("cm", fontsize=9, color=MUTED)
ax_bar.legend(fontsize=9)
 
plt.savefig("/home/claude/fig1_eda.png", dpi=130, bbox_inches="tight", facecolor=BG)
print("\n✓ Figure 1 saved: Exploratory Data Analysis")
 
 

X = iris.data
y = iris.target
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
 
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
 
print(f"\n── TRAIN / TEST SPLIT ──")
print(f"  Training samples : {len(X_train)}")
print(f"  Test samples     : {len(X_test)}")
 

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_sc, y_train)
y_pred = knn.predict(X_test_sc)
 
acc = accuracy_score(y_test, y_pred)
cv_scores = cross_val_score(knn, scaler.fit_transform(X), y, cv=5)
 
print(f"\n── KNN CLASSIFIER (k=5) ──")
print(f"  Test accuracy    : {acc:.2%}")
print(f"  CV accuracy      : {cv_scores.mean():.2%} ± {cv_scores.std():.2%}")
print("\n── CLASSIFICATION REPORT ──")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
 

fig2 = plt.figure(figsize=(18, 12), facecolor=BG)
fig2.suptitle("KNN CLASSIFICATION — MODEL RESULTS",
              fontsize=16, fontweight="bold", color=TEXT, y=0.98)
 
gs2 = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.45, wspace=0.35)
 

ax_cm = fig2.add_subplot(gs2[0, 0])
cm = confusion_matrix(y_test, y_pred)
im2 = ax_cm.imshow(cm, cmap="Blues", aspect="auto")
ax_cm.set_xticks([0,1,2])
ax_cm.set_yticks([0,1,2])
ax_cm.set_xticklabels(["Setosa","Versic.","Virgin."], fontsize=9)
ax_cm.set_yticklabels(["Setosa","Versic.","Virgin."], fontsize=9)
ax_cm.set_xlabel("Predicted", fontsize=10)
ax_cm.set_ylabel("Actual", fontsize=10)
ax_cm.set_title("Confusion Matrix", fontsize=12)
for i in range(3):
    for j in range(3):
        ax_cm.text(j, i, str(cm[i,j]), ha="center", va="center",
                   fontsize=16, fontweight="bold",
                   color=TEXT if cm[i,j] < cm.max()*0.7 else BG)
plt.colorbar(im2, ax=ax_cm, fraction=0.04, pad=0.04)
 

ax_k = fig2.add_subplot(gs2[0, 1])
k_vals = range(1, 21)
k_accs = []
for k in k_vals:
    m = KNeighborsClassifier(n_neighbors=k)
    m.fit(X_train_sc, y_train)
    k_accs.append(accuracy_score(y_test, m.predict(X_test_sc)))
ax_k.plot(list(k_vals), k_accs, color=COLORS[0], linewidth=2, marker="o",
          markersize=5, markerfacecolor=COLORS[0])
ax_k.axvline(x=5, color=COLORS[2], linestyle="--", linewidth=1.2, label="k=5 (chosen)")
ax_k.set_xlabel("k (number of neighbors)", fontsize=10)
ax_k.set_ylabel("Test Accuracy", fontsize=10)
ax_k.set_title("Accuracy vs k Value", fontsize=12)
ax_k.set_ylim(0.88, 1.02)
ax_k.legend(fontsize=9)
 

ax_pr = fig2.add_subplot(gs2[0, 2])
from sklearn.metrics import precision_recall_fscore_support
prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred)
x3 = np.arange(3)
w2 = 0.25
ax_pr.bar(x3 - w2, prec, w2, label="Precision", color=COLORS[0]+"aa", edgecolor=COLORS[0])
ax_pr.bar(x3,      rec,  w2, label="Recall",    color=COLORS[1]+"aa", edgecolor=COLORS[1])
ax_pr.bar(x3 + w2, f1,   w2, label="F1 Score",  color=COLORS[2]+"aa", edgecolor=COLORS[2])
ax_pr.set_xticks(x3)
ax_pr.set_xticklabels(["Setosa","Versicolor","Virginica"], fontsize=9)
ax_pr.set_ylim(0, 1.15)
ax_pr.set_title("Precision / Recall / F1 per Class", fontsize=12)
ax_pr.legend(fontsize=9)
for offset, vals in zip([x3-w2, x3, x3+w2], [prec, rec, f1]):
    for xi, v in zip(offset, vals):
        ax_pr.text(xi, v+0.01, f"{v:.2f}", ha="center", fontsize=8, color=MUTED)
 

ax_db = fig2.add_subplot(gs2[1, :2])
X2 = iris.data[:, 2:4]
X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y, test_size=0.2, random_state=42, stratify=y)
sc2 = StandardScaler()
X2_train_sc = sc2.fit_transform(X2_train)
X2_test_sc  = sc2.transform(X2_test)
knn2 = KNeighborsClassifier(n_neighbors=5)
knn2.fit(X2_train_sc, y2_train)
 
h = 0.02
x_min, x_max = X2[:, 0].min()-0.5, X2[:, 0].max()+0.5
y_min, y_max = X2[:, 1].min()-0.5, X2[:, 1].max()+0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Z = knn2.predict(sc2.transform(np.c_[xx.ravel(), yy.ravel()]))
Z = Z.reshape(xx.shape)
 
ax_db.contourf(xx, yy, Z, alpha=0.25,
               colors=[COLORS[0]+"55", COLORS[1]+"55", COLORS[2]+"55"])
ax_db.contour(xx, yy, Z, colors=[BORDER], linewidths=0.5, linestyles="--")
for j, col in enumerate(COLORS):
    mask = y == j
    ax_db.scatter(X2[mask, 0], X2[mask, 1], c=col, s=40,
                  alpha=0.85, label=iris.target_names[j].capitalize(), edgecolors="none")
ax_db.set_xlabel("Petal Length (cm)", fontsize=10)
ax_db.set_ylabel("Petal Width (cm)", fontsize=10)
ax_db.set_title("KNN Decision Boundary (Petal Features)", fontsize=12)
ax_db.legend(fontsize=9)
 

ax_cv = fig2.add_subplot(gs2[1, 2])
models_cv = {
    "KNN": KNeighborsClassifier(5),
    "Decision\nTree": DecisionTreeClassifier(random_state=42),
    "Logistic\nReg.": LogisticRegression(max_iter=200, random_state=42),
    "SVM": SVC(kernel="rbf", random_state=42),
    "Random\nForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Naive\nBayes": GaussianNB(),
}
cv_means, cv_stds = [], []
for name, model in models_cv.items():
    scores = cross_val_score(model, scaler.fit_transform(X), y, cv=5)
    cv_means.append(scores.mean())
    cv_stds.append(scores.std())
 
bar_colors = [COLORS[0]]*2 + [COLORS[1]]*2 + [COLORS[2]]*2
bars = ax_cv.barh(list(models_cv.keys()), cv_means, xerr=cv_stds,
                  color=[c+"88" for c in bar_colors],
                  edgecolor=[c for c in bar_colors],
                  linewidth=0.8, capsize=4, error_kw={"ecolor": MUTED, "linewidth":1})
ax_cv.set_xlim(0.88, 1.02)
ax_cv.set_xlabel("5-Fold CV Accuracy", fontsize=10)
ax_cv.set_title("Algorithm Comparison", fontsize=12)
for i, (mean, std) in enumerate(zip(cv_means, cv_stds)):
    ax_cv.text(mean + 0.001, i, f"{mean:.2%}", va="center", fontsize=8, color=TEXT)
 
plt.savefig("/home/claude/fig2_results.png", dpi=130, bbox_inches="tight", facecolor=BG)
print("✓ Figure 2 saved: Model Results")
 
 

fig3, axes = plt.subplots(2, 2, figsize=(14, 11), facecolor=BG)
fig3.suptitle("FEATURE IMPORTANCE & ADVANCED ANALYSIS",
              fontsize=15, fontweight="bold", color=TEXT, y=0.98)
 

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
importances = rf.feature_importances_
feat_labels = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]
sorted_idx = np.argsort(importances)[::-1]
 
ax = axes[0, 0]
bar_c = [COLORS[2] if i in sorted_idx[:2] else COLORS[0]+"88" for i in range(4)]
ax.bar(range(4), importances[sorted_idx],
       color=[bar_c[i] for i in range(4)],
       edgecolor=[COLORS[2] if i in [0,1] else COLORS[0] for i in range(4)],
       linewidth=0.8)
ax.set_xticks(range(4))
ax.set_xticklabels([feat_labels[i] for i in sorted_idx], fontsize=9)
ax.set_ylabel("Importance Score", fontsize=10)
ax.set_title("Random Forest Feature Importance", fontsize=12)
for i, v in enumerate(importances[sorted_idx]):
    ax.text(i, v+0.005, f"{v:.3f}", ha="center", fontsize=9, color=TEXT)
 

ax2 = axes[0, 1]
from sklearn.model_selection import learning_curve
train_sizes, train_scores, val_scores = learning_curve(
    KNeighborsClassifier(5), scaler.fit_transform(X), y,
    train_sizes=np.linspace(0.1, 1.0, 10), cv=5, scoring="accuracy"
)
ax2.plot(train_sizes, train_scores.mean(axis=1), color=COLORS[0], linewidth=2,
         label="Train accuracy", marker="o", markersize=5)
ax2.fill_between(train_sizes,
                 train_scores.mean(axis=1)-train_scores.std(axis=1),
                 train_scores.mean(axis=1)+train_scores.std(axis=1),
                 alpha=0.15, color=COLORS[0])
ax2.plot(train_sizes, val_scores.mean(axis=1), color=COLORS[1], linewidth=2,
         label="CV accuracy", marker="s", markersize=5)
ax2.fill_between(train_sizes,
                 val_scores.mean(axis=1)-val_scores.std(axis=1),
                 val_scores.mean(axis=1)+val_scores.std(axis=1),
                 alpha=0.15, color=COLORS[1])
ax2.set_xlabel("Training samples", fontsize=10)
ax2.set_ylabel("Accuracy", fontsize=10)
ax2.set_title("Learning Curve", fontsize=12)
ax2.legend(fontsize=9)
ax2.set_ylim(0.8, 1.05)
 

ax3 = axes[1, 0]
data_vl = [df[df["species"]==sp]["petal length (cm)"].values for sp in iris.target_names]
vp = ax3.violinplot(data_vl, positions=[0,1,2], widths=0.65,
                    showmeans=True, showmedians=False)
for i, (body, col) in enumerate(zip(vp["bodies"], COLORS)):
    body.set_facecolor(col)
    body.set_alpha(0.5)
    body.set_edgecolor(col)
vp["cmeans"].set_color(TEXT)
vp["cmins"].set_color(BORDER)
vp["cmaxes"].set_color(BORDER)
vp["cbars"].set_color(BORDER)
ax3.set_xticks([0,1,2])
ax3.set_xticklabels(["Setosa","Versicolor","Virginica"], fontsize=9)
ax3.set_ylabel("Petal Length (cm)", fontsize=10)
ax3.set_title("Petal Length Violin Plot", fontsize=12)
 

ax4 = axes[1, 1]
knn_full = KNeighborsClassifier(n_neighbors=5)
knn_full.fit(X_train_sc, y_train)
probas = knn_full.predict_proba(X_test_sc)
max_conf = probas.max(axis=1)
correct = (knn_full.predict(X_test_sc) == y_test)
ax4.scatter(range(len(max_conf)), np.sort(max_conf)[::-1],
            c=[COLORS[1] if c else COLORS[2] for c in correct[np.argsort(max_conf)[::-1]]],
            s=50, alpha=0.85, edgecolors="none")
ax4.axhline(y=0.8, color=MUTED, linestyle="--", linewidth=1, label="80% threshold")
ax4.set_xlabel("Test sample (sorted by confidence)", fontsize=10)
ax4.set_ylabel("Prediction confidence", fontsize=10)
ax4.set_title("Prediction Confidence per Sample", fontsize=12)
from matplotlib.lines import Line2D
legend_els = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor=COLORS[1], markersize=8, label='Correct'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor=COLORS[2], markersize=8, label='Incorrect'),
]
ax4.legend(handles=legend_els, fontsize=9)
 
fig3.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("/home/claude/fig3_analysis.png", dpi=130, bbox_inches="tight", facecolor=BG)
print("✓ Figure 3 saved: Feature Importance & Analysis")
 
 

print("\n" + "=" * 60)
print("  FINAL RESULTS SUMMARY")
print("=" * 60)
results = {}
for name, model in models_cv.items():
    clean_name = name.replace("\n", " ")
    scores = cross_val_score(model, scaler.fit_transform(X), y, cv=5)
    results[clean_name] = scores.mean()
    print(f"  {clean_name:<20} CV Acc: {scores.mean():.2%} ± {scores.std():.2%}")
 
best = max(results, key=results.get)
print(f"\n  ✓ Best model: {best} ({results[best]:.2%})")
print(f"  ✓ KNN (k=5) test accuracy: {acc:.2%}")
print(f"  ✓ Figures saved: fig1_eda.png, fig2_results.png, fig3_analysis.png")
print("=" * 60)