import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# ---------- 1. DATA: 60 ghar ----------
rng = np.random.default_rng(0)
n = 60
size     = rng.integers(800, 2200, n)          # sqft
bedrooms = rng.integers(1, 6, n)               # 1 se 5
price    = size * 0.9 + bedrooms * 150 + rng.normal(0, 150, n)
expensive = (price > np.median(price)).astype(int)   # 1 = expensive, 0 = cheap

df = pd.DataFrame({"size": size, "bedrooms": bedrooms, "expensive": expensive})
print(df.head(6)); print("\nCount:", df.expensive.value_counts().to_dict())

X = df[["size", "bedrooms"]]
y = df["expensive"]
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))

# ---------- 2. EK SPLIT: random_state badlo, score badalta hai ----------
print("\n--- Ek hi model, alag-alag split ---")
for rs in [1, 7, 42, 99, 123]:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=rs)
    model.fit(Xtr, ytr)
    print(f"random_state={rs:<4} accuracy = {model.score(Xte, yte):.3f}")

# ---------- 3. K-FOLD HAATH SE: andar kya hota hai ----------
print("\n--- 5-fold haath se ---")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = []
for i, (tr_idx, te_idx) in enumerate(kf.split(X), start=1):
    Xtr, Xte = X.iloc[tr_idx], X.iloc[te_idx]
    ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]
    model.fit(Xtr, ytr)                       # pipeline: scaler fit + KNN fit
    acc = model.score(Xte, yte)               # pipeline: scaler transform + predict
    scores.append(acc)
    sc = model.named_steps["standardscaler"]
    print(f"Round {i}: train={len(tr_idx)} test={len(te_idx)} "
          f"| size mean={sc.mean_[0]:.0f} std={sc.scale_[0]:.0f} | accuracy={acc:.3f}")
print(f"Average = {np.mean(scores):.3f}   Std = {np.std(scores):.3f}")

# ---------- 4. SHORTCUT: cross_val_score ----------
print("\n--- Wahi kaam ek line mein ---")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
res = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
print("Scores :", np.round(res, 3))
print(f"Mean   : {res.mean():.3f}")
print(f"Std    : {res.std():.3f}")