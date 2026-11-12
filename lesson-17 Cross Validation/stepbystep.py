import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

np.set_printoptions(linewidth=110)
def H(t): print("\n" + "="*8, t, "="*8)

H("STEP 1: random generator")
rng = np.random.default_rng(0)
print(rng)

H("STEP 2: size = 60 random integers between 800 and 2199")
n = 60
size = rng.integers(800, 2200, n)
print(size); print("count:", len(size), "| min:", size.min(), "| max:", size.max())

H("STEP 3: bedrooms = 60 random integers between 1 and 5")
bedrooms = rng.integers(1, 6, n)
print(bedrooms)

H("STEP 4: price = size*0.9 + bedrooms*150 + noise")
noise = rng.normal(0, 150, n)
print("noise (first 5):", np.round(noise[:5], 1))
price = size * 0.9 + bedrooms * 150 + noise
print("house 0 by hand:", size[0], "*0.9 +", bedrooms[0], "*150 +", round(noise[0],1), "=", round(price[0],1))
print("price (first 8):", np.round(price[:8], 0))

H("STEP 5: median, comparison, 0/1 label")
med = np.median(price)
print("median price:", round(med, 1))
flag = price > med
print("price > median (first 8):", flag[:8])
expensive = flag.astype(int)
print("as 0/1 (first 8):        ", expensive[:8])
print("total expensive:", expensive.sum(), "| total cheap:", (expensive==0).sum())

H("STEP 6: table")
df = pd.DataFrame({"size": size, "bedrooms": bedrooms, "expensive": expensive})
print(df.head(8)); print("shape (rows, cols):", df.shape)
print("value_counts:", df.expensive.value_counts().to_dict())

H("STEP 7: X (questions) and y (answers)")
X = df[["size", "bedrooms"]]; y = df["expensive"]
print("X first 3 rows:\n", X.head(3)); print("y first 3 rows:\n", y.head(3).to_string())

H("STEP 8: pipeline")
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
print(model)
print("steps:", list(model.named_steps.keys()))

H("STEP 9: one split with random_state=42")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
print("train rows:", len(Xtr), "| test rows:", len(Xte))
print("test row numbers:", sorted(Xte.index.tolist()))
model.fit(Xtr, ytr)
sc = model.named_steps["standardscaler"]
print("scaler learned mean  [size, bedrooms]:", np.round(sc.mean_, 2))
print("scaler learned std   [size, bedrooms]:", np.round(sc.scale_, 2))
t0 = Xte.iloc[0]
s0 = (t0.values - sc.mean_) / sc.scale_
print("first test house:", t0.to_dict())
print("scaled by hand  :", np.round(s0, 3), " <- (value - mean) / std")
print("scaled by sklearn:", np.round(sc.transform(Xte.iloc[[0]])[0], 3))
pred = model.predict(Xte)
print("predictions:", pred); print("actual     :", yte.values)
print("correct:", (pred == yte.values).sum(), "of", len(yte), "=", round((pred == yte.values).mean(), 3))
print("model.score:", round(model.score(Xte, yte), 3))

H("STEP 10: how KNN decided for that first test house")
Xtr_s = sc.transform(Xtr); d = np.sqrt(((Xtr_s - s0)**2).sum(axis=1))
order = np.argsort(d)[:5]
for r, i in enumerate(order, 1):
    print(f"neighbour {r}: distance={d[i]:.3f} | label={ytr.iloc[i]} | size={Xtr.iloc[i,0]}, bedrooms={Xtr.iloc[i,1]}")
votes = ytr.iloc[order].values
print("votes:", votes, "-> ones:", votes.sum(), "zeros:", (votes==0).sum(), "-> predicted", int(votes.sum() > 2), "| actual", yte.iloc[0])

H("STEP 11: KFold, 5 hisse, round by round")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = []
for i, (tr_idx, te_idx) in enumerate(kf.split(X), start=1):
    print(f"\n--- Round {i} ---")
    print("test row numbers :", sorted(te_idx.tolist()))
    print("train count:", len(tr_idx), "| test count:", len(te_idx))
    model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    sc = model.named_steps["standardscaler"]
    print("scaler mean:", np.round(sc.mean_, 1), "| std:", np.round(sc.scale_, 1))
    p = model.predict(X.iloc[te_idx]); a = y.iloc[te_idx].values
    print("predicted:", p); print("actual   :", a)
    acc = (p == a).mean(); scores.append(acc)
    print(f"correct {(p==a).sum()}/12 -> accuracy {acc:.3f}")

H("STEP 12: average and std of the 5 scores")
print("scores:", np.round(scores, 3))
print("sum:", round(sum(scores), 3), "/ 5 = mean", round(np.mean(scores), 3))
print("std:", round(np.std(scores), 3))

H("STEP 13: every row appears in test exactly once")
seen = np.concatenate([te for _, te in kf.split(X)])
print("total test entries:", len(seen), "| unique rows:", len(set(seen)))

H("STEP 14: shortcut cross_val_score")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
res = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
print("scores:", np.round(res, 3)); print("mean:", round(res.mean(), 3), "| std:", round(res.std(), 3))
for i, (tr, te) in enumerate(skf.split(X, y), 1):
    print(f"fold {i}: test has {int(y.iloc[te].sum())} expensive and {int((y.iloc[te]==0).sum())} cheap")