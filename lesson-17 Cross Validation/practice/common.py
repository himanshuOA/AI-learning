import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(0)
n = 60
size = rng.integers(800, 2200, n)
bedrooms = rng.integers(1, 6, n)
price = size * 0.9 + bedrooms * 150 + rng.normal(0, 150, n)
y = pd.Series((price > np.median(price)).astype(int)) # 1 = expensive
X = pd.DataFrame({"size": size, "bedrooms": bedrooms})
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
