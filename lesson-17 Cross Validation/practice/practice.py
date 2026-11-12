import pandas as pd 
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

rng=np.random.default_rng(0)
size=rng.integers(800,2200,60)
bedrooms=rng.integers(1,6,60)
price=size*0.9+bedrooms*150+rng.normal(0,150,60)

X=pd.DataFrame({"bedrooms":bedrooms, "size":size})
y=(price>np.median(price)).astype(int);
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

for m in [KNeighborsClassifier(), DecisionTreeClassifier(), LogisticRegression()]:
    model=make_pipeline(StandardScaler(),m)
    s=cross_val_score(model,X,y,cv=cv)
    print(type(m).__name__, s.mean().round(3), s.std().round(3))
