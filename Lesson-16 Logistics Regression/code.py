from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
import numpy as np

# Data
X = np.array([
    [1500, 3, 1], [600,  1, 0],
    [2000, 4, 1], [800,  2, 0],
    [1800, 3, 1], [700,  1, 0],
    [2200, 4, 1], [900,  2, 0],
    [1600, 3, 1], [750,  1, 0],
    [1900, 4, 1], [650,  1, 0],
    [2500, 5, 1], [850,  2, 0],
    [1700, 3, 1], [720,  1, 0],
    [2100, 4, 1], [780,  2, 0],
    [1400, 3, 1], [680,  1, 0]
])
y = np.array([1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

#scaling

scaler=MinMaxScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

#training

model=LogisticRegression()
model.fit(X_train_scaled,y_train)

prediction=model.predict(X_test_scaled)

print(f"Accuracy:{accuracy_score(y_test,prediction):.2f}")
proba = model.predict_proba(X_test_scaled)
print(proba)