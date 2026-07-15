from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

# Data
sizes  = [600,800,1000,1200,1500,1800,2000,2200,2500,3000]
prices = [25, 32, 40,  48,  60,  72,  80,  88,  100, 120]

X = np.array(sizes).reshape(-1,1)
y = np.array(prices)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# L2 Regularization (Ridge)
model = Ridge(alpha=1.0)
model.fit(X_train, y_train)

train_pred = model.predict(X_train)
test_pred  = model.predict(X_test)

train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
test_rmse  = np.sqrt(mean_squared_error(y_test, test_pred))

print(f"Train RMSE: {train_rmse:.2f}")
print(f"Test RMSE:  {test_rmse:.2f}")

if test_rmse - train_rmse > 10:
    print("WARNING: Overfitting detected!")
else:
    print("Good fit! ✅")