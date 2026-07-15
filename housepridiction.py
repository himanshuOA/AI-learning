import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Step 1: Data
sizes  = [600,800,1000,1200,1500,1800,2000,2200,2500,3000]
prices = [25, 32, 40,  48,  60,  72,  80,  88,  100, 120]

# Step 2: Prepare
X = np.array(sizes).reshape(-1, 1)
y = np.array(prices)

# Step 3: Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Step 4: Train
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict
predictions = model.predict(X_test)

# Step 6: Measure
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f"RMSE: ₹{rmse:.2f} Lakhs")

# Step 7: New house
new_house = np.array([[1700]])
print(f"1700 sqft → ₹{model.predict(new_house)[0]:.1f} Lakhs")