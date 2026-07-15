from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge;
from sklearn.metrics import mean_squared_error;
import numpy as np

sizes  = [600,800,1000,1200,1500,1800,2000,2200,2500,3000]
prices = [25, 32, 40,  48,  60,  72,  80,  88,  100, 120]


x_train=np.array(sizes).reshape(-1,1)
y_train=np.array(prices)

x_train, x_test, y_train, y_test=train_test_split(x_train, y_train, train_size=0.2, random_state=42)

model=Ridge(alpha=1.0)
model.fit(x_train, y_train)

train_predict=model.predict(x_train)
test_predict=model.predict(x_test)

train_rmse=np.sqrt(mean_squared_error(y_train, train_predict))
test_rmse=np.sqrt(mean_squared_error(y_test,test_predict))

print(f"Train RMSE: {train_rmse:.2f}")
print(f"Test RMSE:  {test_rmse:.2f}")

if test_rmse - train_rmse > 10:
    print("WARNING: Overfitting detected!")
else:
    print("Good fit! ✅")


