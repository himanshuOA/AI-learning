import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split;
from sklearn.metrics import mean_squared_error;

hours  = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
marks  = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100] 

x=np.array(hours).reshape(-1,1)
y=np.array(marks)

x_train, x_test, y_train, y_test=train_test_split(
    x, y, test_size=0.2, random_state=42
)

modal=LinearRegression()
modal.fit(x_train, y_train)

predictions=modal.predict(x_test)


rsme=np.sqrt(mean_squared_error(y_test, predictions))
print(f"rsme: {rsme:.2f} hours ")

new_hour=np.array([[7.5]])

print(f"house price :  {modal.predict(new_hour)[0]:.1f}")


