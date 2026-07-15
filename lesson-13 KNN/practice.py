from sklearn.neighbors import KNeighborsClassifier;
from sklearn.model_selection import train_test_split;
from sklearn.metrics import accuracy_score;
from sklearn.preprocessing import MinMaxScaler
import numpy as np;

# Students ka data: [hours_studied, sleep_hours]
X = np.array([
    [8, 7], [2, 4], [7, 8], [1, 3],
    [9, 6], [3, 5], [6, 7], [2, 3],
    [8, 8], [1, 4], [7, 6], [3, 4],
    [9, 7], [2, 5], [6, 8], [1, 3],
    [8, 6], [3, 4], [7, 7], [2, 3]
])
y = np.array([1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0])
# 1 = Pass, 0 = Fail;
x_train, x_test, y_train, y_test=train_test_split(X, y, test_size=0.2, random_state=42)

scaler=MinMaxScaler();
X_train_scaled=scaler.fit_transform(x_train)
X_test_scaled=scaler.transform(x_test)

model=KNeighborsClassifier(n_neighbors=3)
model.fit(X_train_scaled,y_train)

predictions=model.predict(X_test_scaled)

print(f"Accuracy: {accuracy_score(y_test,predictions):.2f}")

