from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

X = np.array([
    [1500, 3, 1],
    [600,  1, 0],
    [2000, 4, 1],
    [800,  2, 0],
    [1800, 3, 1],
    [700,  1, 0],
    [2200, 4, 1],
    [900,  2, 0],
    [1600, 3, 1],
    [750,  1, 0],
    [1900, 4, 1],
    [650,  1, 0],
    [2500, 5, 1],
    [850,  2, 0],
    [1700, 3, 1],
    [720,  1, 0],
    [2100, 4, 1],
    [780,  2, 0],
    [1400, 3, 1],
    [680,  1, 0]
])
y = np.array([1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0])

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(max_depth=3)
model.fit(x_train, y_train)

prediction = model.predict(x_test)
print(f"Accuracy: {accuracy_score(y_test, prediction):.2f}")

new_house = np.array([[1700, 3, 1]])
result = model.predict(new_house)
print(f"1700sqft, 3bed, good → {'Expensive' if result[0]==1 else 'Cheap'}")

# Feature names ke saath dikhao
feature_names = ['Size', 'Bedrooms', 'Location']
print("\nFeature Importance:")
for name, imp in zip(feature_names, model.feature_importances_):
    bar = '█' * int(imp * 20)
    print(f"{name:12} → {bar} {imp:.3f}")