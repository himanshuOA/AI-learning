from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Features: [contains_win, contains_free, contains_money, contains_meeting]
X = np.array([
    [1, 1, 1, 0],  # "win free money"
    [0, 0, 0, 1],  # "meeting tomorrow"
    [1, 1, 0, 0],  # "win free prize"
    [0, 0, 0, 1],  # "project meeting"
    [1, 0, 1, 0],  # "win money now"
    [0, 0, 0, 1],  # "team meeting"
    [1, 1, 1, 0],  # "free money win"
    [0, 0, 0, 1],  # "schedule meeting"
    [1, 1, 0, 0],  # "free prize win"
    [0, 0, 1, 0],  # "money transfer"
])
y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
# 1 = SPAM, 0 = NOT SPAM

X_train, X_test, y_train, y_test=train_test_split(X,y,random_state=42, test_size=0.2)

model=GaussianNB()
model.fit(X_train,y_train)

prediction=model.predict(X_test)

for i, pred in enumerate(prediction):
    print(f"Email {i+1}: {'SPAM ❌' if pred==1 else 'NOT SPAM ✅'}")

# Probability bhi dekho
proba = model.predict_proba(X_test)
print(f"\nProbabilities:")
for i in range(len(X_test)):
    print(f"Email {i+1}: SPAM={proba[i][1]:.0%} NOT SPAM={proba[i][0]:.0%}")

# Naya email predict karo
new_email = np.array([[1, 1, 1, 0]])
result = model.predict(new_email)
prob   = model.predict_proba(new_email)
print(f"\nNaya email [win free money]:")
print(f"Prediction: {'SPAM ❌' if result[0]==1 else 'NOT SPAM ✅'}")
print(f"Confidence: SPAM={prob[0][1]:.0%} NOT SPAM={prob[0][0]:.0%}")
