from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import MinMaxScaler
import numpy as np


# EMAIL DATA

# Features:
# [win, free, money, prize, meeting, update, project, team]
X = np.array([
    # SPAM emails
    [1, 1, 1, 0, 0, 0, 0, 0],  # "win free money"
    [1, 1, 0, 1, 0, 0, 0, 0],  # "win free prize"
    [1, 0, 1, 0, 0, 0, 0, 0],  # "win money now"
    [0, 1, 1, 0, 0, 0, 0, 0],  # "free money offer"
    [1, 1, 1, 1, 0, 0, 0, 0],  # "win free money prize"
    [0, 1, 0, 1, 0, 0, 0, 0],  # "free prize winner"
    [1, 0, 0, 1, 0, 0, 0, 0],  # "win prize now"
    [0, 1, 1, 1, 0, 0, 0, 0],  # "free money prize"
    [1, 1, 0, 0, 0, 0, 0, 0],  # "win free offer"
    [0, 0, 1, 1, 0, 0, 0, 0],  # "money prize claim"

    # NOT SPAM emails
    [0, 0, 0, 0, 1, 0, 0, 0],  # "meeting tomorrow"
    [0, 0, 0, 0, 1, 1, 0, 0],  # "meeting update"
    [0, 0, 0, 0, 0, 1, 1, 0],  # "project update"
    [0, 0, 0, 0, 0, 0, 1, 1],  # "project team"
    [0, 0, 0, 0, 1, 0, 1, 0],  # "meeting project"
    [0, 0, 0, 0, 0, 1, 0, 1],  # "update team"
    [0, 0, 0, 0, 1, 1, 1, 0],  # "meeting update project"
    [0, 0, 0, 0, 0, 0, 1, 1],  # "team project review"
    [0, 0, 0, 0, 1, 0, 0, 1],  # "team meeting"
    [0, 0, 0, 0, 0, 1, 1, 1],  # "project team update"
])

y = np.array([
    1,1,1,1,1,1,1,1,1,1,  # SPAM
    0,0,0,0,0,0,0,0,0,0   # NOT SPAM
])

feature_names = ['win', 'free', 'money', 'prize',
                 'meeting', 'update', 'project', 'team']

# SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# SCALING

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)


# 6 MODELS

models = {
    'Logistic Regression': LogisticRegression(),
    'Naive Bayes':         MultinomialNB(),
    'KNN':                 KNeighborsClassifier(n_neighbors=3),
    'SVM':                 SVC(kernel='rbf', probability=True),
    'Decision Tree':       DecisionTreeClassifier(max_depth=3),
    'Random Forest':       RandomForestClassifier(n_estimators=100)
}

# TRAIN + EVALUATE

print("=" * 45)
print("   SMART SPAM DETECTOR — MODEL COMPARISON")
print("=" * 45)

results = {}

for name, model in models.items():
    # Naive Bayes scaling nahi chahiye
    if name == 'Naive Bayes':
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
    else:
        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, pred)
    results[name] = acc

    bar = '█' * int(acc * 20)
    print(f"{name:22} {bar} {acc:.0%}")

print("=" * 45)

# Best model
best_model_name = max(results, key=results.get)
best_acc = results[best_model_name]
print(f"\n Best Model: {best_model_name} ({best_acc:.0%})")

# =====================
# PREDICT NAYA EMAIL
# =====================
print("\n" + "=" * 45)
print("    NEW EMAIL TEST")
print("=" * 45)

test_emails = {
    "Win free money now!":     [1, 1, 1, 0, 0, 0, 0, 0],
    "Meeting tomorrow 3pm":    [0, 0, 0, 0, 1, 0, 0, 0],
    "Free prize winner claim": [0, 1, 0, 1, 0, 0, 0, 0],
    "Project team update":     [0, 0, 0, 0, 0, 1, 1, 1],
}

# Best model use karo predict ke liye
best_model = models[best_model_name]

for email_text, features in test_emails.items():
    email_array = np.array([features])

    if best_model_name == 'Naive Bayes':
        pred  = best_model.predict(email_array)
        proba = best_model.predict_proba(email_array)
    else:
        email_scaled = scaler.transform(email_array)
        pred  = best_model.predict(email_scaled)
        proba = best_model.predict_proba(email_scaled)

    result = "SPAM " if pred[0] == 1 else "NOT SPAM "
    conf   = proba[0][1] if pred[0]==1 else proba[0][0]

    print(f"\nEmail: '{email_text}'")
    print(f"Result: {result} ({conf:.0%} confident)")

