import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix)

# ---- Step 1: Sample EURUSD Data ----
# (Real project mein yahan MT5 se data aayega)
data = {
    'Open':  [1.1000, 1.1020, 1.0990, 1.1010, 1.0980,
              1.1030, 1.1005, 1.0975, 1.1050, 1.1020,
              1.1000, 1.0960, 1.0980, 1.1010, 1.0990,
              1.1040, 1.1015, 1.0970, 1.1060, 1.1030],
    'High':  [1.1030, 1.1040, 1.1020, 1.1025, 1.1010,
              1.1050, 1.1030, 1.1000, 1.1070, 1.1045,
              1.1020, 1.0990, 1.1010, 1.1030, 1.1015,
              1.1060, 1.1040, 1.1000, 1.1080, 1.1055],
    'Low':   [1.0990, 1.1000, 1.0970, 1.0995, 1.0960,
              1.1010, 1.0985, 1.0955, 1.1030, 1.1000,
              1.0980, 1.0940, 1.0960, 1.0990, 1.0970,
              1.1020, 1.0995, 1.0950, 1.1040, 1.1010],
    'Close': [1.1020, 1.1005, 1.1010, 1.0995, 1.1000,
              1.1040, 1.0990, 1.0985, 1.1045, 1.1010,
              1.0970, 1.0975, 1.1005, 1.1000, 1.1010,
              1.1050, 1.0985, 1.0990, 1.1070, 1.1040]
}

df = pd.DataFrame(data)

# ---- Step 2: Create Target (Y) ----
df['Target'] = (df['Close'] > df['Open']).astype(int)
# 1 = Bullish, 0 = Bearish

# ---- Step 3: Create Features (X) ----
df['Body']        = df['Close'] - df['Open']
df['Upper_Wick']  = df['High'] - df[['Open','Close']].max(axis=1)
df['Lower_Wick']  = df[['Open','Close']].min(axis=1) - df['Low']
df['Range']       = df['High'] - df['Low']
df['Body_Ratio']  = df['Body'] / df['Range']
df['Prev_Bullish']= (df['Close'].shift(1) > df['Open'].shift(1)).astype(int)
df['Gap']         = df['Open'] - df['Close'].shift(1)
df['High_gt_Open']= (df['High'] > df['Open']).astype(int)

# Remove first row (NaN from shift)
df.dropna(inplace=True)

# ---- Step 4: Prepare X and Y ----
features = ['Body', 'Upper_Wick', 'Lower_Wick',
            'Range', 'Body_Ratio', 'Prev_Bullish',
            'Gap', 'High_gt_Open']

X = df[features]
y = df['Target']

print(f"Total candles: {len(df)}")
print(f"Bullish: {y.sum()} | Bearish: {(y==0).sum()}")
print()

# ---- Step 5: Split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False)
# shuffle=False → time series mein order maintain karo!

# ---- Step 6: Train Decision Tree ----
dt_model = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

# ---- Step 7: Train Random Forest ----
rf_model = RandomForestClassifier(n_estimators=100,
                                   max_depth=3,
                                   random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# ---- Step 8: Evaluate Both ----
print("=== Decision Tree Results ===")
print(f"Accuracy:  {accuracy_score(y_test, dt_pred):.2f}")
print(f"Precision: {precision_score(y_test, dt_pred, zero_division=0):.2f}")
print(f"Recall:    {recall_score(y_test, dt_pred, zero_division=0):.2f}")
print(f"F1 Score:  {f1_score(y_test, dt_pred, zero_division=0):.2f}")

print()
print("=== Random Forest Results ===")
print(f"Accuracy:  {accuracy_score(y_test, rf_pred):.2f}")
print(f"Precision: {precision_score(y_test, rf_pred, zero_division=0):.2f}")
print(f"Recall:    {recall_score(y_test, rf_pred, zero_division=0):.2f}")
print(f"F1 Score:  {f1_score(y_test, rf_pred, zero_division=0):.2f}")

print()
print("=== Feature Importance (Random Forest) ===")
for feat, imp in zip(features, rf_model.feature_importances_):
    print(f"{feat:15} → {imp:.3f}")

# ---- Step 9: Predict Next Candle ----
print()
print("=== Predict Next Candle ===")
last_candle = X.iloc[[-1]]
prediction = rf_model.predict(last_candle)
probability = rf_model.predict_proba(last_candle)

print(f"Prediction: {'BULLISH 📈' if prediction[0]==1 else 'BEARISH 📉'}")
print(f"Confidence: Bullish={probability[0][1]:.0%} Bearish={probability[0][0]:.0%}")