# ============================================================
# FOREX PREDICTOR V3 — FULL POWER
# H4 + Day of Week + Session + XGBoost + All Indicators
# ============================================================

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix)
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# HELPER FUNCTIONS — INDICATORS
# ============================================================

def calc_rsi(close, period=14):
    delta    = close.diff()
    gain     = delta.where(delta > 0, 0)
    loss     = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs       = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def calc_macd(close, fast=12, slow=26, signal=9):
    ema_fast   = close.ewm(span=fast, adjust=False).mean()
    ema_slow   = close.ewm(span=slow, adjust=False).mean()
    macd       = ema_fast - ema_slow
    macd_sig   = macd.ewm(span=signal, adjust=False).mean()
    macd_hist  = macd - macd_sig
    return macd, macd_sig, macd_hist

def calc_adx(high, low, close, period=14):
    high_diff  = high.diff()
    low_diff   = -low.diff()
    dm_plus    = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
    dm_minus   = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
    tr         = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low  - close.shift(1))
    ], axis=1).max(axis=1)
    atr        = tr.rolling(period).mean()
    di_plus    = 100 * (dm_plus.rolling(period).mean() / atr)
    di_minus   = 100 * (dm_minus.rolling(period).mean() / atr)
    dx         = 100 * abs(di_plus - di_minus) / (di_plus + di_minus)
    adx        = dx.rolling(period).mean()
    return adx, di_plus, di_minus, atr

def add_all_indicators(df, prefix=''):
    # RSI
    df[f'{prefix}RSI']           = calc_rsi(df['Close'], 14)
    df[f'{prefix}RSI_Prev']      = df[f'{prefix}RSI'].shift(1)
    df[f'{prefix}RSI_Oversold']  = (df[f'{prefix}RSI'] < 30).astype(int)
    df[f'{prefix}RSI_Overbought']= (df[f'{prefix}RSI'] > 70).astype(int)

    # MACD
    macd, sig, hist              = calc_macd(df['Close'])
    df[f'{prefix}MACD']          = macd
    df[f'{prefix}MACD_Sig']      = sig
    df[f'{prefix}MACD_Hist']     = hist
    df[f'{prefix}MACD_Above_Zero']= (macd > 0).astype(int)
    df[f'{prefix}MACD_Hist_Rise'] = (hist > hist.shift(1)).astype(int)
    df[f'{prefix}MACD_Bull_Cross']= ((macd > sig) & (macd.shift(1) <= sig.shift(1))).astype(int)

    # ADX
    adx, di_plus, di_minus, atr  = calc_adx(df['High'], df['Low'], df['Close'])
    df[f'{prefix}ADX']           = adx
    df[f'{prefix}DI_Plus']       = di_plus
    df[f'{prefix}DI_Minus']      = di_minus
    df[f'{prefix}ATR']           = atr
    df[f'{prefix}ADX_Strong']    = (adx > 25).astype(int)
    df[f'{prefix}DI_Bull']       = (di_plus > di_minus).astype(int)
    df[f'{prefix}ADX_Rising']    = (adx > adx.shift(1)).astype(int)

    # EMAs
    df[f'{prefix}EMA20']         = df['Close'].ewm(span=20).mean()
    df[f'{prefix}EMA50']         = df['Close'].ewm(span=50).mean()
    df[f'{prefix}Above_EMA20']   = (df['Close'] > df[f'{prefix}EMA20']).astype(int)
    df[f'{prefix}Above_EMA50']   = (df['Close'] > df[f'{prefix}EMA50']).astype(int)

    # Bollinger Bands
    bb_mid                       = df['Close'].rolling(20).mean()
    bb_std                       = df['Close'].rolling(20).std()
    df[f'{prefix}BB_Width']      = (4 * bb_std) / bb_mid
    df[f'{prefix}Near_BB_Upper'] = (df['Close'] > bb_mid + 1.8*bb_std).astype(int)
    df[f'{prefix}Near_BB_Lower'] = (df['Close'] < bb_mid - 1.8*bb_std).astype(int)

    return df

# ============================================================
# STEP 1: MT5 SE DATA LENA — DAILY + H4
# ============================================================
print("=" * 55)
print("STEP 1: MT5 Se Data Load Ho Raha Hai...")
print("=" * 55)

if not mt5.initialize():
    print("MT5 initialize nahi hua! MT5 open karo.")
    quit()

# Daily data
rates_d1 = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_D1, 0, 2000)

# H4 data (Daily ke liye H4 context chahiye)
rates_h4 = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_H4, 0, 10000)

mt5.shutdown()

# Daily DataFrame
df = pd.DataFrame(rates_d1)
df.rename(columns={'open':'Open','high':'High','low':'Low','close':'Close'}, inplace=True)
df['Time'] = pd.to_datetime(df['time'], unit='s')
df.set_index('Time', inplace=True)

# H4 DataFrame
h4 = pd.DataFrame(rates_h4)
h4.rename(columns={'open':'Open','high':'High','low':'Low','close':'Close'}, inplace=True)
h4['Time'] = pd.to_datetime(h4['time'], unit='s')
h4.set_index('Time', inplace=True)

print(f"Daily candles: {len(df)}")
print(f"H4 candles:    {len(h4)}")
print(f"Daily from: {df.index[0].date()} To: {df.index[-1].date()}")

# ============================================================
# STEP 2: TARGET
# ============================================================
df['Target'] = (df['Close'].shift(-1) > df['Open'].shift(-1)).astype(int)

print(f"\nBullish targets: {df['Target'].sum()}")
print(f"Bearish targets: {(df['Target']==0).sum()}")

# ============================================================
# STEP 3: DAILY INDICATORS
# ============================================================
print("\n" + "=" * 55)
print("STEP 3: Daily Indicators...")
print("=" * 55)

df = add_all_indicators(df, prefix='D1_')

# Daily candle features (previous candle)
df['Prev_Body']        = df['Close'].shift(1) - df['Open'].shift(1)
df['Prev_Range']       = df['High'].shift(1) - df['Low'].shift(1)
df['Prev_Upper_Wick']  = df['High'].shift(1) - df[['Open','Close']].shift(1).max(axis=1)
df['Prev_Lower_Wick']  = df[['Open','Close']].shift(1).min(axis=1) - df['Low'].shift(1)
df['Prev_Body_Ratio']  = df['Prev_Body'] / (df['Prev_Range'] + 1e-10)
df['Prev_Bullish']     = (df['Close'].shift(1) > df['Open'].shift(1)).astype(int)
df['Gap']              = df['Open'] - df['Close'].shift(1)
df['2_Prev_Bull']      = ((df['Close'].shift(1) > df['Open'].shift(1)) &
                          (df['Close'].shift(2) > df['Open'].shift(2))).astype(int)
df['2_Prev_Bear']      = ((df['Close'].shift(1) < df['Open'].shift(1)) &
                          (df['Close'].shift(2) < df['Open'].shift(2))).astype(int)
df['Prev_Doji']        = (abs(df['Prev_Body']) < df['Prev_Range'] * 0.1).astype(int)
df['Prev_Hammer']      = (df['Prev_Lower_Wick'] > abs(df['Prev_Body']) * 2).astype(int)

print("Daily indicators done ✅")

# ============================================================
# STEP 4: H4 INDICATORS — Resample to Daily
# ============================================================
print("\n" + "=" * 55)
print("STEP 4: H4 Indicators (Daily pe merge)...")
print("=" * 55)

# H4 indicators calculate karo
h4 = add_all_indicators(h4, prefix='H4_')

# H4 ko daily pe resample karo — har din ka LAST H4 value lo
h4_daily = h4.resample('D').last()
h4_daily.index = h4_daily.index.tz_localize(None)

# Sirf H4 features lo jo useful hain
h4_features = [
    'H4_RSI', 'H4_RSI_Oversold', 'H4_RSI_Overbought',
    'H4_MACD', 'H4_MACD_Hist', 'H4_MACD_Above_Zero',
    'H4_MACD_Hist_Rise', 'H4_ADX', 'H4_ADX_Strong',
    'H4_DI_Bull', 'H4_BB_Width', 'H4_Above_EMA20',
    'H4_Above_EMA50'
]

# Daily df ke saath merge karo
df.index = df.index.tz_localize(None)
df = df.join(h4_daily[h4_features], how='left')

# Forward fill karo (weekend gaps ke liye)
df[h4_features] = df[h4_features].ffill()

print("H4 indicators merged ✅")

# ============================================================
# STEP 5: DAY OF WEEK FEATURES
# ============================================================
print("\n" + "=" * 55)
print("STEP 5: Day of Week Features...")
print("=" * 55)

# Har din market alag behave karta hai!
df['DayOfWeek']   = df.index.dayofweek
# 0=Monday, 1=Tuesday, 2=Wednesday, 3=Thursday, 4=Friday

# One-hot encoding
df['Is_Monday']   = (df['DayOfWeek'] == 0).astype(int)
df['Is_Tuesday']  = (df['DayOfWeek'] == 1).astype(int)
df['Is_Wednesday']= (df['DayOfWeek'] == 2).astype(int)
df['Is_Thursday'] = (df['DayOfWeek'] == 3).astype(int)
df['Is_Friday']   = (df['DayOfWeek'] == 4).astype(int)

# Month features
df['Month']       = df.index.month
df['Is_Jan']      = (df['Month'] == 1).astype(int)
df['Is_Dec']      = (df['Month'] == 12).astype(int)
df['Quarter']     = df.index.quarter

print("Day/Month features done ✅")

# ============================================================
# STEP 6: CLEAN DATA
# ============================================================
df.dropna(inplace=True)
df = df[:-1]  # last row hatao (target NaN)

print(f"\nClean data: {len(df)} candles ✅")

# ============================================================
# STEP 7: FEATURES LIST
# ============================================================
features = [
    # Daily candle features
    'Prev_Body', 'Prev_Range', 'Prev_Upper_Wick',
    'Prev_Lower_Wick', 'Prev_Body_Ratio', 'Prev_Bullish',
    'Gap', '2_Prev_Bull', '2_Prev_Bear',
    'Prev_Doji', 'Prev_Hammer',

    # Daily indicators
    'D1_RSI', 'D1_RSI_Prev', 'D1_RSI_Oversold',
    'D1_RSI_Overbought', 'D1_MACD', 'D1_MACD_Hist',
    'D1_MACD_Above_Zero', 'D1_MACD_Hist_Rise',
    'D1_MACD_Bull_Cross', 'D1_ADX', 'D1_ADX_Strong',
    'D1_DI_Plus', 'D1_DI_Minus', 'D1_DI_Bull',
    'D1_ATR', 'D1_ADX_Rising', 'D1_Above_EMA20',
    'D1_Above_EMA50', 'D1_BB_Width',
    'D1_Near_BB_Upper', 'D1_Near_BB_Lower',

    # H4 indicators
    'H4_RSI', 'H4_RSI_Oversold', 'H4_RSI_Overbought',
    'H4_MACD', 'H4_MACD_Hist', 'H4_MACD_Above_Zero',
    'H4_MACD_Hist_Rise', 'H4_ADX', 'H4_ADX_Strong',
    'H4_DI_Bull', 'H4_BB_Width', 'H4_Above_EMA20',
    'H4_Above_EMA50',

    # Day of week
    'Is_Monday', 'Is_Tuesday', 'Is_Wednesday',
    'Is_Thursday', 'Is_Friday',

    # Month/Quarter
    'Is_Jan', 'Is_Dec', 'Quarter',
]

# Sirf valid features rakho
features = [f for f in features if f in df.columns]

X = df[features]
y = df['Target']

print(f"\nTotal features: {len(features)}")

# ============================================================
# STEP 8: SCALING + SPLIT
# ============================================================
scaler  = MinMaxScaler()
X_scaled = pd.DataFrame(
    scaler.fit_transform(X),
    columns=features, index=X.index
)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, shuffle=False
)

print(f"Training: {len(X_train)} candles")
print(f"Testing:  {len(X_test)} candles")

# ============================================================
# STEP 9: MODELS TRAIN KARO
# ============================================================
print("\n" + "=" * 55)
print("STEP 9: Models Train Ho Rahe Hain...")
print("=" * 55)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=5,
    min_samples_split=15,
    min_samples_leaf=5,
    random_state=42
)
rf.fit(X_train, y_train)
print("Random Forest trained ✅")

# Gradient Boosting
gb = GradientBoostingClassifier(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    random_state=42
)
gb.fit(X_train, y_train)
print("Gradient Boosting trained ✅")

# XGBoost (try karte hain, nahi toh skip)
try:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss',
        verbosity=0
    )
    xgb.fit(X_train, y_train)
    print("XGBoost trained ✅")
    use_xgb = True
except ImportError:
    print("XGBoost nahi hai — pip install xgboost")
    print("Sirf RF + GB use karenge")
    use_xgb = False

# ============================================================
# STEP 10: EVALUATE
# ============================================================
print("\n" + "=" * 55)
print("STEP 10: Model Evaluation")
print("=" * 55)

models = {
    'Random Forest':     (rf, rf.predict(X_test)),
    'Gradient Boosting': (gb, gb.predict(X_test)),
}
if use_xgb:
    models['XGBoost'] = (xgb, xgb.predict(X_test))

best_f1    = 0
best_model = None
best_name  = None

for name, (model, pred) in models.items():
    acc  = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, zero_division=0)
    rec  = recall_score(y_test, pred, zero_division=0)
    f1   = f1_score(y_test, pred, zero_division=0)

    print(f"\n--- {name} ---")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, pred)}")
    print(f"Accuracy:  {acc:.2%}")
    print(f"Precision: {prec:.2%}")
    print(f"Recall:    {rec:.2%}")
    print(f"F1 Score:  {f1:.2%}")

    if f1 > best_f1:
        best_f1    = f1
        best_model = model
        best_name  = name

print(f"\n🏆 Best Model: {best_name} (F1={best_f1:.2%})")

# ============================================================
# STEP 11: FEATURE IMPORTANCE
# ============================================================
print("\n" + "=" * 55)
print("STEP 11: Top 15 Most Important Features")
print("=" * 55)

imp_df = pd.DataFrame({
    'Feature':    features,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False).head(15)

for _, row in imp_df.iterrows():
    bar = '█' * int(row['Importance'] * 150)
    print(f"{row['Feature']:22} {bar} {row['Importance']:.4f}")

# ============================================================
# STEP 12: NEXT CANDLE PREDICTION
# ============================================================
print("\n" + "=" * 55)
print("STEP 12: Next Candle Prediction")
print("=" * 55)

last = X_scaled.iloc[[-1]]

votes_bull = 0
votes_bear = 0
confidences = []

for name, (model, _) in models.items():
    pred = model.predict(last)[0]
    prob = model.predict_proba(last)[0]
    direction = 'BULLISH 📈' if pred==1 else 'BEARISH 📉'
    confidences.append(prob[1])
    if pred == 1:
        votes_bull += 1
    else:
        votes_bear += 1
    print(f"{name:22}: {direction} | Bull={prob[1]:.0%} Bear={prob[0]:.0%}")

avg_bull_conf = np.mean(confidences)

# Last candle info
last_row = df.iloc[-1]
print(f"\nLast candle: {df.index[-1].date()}")
print(f"O={last_row['Open']:.5f} H={last_row['High']:.5f} "
      f"L={last_row['Low']:.5f} C={last_row['Close']:.5f}")
print(f"D1 RSI={last_row['D1_RSI']:.1f} | "
      f"H4 RSI={last_row['H4_RSI']:.1f} | "
      f"ADX={last_row['D1_ADX']:.1f}")
print(f"MACD Hist={last_row['D1_MACD_Hist']:.5f} | "
      f"Above EMA20={'Yes' if last_row['D1_Above_EMA20']==1 else 'No'} | "
      f"Above EMA50={'Yes' if last_row['D1_Above_EMA50']==1 else 'No'}")

# Day of week
days = ['Monday','Tuesday','Wednesday','Thursday','Friday']
today_day = df.index[-1].dayofweek
print(f"Day: {days[today_day]}")

# Final signal
print(f"\nVotes → Bullish: {votes_bull} | Bearish: {votes_bear}")
print(f"Avg Bull Confidence: {avg_bull_conf:.0%}")

total_models = len(models)
if votes_bull == total_models:
    print("✅ STRONG BULLISH SIGNAL 📈 (sab models agree!)")
elif votes_bear == total_models:
    print("✅ STRONG BEARISH SIGNAL 📉 (sab models agree!)")
elif votes_bull > votes_bear:
    print("🟡 WEAK BULLISH SIGNAL 📈 (majority vote — careful!)")
elif votes_bear > votes_bull:
    print("🟡 WEAK BEARISH SIGNAL 📉 (majority vote — careful!)")
else:
    print("⚠️  NO SIGNAL — Models disagree, skip this candle!")

# Confidence check
if avg_bull_conf > 0.60:
    print(f"💪 HIGH CONFIDENCE: {avg_bull_conf:.0%} Bullish")
elif avg_bull_conf < 0.40:
    print(f"💪 HIGH CONFIDENCE: {1-avg_bull_conf:.0%} Bearish")
else:
    print(f"⚠️  LOW CONFIDENCE: {avg_bull_conf:.0%} — be careful!")

print("\n⚠️  DISCLAIMER:")
print("   Ye sirf ML prediction hai — 100% accurate nahi!")
print("   Real trading mein risk management zaroor lagao!")
print("   Stop loss hamesha lagao!")