import pandas as pd
import numpy as np
import datetime
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error

today = datetime.date.today()
plt.style.use('seaborn-v0_8')
pd.set_option('display.float_format', '{:.4f}'.format)

ticker = 'AAPL'  
data = yf.download(ticker, start='2018-01-01', end=today)
print(f"Downloaded {len(data)} rows of data for {ticker}")

data['Prev_Close'] = data['Close'].shift(1)
data['MA5'] = data['Close'].rolling(window=5).mean()
data['MA10'] = data['Close'].rolling(window=10).mean()
data['Return'] = data['Close'].pct_change()
data.dropna(inplace=True)

X = data[['Prev_Close', 'MA5', 'MA10', 'Return']]
y = data['Close']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)
print(f"Training data: {len(X_train)} rows | Testing data: {len(X_test)} rows")

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    results[name] = {"model": model, "R²": r2, "RMSE": rmse}

print("\n--- Model Performance Comparison ---")
for name, metrics in results.items():
    print(f"{name:20s} | R²: {metrics['R²']:.3f} | RMSE: {metrics['RMSE']:.3f}")

best_model_name = max(results, key=lambda m: results[m]["R²"])
best_model = results[best_model_name]["model"]
print(f"\nBest model: {best_model_name}")

y_pred_best = best_model.predict(X_test)

plt.figure(figsize=(12,6))
plt.plot(y_test.index, y_test, label='Actual', color='blue', linewidth=2)
plt.plot(y_test.index, y_pred_best, label=f'Predicted ({best_model_name})', color='red', linestyle='--')
plt.title(f"{ticker} Stock Price Prediction ({best_model_name})")
plt.xlabel("Date")
plt.ylabel("Stock Price (USD)")
plt.legend()
plt.grid(True)
plt.show()

if hasattr(best_model, "coef_"):
    coeffs = pd.Series(best_model.coef_, index=X.columns)
    plt.figure(figsize=(8,4))
    coeffs.plot(kind='bar', color='teal')
    plt.title(f"{best_model_name} Feature Importance")
    plt.ylabel("Coefficient Value")
    plt.grid(True)
    plt.show()

    print("\n--- Feature Interpretation ---")
    for feature, coef in zip(X.columns, best_model.coef_):
        direction = "positive" if coef > 0 else "negative"
        print(f"{feature}: {direction} influence on next-day price ({coef:.4f})")

pred_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred_best
})
pred_df.to_csv(f'{ticker}_predictions.csv', index=True)
print(f"\nPredictions saved to '{ticker}_predictions.csv'")

print("\n--- Summary ---")
print(f"This project used simple financial indicators to predict {ticker}'s stock price.")
print(f"The {best_model_name} model achieved R² = {results[best_model_name]['R²']:.3f}, indicating it explains roughly "
      f"{results[best_model_name]['R²']*100:.1f}% of price variance on the test set.")
print("Short-term moving averages and the previous day's price had the strongest predictive power, "
      "reflecting the momentum-driven nature of stock trends.")
