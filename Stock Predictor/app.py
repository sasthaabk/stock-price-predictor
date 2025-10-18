import streamlit as st
import pandas as pd
import datetime
import numpy as np
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# App title
st.title("📈 Stock Price Predictor")


ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, MSFT, TSLA):", "BTC")


today = datetime.date.today()
data = yf.download(ticker, start="2020-01-01", end=today)

if data.empty:
    st.error("No data found. Please try another ticker.")
else:
    st.subheader(f"{ticker} Closing Price (2020–)")
    st.line_chart(data["Close"])

    
    data["Prev Close"] = data["Close"].shift(1)
    data.dropna(inplace=True)

    X = data[["Prev Close"]]
    y = data["Close"]

    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    
    model = LinearRegression()
    model.fit(X_train, y_train)

    
    y_pred = model.predict(X_test)

    
    y_test = y_test.values.flatten()
    y_pred = y_pred.flatten()

    
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.subheader("📊 Model Evaluation")
    st.write(f"**Mean Absolute Error (MAE):** {mae:.4f}")
    st.write(f"**R² Score:** {r2:.4f}")

     
    st.subheader("🔮 Predicted vs Actual Prices")
    df_compare = pd.DataFrame({"Actual": y_test, "Predicted": y_pred}, index=X_test.index)
    st.line_chart(df_compare)
    
    next_day_value = float(model.predict([[data["Prev Close"].iloc[-1]]]).squeeze())

    st.markdown(
        f"""
        <div style="
            background-color: #f0f0f0;
            padding: 15px 20px;
            border-radius: 10px;
            border: 1px solid #d3d3d3;
            text-align: center;
            margin-top: 20px;
            font-size: 20px;
    ">
        💡 <b>Next-Day Prediction:</b> ${next_day_value:.2f}
    </div>
    """,

    unsafe_allow_html=True
)

    # Optional: Scatter plot for regression fit
    #st.subheader("📉 Regression Fit Visualization")
    #fig, ax = plt.subplots()
    #ax.scatter(X_test, y_test, color="blue", label="Actual")
    #ax.plot(X_test, y_pred, color="red", label="Predicted")
    #ax.set_xlabel("Previous Day Close ($)")
    #ax.set_ylabel("Closing Price ($)")
    #ax.legend()
    #st.pyplot(fig)

    st.markdown(
    """
    <hr style="margin-top: 40px; margin-bottom: 10px;">
    <p style="text-align: center; color: gray; font-size: 13px;">
        Created by
        <a href="https://www.linkedin.com/in/sastha-bk-635489349/" target="_blank" style="color: gray; text-decoration: none;">
            @sasthabk
        </a>
    </p>
    """,
    unsafe_allow_html=True
    )

    


