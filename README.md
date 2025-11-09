# Stock Prediction using K-Nearest Neighbors (KNN)

This project demonstrates **stock price prediction** using the K-Nearest Neighbors (KNN) algorithm in Python. It includes two tasks:

1. **Classification:** Predict whether the stock price will go **up (1)** or **down (-1)** the next day.
2. **Regression:** Predict the **next day’s closing price** of the stock.

The project uses historical stock data and features derived from daily price movements.

---

## Features Used

- **Open - Close:** Difference between opening and closing price.
- **High - Low:** Difference between highest and lowest price of the day.

---

## Libraries & Tools

- [Python 3](https://www.python.org/)
- [pandas](https://pandas.pydata.org/) – data manipulation
- [numpy](https://numpy.org/) – numerical operations
- [matplotlib](https://matplotlib.org/) – data visualization
- [yfinance](https://pypi.org/project/yfinance/) – download stock data
- [scikit-learn](https://scikit-learn.org/) – machine learning (KNN, GridSearchCV, train-test split)

---

## How It Works

1. **Data Download:** Fetches historical stock data using `yfinance`.
2. **Feature Engineering:** Adds derived features (`Open - Close`, `High - Low`) to help the model detect trends.
3. **Classification Task:**
   - Predicts whether the stock price will increase or decrease.
   - Uses `KNeighborsClassifier` with `GridSearchCV` to find the best K value.
   - Reports training and testing accuracy.
4. **Regression Task:**
   - Predicts the next day’s closing price.
   - Uses `KNeighborsRegressor` with `GridSearchCV`.
   - Reports RMSE and visualizes actual vs predicted closing prices.

---