"""
Stock Prediction using K-Nearest Neighbors (KNN)

This project predicts stock movement (up or down) using a K-Nearest Neighbors classifier 
and predicts next-day closing prices using KNN regression. Features are derived from daily stock prices.

Libraries used:
- pandas, numpy, matplotlib
- yfinance for stock data
- scikit-learn for KNN and GridSearchCV
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn import neighbors
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsRegressor

# ===================== DATA DOWNLOAD =====================
def download_data(ticker="AAPL", start="2023-01-01", end="2025-01-01"):
    """
    Downloads historical stock data for a given ticker.
    """
    data = yf.download(ticker, start=start, end=end, auto_adjust=True)
    return data

# ===================== FEATURE ENGINEERING =====================
def feature_engineering(data):
    """
    Adds features: Open-Close difference and High-Low difference.
    Drops rows with NaN values.
    """
    data['Open - Close'] = data['Open'] - data['Close']
    data['High - Low'] = data['High'] - data['Low']
    return data.dropna()

# ===================== CLASSIFICATION DATA PREP =====================
def prepare_classification_data(data):
    """
    Prepares X (features) and Y (target) for classification task:
    Predict if next day's close is higher (1) or lower (-1) than today.
    """
    X = data[['Open - Close', 'High - Low']][:-1]
    Y = np.where(data['Close'].shift(-1) > data['Close'], 1, -1)[:-1]
    Y = Y.ravel()  # Ensure 1D
    return X, Y

# ===================== CLASSIFICATION MODEL =====================
def train_knn_classifier(X_train, Y_train, param_range=range(2,12)):
    """
    Trains KNN classifier with GridSearchCV to find best K value.
    """
    params = {'n_neighbors': list(param_range)}
    knn = neighbors.KNeighborsClassifier()
    model = GridSearchCV(knn, params, cv=5)
    model.fit(X_train, Y_train)
    return model

# ===================== REGRESSION DATA PREP =====================
def prepare_regression_data(data):
    """
    Prepares X (features) and y (target) for regression task:
    Predict next day's closing price.
    """
    X = data[['Open - Close', 'High - Low']][:-1]
    y = data['Close'].shift(-1)[:-1].to_numpy().ravel()  # Ensure 1D
    return X, y

# ===================== REGRESSION MODEL =====================
def train_knn_regressor(X_train, y_train, param_range=range(2,12)):
    """
    Trains KNN regressor with GridSearchCV to find best K value.
    """
    params = {'n_neighbors': list(param_range)}
    knn_reg = KNeighborsRegressor()
    model = GridSearchCV(knn_reg, params, cv=5)
    model.fit(X_train, y_train)
    return model

# ===================== MAIN =====================
def main():
    # Download and process data
    data = download_data()
    data = feature_engineering(data)

    # ===== CLASSIFICATION TASK =====
    X_class, Y_class = prepare_classification_data(data)
    X_train, X_test, Y_train, Y_test = train_test_split(X_class, Y_class, test_size=0.25, random_state=44)
    
    # Train classifier
    clf_model = train_knn_classifier(X_train, Y_train)
    
    # Evaluate classifier
    accuracy_train = accuracy_score(Y_train, clf_model.predict(X_train))
    accuracy_test = accuracy_score(Y_test, clf_model.predict(X_test))
    
    print("=== Classification Task ===")
    print('Best K Value:', clf_model.best_params_['n_neighbors'])
    print('Training Accuracy: %.2f' % accuracy_train)
    print('Testing Accuracy: %.2f' % accuracy_test)
    
    # Visualization of actual vs predicted
    actual_vs_predicted = pd.DataFrame({
        'Actual Class': Y_test,
        'Predicted Class': clf_model.predict(X_test)
    })
    print("\nSample Actual vs Predicted (Classification):")
    print(actual_vs_predicted.head(10))
    
    # ===== REGRESSION TASK =====
    X_reg, y_reg = prepare_regression_data(data)
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.25, random_state=44)
    
    # Train regressor
    reg_model = train_knn_regressor(X_train_reg, y_train_reg)
    
    predictions_reg = reg_model.predict(X_test_reg)
    
    # Evaluate regression
    rmse = np.sqrt(np.mean(np.power((np.array(y_test_reg) - np.array(predictions_reg)), 2)))
    
    print("\n=== Regression Task ===")
    print('Best K Value (Regression):', reg_model.best_params_['n_neighbors'])
    print('RMSE: %.2f' % rmse)
    
    # Visualization of actual vs predicted
    valid = pd.DataFrame({'Actual Close': y_test_reg, 'Predicted Close': predictions_reg})
    print("\nSample Actual vs Predicted (Regression):")
    print(valid.head(10))
    
    # Optional: scatter plot visualization
    plt.figure(figsize=(10,5))
    plt.scatter(range(len(y_test_reg)), y_test_reg, label='Actual Close', color='blue')
    plt.scatter(range(len(predictions_reg)), predictions_reg, label='Predicted Close', color='red')
    plt.title('Actual vs Predicted Closing Prices')
    plt.xlabel('Samples')
    plt.ylabel('Closing Price')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()
