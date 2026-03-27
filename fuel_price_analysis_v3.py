import os
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import STL

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False


def load_data(path='fuel_prices_1970_2026.csv'):
    df = pd.read_csv(path, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    df['Crude_Oil_Price'] = pd.to_numeric(df['Crude_Oil_Price'], errors='coerce')
    df = df.set_index('Date').asfreq('MS')
    return df


def split_data(df, split_date='2021-01-01'):
    train = df.loc[:pd.to_datetime(split_date) - pd.offsets.MonthBegin(1)].copy()
    test = df.loc[split_date:].copy()
    return train, test


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return mae, rmse


def run_sarima(train, test, out_dir='plots'):
    model = SARIMAX(train['Crude_Oil_Price'], order=(1,1,1), seasonal_order=(1,1,1,12), enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)

    pred = fit.get_forecast(steps=len(test)).predicted_mean
    mae, rmse = evaluate(test['Crude_Oil_Price'].values, pred.values)

    # plot
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(12,5))
    plt.plot(train.index, train['Crude_Oil_Price'], label='Train')
    plt.plot(test.index, test['Crude_Oil_Price'], label='Test')
    plt.plot(test.index, pred, label='SARIMA')
    plt.title('SARIMA Forecast vs Actual')
    plt.legend()
    plt.savefig(os.path.join(out_dir, 'sarima_compare_v3.png'))
    plt.close()

    return {'model': 'sarima', 'mae': mae, 'rmse': rmse}


def run_prophet(train, test, out_dir='plots'):
    if not PROPHET_AVAILABLE:
        print('Prophet not available');
        return None

    train_prophet = train.reset_index().rename(columns={'Date':'ds', 'Crude_Oil_Price':'y'})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(train_prophet)

    future = m.make_future_dataframe(periods=len(test), freq='MS')
    forecast = m.predict(future)

    pred = forecast.set_index('ds')['yhat'].loc[test.index]
    mae, rmse = evaluate(test['Crude_Oil_Price'].values, pred.values)

    os.makedirs(out_dir, exist_ok=True)
    fig = m.plot(forecast)
    fig.savefig(os.path.join(out_dir, 'prophet_forecast_v3.png'))
    plt.close(fig)

    return {'model': 'prophet', 'mae': mae, 'rmse': rmse}


def create_sequences(series, window=12):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i+window])
        y.append(series[i+window])
    return np.array(X), np.array(y)


def run_lstm(train, test, out_dir='plots'):
    if not TENSORFLOW_AVAILABLE:
        print('TensorFlow not available');
        return None

    scaler = MinMaxScaler()
    values = pd.concat([train['Crude_Oil_Price'], test['Crude_Oil_Price']]).values.reshape(-1,1)
    scaled = scaler.fit_transform(values)

    window = 12
    series_len = len(train) + len(test)
    X, y = create_sequences(scaled[:series_len], window)

    train_size = len(train) - window
    # Limit test set to same length as actual test set
    test_length = len(test)
    X_train, y_train = X[:train_size], y[:train_size]
    X_test, y_test = X[train_size:train_size + test_length], y[train_size:train_size + test_length]

    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    model = Sequential()
    model.add(tf.keras.Input(shape=(window,1)))
    model.add(LSTM(64, activation='tanh'))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)

    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred = scaler.inverse_transform(y_pred_scaled).flatten()
    actual = scaler.inverse_transform(y_test.reshape(-1,1)).flatten()

    mae, rmse = evaluate(actual, y_pred)

    # plot
    os.makedirs(out_dir, exist_ok=True)
    idx = test.index
    plt.figure(figsize=(12,5))
    plt.plot(test.index, test['Crude_Oil_Price'], label='Test Full', alpha=0.5)
    plt.plot(idx, y_pred, label='LSTM Predictions')
    plt.title('LSTM Forecast vs Actual')
    plt.legend()
    plt.savefig(os.path.join(out_dir, 'lstm_forecast_v3.png'))
    plt.close()

    return {'model': 'lstm', 'mae': mae, 'rmse': rmse}


def main():
    df = load_data()
    train, test = split_data(df)

    print('Train range:', train.index.min(), 'to', train.index.max())
    print('Test range:', test.index.min(), 'to', test.index.max())

    results = []
    results.append(run_sarima(train, test))
    p_res = run_prophet(train, test)
    if p_res:
        results.append(p_res)

    l_res = run_lstm(train, test)
    if l_res:
        results.append(l_res)

    print('Model comparison:')
    print(pd.DataFrame(results))

if __name__ == '__main__':
    main()
