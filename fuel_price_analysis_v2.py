import os
import pandas as pd
import numpy as np
from datetime import datetime

import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error


def load_data(path='fuel_prices_1970_2026.csv'):
    df = pd.read_csv(path, parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    df['Crude_Oil_Price'] = pd.to_numeric(df['Crude_Oil_Price'], errors='coerce')
    df = df.set_index('Date').asfreq('MS')
    return df


def summary_stats(df):
    stats = df['Crude_Oil_Price'].describe().to_frame().T
    stats['skew'] = df['Crude_Oil_Price'].skew()
    stats['kurtosis'] = df['Crude_Oil_Price'].kurtosis()
    print(stats.T)
    return stats


def stl_decomposition(df, out_dir='plots'):
    os.makedirs(out_dir, exist_ok=True)
    stl = STL(df['Crude_Oil_Price'].interpolate(), period=12, robust=True)
    res = stl.fit()
    fig = res.plot()
    fig.set_size_inches(14, 9)
    plt.suptitle('STL Decomposition')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'stl_decomposition_v2.png'))
    plt.close(fig)
    return res


def sarima_forecast(df, forecast_steps=36, out_dir='plots'):
    train_end = '2020-12-01'
    train = df.loc[:train_end, 'Crude_Oil_Price'].interpolate()
    test = df.loc['2021-01-01':, 'Crude_Oil_Price'].interpolate()

    model = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12), trend='n', enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)

    if len(test) > 0:
        pred = fit.get_forecast(steps=len(test)).predicted_mean
        mae = mean_absolute_error(test, pred)
        rmse = np.sqrt(mean_squared_error(test, pred))
        print(f"SARIMA test MAE={mae:.4f}, RMSE={rmse:.4f}")
    else:
        pred = fit.get_forecast(steps=forecast_steps).predicted_mean
        mae = rmse = None

    forecast = fit.get_forecast(steps=forecast_steps)
    fmean = forecast.predicted_mean
    fci = forecast.conf_int()

    plt.figure(figsize=(14, 6))
    plt.plot(train.index, train, label='Train')
    if len(test) > 0:
        plt.plot(test.index, test, label='Test', color='orange')
    plt.plot(fmean.index, fmean, label='Forecast', color='turquoise')
    plt.fill_between(fci.index, fci.iloc[:, 0], fci.iloc[:, 1], color='cyan', alpha=0.3)
    plt.legend()
    plt.title('SARIMA Forecast')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'sarima_forecast_v2.png'))
    plt.close()

    return fit, mae, rmse, fmean, fci


def detect_anomalies(df, contamination=0.04, out_dir='plots'):
    df_clean = df.copy().dropna(subset=['Crude_Oil_Price'])
    model = IsolationForest(contamination=contamination, random_state=42)
    df_clean['anomaly_score'] = model.fit_predict(df_clean[['Crude_Oil_Price']])
    anomalies = df_clean[df_clean['anomaly_score'] == -1]

    plt.figure(figsize=(14, 6))
    plt.plot(df_clean.index, df_clean['Crude_Oil_Price'], label='Price', color='gray')
    plt.scatter(anomalies.index, anomalies['Crude_Oil_Price'], color='red', label='Anomaly', zorder=5)
    plt.title('Anomaly Detection via IsolationForest')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'anomaly_detection_v2.png'))
    plt.close()

    print(f"Detected {len(anomalies)} anomalies.")
    return anomalies


def plot_with_events(df, out_dir='plots'):
    events = {
        '1973-10-01': 'Oil Embargo',
        '1979-11-01': 'Iran Revolution',
        '1990-08-01': 'Gulf War',
        '2008-07-01': 'Financial Crisis',
        '2020-04-01': 'COVID-19 Crash'
    }

    plt.figure(figsize=(14, 6))
    plt.plot(df.index, df['Crude_Oil_Price'], label='Crude price')
    for dt, label in events.items():
        plt.axvline(pd.to_datetime(dt), color='red', linestyle='--', alpha=0.7)
        plt.text(pd.to_datetime(dt), df['Crude_Oil_Price'].max()*0.8, label, rotation=90, verticalalignment='center')
    plt.title('Crude Oil Price with Historic Event Annotations')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'time_series_events_v2.png'))
    plt.close()


def main():
    os.makedirs('plots', exist_ok=True)
    df = load_data()
    summary_stats(df)

    stl_res = stl_decomposition(df)
    fit, mae, rmse, fmean, fci = sarima_forecast(df)
    anomalies = detect_anomalies(df)
    plot_with_events(df)

    print('Completed pipeline. Figures in plots/')
    if mae is not None:
        print('MAE:', mae, 'RMSE:', rmse)
    print('Sample anomalies:')
    print(anomalies.head())

if __name__ == '__main__':
    main()
