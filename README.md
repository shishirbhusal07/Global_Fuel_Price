# Global Fuel Price Analysis (1970-2026)

This project analyzes monthly global crude oil prices from 1970 through 2026.
It includes data exploration, STL decomposition, forecasting models, anomaly detection,
and report generation. The pipeline progresses through versions:

- `fuel_price_analysis_v2.py` - cleaned pipeline with SARIMA + anomaly detection + event plots
- `fuel_price_analysis_v3.py` - model comparison: SARIMA, Prophet, LSTM
- `fuel_price_analysis_v3.ipynb` - notebook cells for step-by-step execution
- `fuel_price_report.tex` / `fuel_price_report.pdf` - final documented report

## Prerequisites
- Python 3.8+
- Virtual environment in project root (`.venv`)

## Setup
```bash
cd /Users/shishir.bh/Library/CloudStorage/OneDrive-UniversityofGeorgia/mpicc/Global_Fuel_Price
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn prophet tensorflow jupyterlab
```

## Run v3 model comparison script
```bash
source .venv/bin/activate
python fuel_price_analysis_v3.py
```

### Expected artifacts
- `plots/sarima_compare_v3.png`
- `plots/prophet_forecast_v3.png`
- `plots/lstm_forecast_v3.png`
- `plots/anomaly_detection_v2.png`
- `plots/time_series_events_v2.png`
- `plots/stl_decomposition_v2.png`
- printed metrics (MAE/RMSE for each model) in terminal

## Run notebook version
```bash
source .venv/bin/activate
jupyter lab fuel_price_analysis_v3.ipynb
```

### Reporting
Regenerate PDF report from LaTeX (if updated manually):
```bash
cd /Users/shishir.bh/Library/CloudStorage/OneDrive-UniversityofGeorgia/mpicc/Global_Fuel_Price
pdflatex -interaction=nonstopmode fuel_price_report.tex
```

## Notes
- If `prophet` is missing or fails dependency installation, run SARIMA/LSTM only.
- For production, integrate data source updates and retraining schedule via cron/GitHub Actions.
