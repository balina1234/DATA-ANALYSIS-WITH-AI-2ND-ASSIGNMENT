# DATA-ANALYSIS-WITH-AI-2ND-ASSIGNMENT
DATA ANALYSIS WITH AI (ELECTRICITY DEMAND FORECAST)

# Household Electricity Demand Forecasting

Module 7PAM2032 - Assignment 2: Time Series Coding Case Study. Author: Mounika Balina.

24-hour-ahead forecasts of hourly household electricity demand with benchmark, SARIMA/SARIMAX,
LightGBM and Chronos-2 models.

## Data

[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption):
one household in Sceaux (France), one-minute readings, Dec 2006 - Nov 2010.
The notebook downloads it automatically.

## How to run

**Option 1 - notebook (Colab):** open `forecasting_assignment.ipynb` in Google Colab and
choose *Runtime -> Run all*. The notebook shows every step with its output.

**Option 2 - pipeline script:** runs the same code end to end and saves all outputs.

```bash
git clone <repo-url>
cd <repo-folder>
pip install -r requirements.txt
python run_pipeline.py                # uses the cached SARIMA grid search if present
python run_pipeline.py --rerun-grid   # repeats the 147-model grid search (about 1 hour)
```

The SARIMA grid search is slow, so its results are cached in
`tables/p4_sarima_grid_search.csv` and `tables/p4_sarima_grid_search_seconds.txt` (in the notebook, set `RERUN_GRID = True` in Step 17 to
repeat it). A GPU makes the Chronos-2 step faster but is not required.

## Forecasting problem

|Item|Choice|
|-|-|
|Target|hourly mean `Global_active_power` (kW)|
|Horizon|24 hours|
|Test period|last 14 days, rolling origin at 00:00 each day|
|Metrics|MAE, RMSE, MAPE, sMAPE, MASE, 95% interval coverage and width|

## Notebook structure

|Part|Content|
|-|-|
|1|Data preparation, EDA, decomposition, stationarity tests|
|2|Problem definition|
|3|Benchmarks (mean, naive, seasonal naive daily/weekly, drift)|
|4|SARIMA with AIC grid search and residual diagnostics|
|5|SARIMAX with measured variables and calendar features|
|6|LightGBM with feature-group ablation|
|7|Chronos-2 foundation model|
|8|Evaluation of all models|
|9|Evidence for the assignment questions|
|10-11|Exported outputs and repository files|

## Outputs

* `figures/` - all figures produced by the notebook, including those used in the report
* `tables/` - all tables and numbers used in the report

## Repository layout

```
forecasting_assignment.ipynb
run_pipeline.py
requirements.txt
README.md
figures/
tables/
```
