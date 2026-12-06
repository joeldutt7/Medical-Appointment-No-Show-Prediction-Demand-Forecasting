# Demand Forecasting Correction Report

## What was corrected
- Rebuilt `notebooks/03_Demand_Forecasting.ipynb` with a clear, reproducible workflow.
- Aggregated all valid dated rows from the original CSV (109,593 rows) into 498 daily totals.
- Verified daily and monthly totals reconcile exactly to the source data.
- Retained the 36 exact duplicate rows. The supplied 26-column dataset has no appointment ID, so exact equality across features cannot prove that two appointment rows are the same appointment.
- Added a source-data shift investigation and weekday/monthly analysis.
- Kept the 10 forecasting features used by the existing Streamlit app, so the feature schema remains compatible.
- Added expanding-window chronological validation, a final chronological holdout test, three regression algorithms, and previous-day/previous-week baselines.
- Saved the selected model, feature list, model comparison CSV, and JSON metadata.
- Added a 14-day recursive forecast smoke test.
- Updated `app.py` so its daily aggregation also retains all valid dated rows, matching notebook 03.

## Dataset audit
- Shape: 109,593 rows × 26 columns.
- Date range: 2020-01-01 through 2021-05-12.
- Calendar days: 498; no missing calendar dates.
- Invalid/missing appointment dates: 0.
- Exact duplicate feature rows: 36; retained.
- Aggregated total: 109,593 appointments; reconciliation difference: 0.

## Major data-quality finding
The time series changes abruptly:
- 2021-04-02: 1,512 appointments.
- 2021-04-03: 1 appointment.
- Mean daily appointments from 2021-03-01 to 2021-04-02: 333.52.
- Mean daily appointments from 2021-04-03 to 2021-05-12: 3.62.

This could reflect a real operational change, a partial data extraction, or a source-system issue. The notebook does not assume which explanation is correct. The data provider should confirm this before the model is used operationally.

## Model-selection and final test results
The selected algorithm is Random Forest, selected using the lowest mean MAE across four expanding-window validation folds.

Final chronological test (rolling one-day-ahead evaluation):

| Model | MAE | RMSE | MAPE | WAPE | R² |
|---|---:|---:|---:|---:|---:|
| Previous-day baseline | 140.227 | 277.481 | 2163.372% | 70.899% | 0.044 |
| Random Forest | 163.201 | 249.323 | 3410.293% | 82.515% | 0.229 |
| Previous-week baseline | 179.340 | 342.038 | 3841.963% | 90.675% | -0.452 |

The previous-day baseline has lower MAE and WAPE on the final test period. Random Forest has lower RMSE and higher R² than the baselines shown. The selected model does **not** meet the GUVI/HCL regression targets in the project brief (MAPE < 20%, R² > 0.65).

MAPE is extremely high in part because the final test period contains many days with only 1–11 appointments. The low-volume period is retained rather than excluded to make the metrics look better.

## Streamlit compatibility
The forecasting feature columns are:
`year, month, day, day_of_week_num, is_weekend, lag_1, lag_7, lag_14, rolling_mean_7, rolling_mean_14`

These match the app's `build_forecast_features()` helper. The app's data aggregation was also changed to stop dropping exact duplicate rows, so training and inference use the same record-counting rule.

## How to run
1. Keep the project folder structure intact.
2. Open `notebooks/03_Demand_Forecasting.ipynb` in VS Code.
3. Ensure the CSV is at `data/Medical_appointment_data.csv`.
4. Select the project's Python environment and run all cells from top to bottom.
5. The notebook saves forecasting artifacts in the root `models/` folder.
6. Run the app from the project root with `streamlit run app.py`.

## Important limitation
This correction improves methodology, reproducibility, data reconciliation, and app consistency. It does not claim that the GUVI/HCL accuracy targets have been achieved. Confirm the abrupt April/May 2021 volume change with the source provider and obtain reliable additional observations before making operational staffing decisions.


## Interpretation of the Streamlit forecast shown in the review screenshots

The 7-day forecast shown by the app (approximately 45 appointments in total,
or 6.4 per day) is consistent with the latest source-data regime, where the
last recorded daily count is 1 and the mean from 2021-04-03 through 2021-05-12
is 3.62. It is not comparable to the full-period mean of 220.1 because the
source series has a major discontinuity. The app now displays this warning
before forecast generation.

The selected Random Forest was selected using the lowest mean validation MAE,
not by inspecting the final test period. On the final test, the previous-day
baseline has lower MAE and WAPE, while Random Forest has lower RMSE and higher
R² than the two baselines. This trade-off is shown transparently; the model is
not described as best on every metric.
