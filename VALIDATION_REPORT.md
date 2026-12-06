# Validation report – corrected demand forecasting package

## Checks completed
- `notebooks/03_Demand_Forecasting.ipynb` executed from top to bottom without a cell error using the included dataset.
- Dataset shape verified: 109,593 rows × 26 columns.
- Daily aggregation verified: 498 days and 109,593 total appointment rows.
- Daily and monthly reconciliation differences are zero.
- Exact duplicate rows are audited and retained because no unique appointment ID is present.
- Four expanding-window chronological validation folds were used for model selection.
- Final 20% chronological test period was kept separate from model selection.
- Linear Regression, Random Forest, and Gradient Boosting were compared.
- Previous-day and previous-week baselines were included.
- Model, 10-column feature list, comparison CSV, and metadata JSON were saved and reloaded.
- A 14-day recursive forecasting smoke test completed.
- `app.py` passes Python compilation after its duplicate-row aggregation rule was aligned with notebook 03.
- Forecasting feature columns match the existing Streamlit feature builder.

## Actual performance
The selected Random Forest does not meet the project brief's targets:
- MAPE: 3,410.293% (target < 20%)
- R²: 0.229 (target > 0.65)

The previous-day baseline outperforms Random Forest on MAE and WAPE in the final test. See `DEMAND_FORECASTING_CORRECTION_REPORT.md` and the notebook for full results.

## Important data limitation
The daily appointment count falls from 1,512 on 2021-04-02 to 1 on 2021-04-03. The mean daily count falls from 333.52 (2021-03-01 to 2021-04-02) to 3.62 (2021-04-03 to 2021-05-12). The notebook preserves these source observations and documents the issue. The dataset provider should confirm whether this represents a true operational change or incomplete extraction.

## Not claimed
- The GUVI/HCL forecasting accuracy targets are not claimed as achieved.
- The Streamlit app was syntax-checked but not launched in an interactive browser in this validation pass.


## Streamlit interpretation safeguard
- Added a visible warning on the Demand Forecasting page for the abrupt
  2021-04-03 source-data volume change.
- The app explains that future forecasts reflect the latest low-volume regime,
  not the full-period average.
- The 7-day forecast of about 45 appointments is consistent with the recent
  observed counts, but must not be treated as reliable staffing guidance until
  the data discontinuity is confirmed with the data provider.
