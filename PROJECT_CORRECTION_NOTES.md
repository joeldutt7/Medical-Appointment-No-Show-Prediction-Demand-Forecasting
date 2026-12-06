# Project correction notes

Changes applied to the supplied project package:

1. Updated `app.py` age-group labels and boundaries to match `02_Data_Preprocessing.ipynb` (`Child`, `Teenager`, `Young Adult`, `Adult`, `Senior`; bins are left-inclusive and right-exclusive).
2. Updated `app.py` appointment-period labels and cutoff to match the notebook (`Morning` before 12, `Afternoon` before 16, otherwise `Evening`). Missing appointment time is represented as `Unknown`.
3. Removed the appointment date picker's historical maximum-date restriction so future appointment dates can be entered. The app defaults to the later of the latest dataset date or today's date. Predictions beyond the training period are extrapolations and are flagged in the README.
4. Replaced premature candidate-model test-set evaluation and candidate confusion-matrix cells in `02_Data_Preprocessing.ipynb` with explanatory markdown. The final test evaluation remains in the final-model section after validation-based model and threshold selection.
5. Replaced the hardcoded Random Forest MAE in `03_Demand_Forecasting.ipynb` with a value calculated from the model predictions.
6. Added a note explaining why MAPE is unstable for low actual counts and documenting the observed baseline-versus-Random-Forest metric trade-offs.
7. Rewrote the README to match the actual project files, setup, run commands, model behavior and limitations.

No trained model artifacts or source dataset were intentionally changed. The model artifacts are the same supplied artifacts and should be regenerated if the notebooks are retrained.


## Additional demand-forecasting correction (2026-12-06)

8. Rebuilt `notebooks/03_Demand_Forecasting.ipynb` and executed it end-to-end against the uploaded original CSV.
9. Retained all valid dated appointment rows and reconciled daily and monthly aggregates to the source total (109,593).
10. Audited 36 exact duplicate feature rows; retained them because no unique appointment ID is present.
11. Added expanding-window time-series validation, a separate final chronological test, three regression algorithms, and previous-day/previous-week baselines.
12. Saved updated root `models/` forecasting artifacts and metadata.
13. Updated `app.py` daily demand aggregation to retain all valid dated rows, matching notebook 03 and the saved model's training target.
14. Documented the abrupt April 2021 demand-volume change and the fact that current forecasting results do not meet the GUVI/HCL MAPE and R² targets.

See `DEMAND_FORECASTING_CORRECTION_REPORT.md` for the dataset audit and measured results.

15. Added a Streamlit warning explaining the sharp April 2021 source-data
    discontinuity and the interpretation of low-volume recursive forecasts.
16. Saved the successfully executed notebook with its cell outputs in the ZIP.
