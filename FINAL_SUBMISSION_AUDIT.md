# Final Submission Audit – Medical Appointment No-Show Prediction & Demand Forecasting

Audit date: 06 December 2026

## Package integrity and technical checks

- Original GUVI dataset included: 109,593 rows × 26 columns.
- Date coverage: 2020-01-01 to 2021-05-12 (498 calendar days).
- Daily aggregation reconciles exactly to all 109,593 source rows; no invalid dates.
- 36 exact duplicate feature rows are retained because the dataset has no appointment ID to prove they are duplicate appointments.
- All three classification algorithms (Logistic Regression, Decision Tree, Random Forest) are trained and compared in notebook 02.
- Classification artifacts load successfully: Logistic Regression model, fitted preprocessing pipeline, and threshold 0.45.
- Classification prediction smoke test passed: a sample row was transformed to the expected 40 input columns and 22,788 encoded features and produced a probability.
- Three forecasting algorithms (Linear Regression, Random Forest, Gradient Boosting) and previous-day/previous-week baselines are compared in notebook 03 using chronological validation.
- Forecasting artifacts load successfully; a 7-day recursive forecast smoke test passed.
- `app.py` passes Python syntax compilation.
- ZIP archive integrity test passed.

## Classification test metrics

| Metric | Result | Project target | Status |
|---|---:|---:|---|
| Accuracy | 0.6755 | — | Report actual |
| Precision (no-show) | 0.4939 | — | Report actual |
| Recall (no-show) | 0.8358 | — | Strong recall |
| F1-score (no-show) | 0.6209 | > 0.70 | Not met |
| ROC-AUC | 0.7579 | > 0.75 | Met |

The threshold of 0.45 was selected on validation data. Do not describe the model as meeting the F1 target.

## Demand forecasting test metrics

Final chronological holdout:

| Model | MAE | RMSE | MAPE | WAPE | R² |
|---|---:|---:|---:|---:|---:|
| Previous-day baseline | 140.227 | 277.481 | 2163.372% | 70.899% | 0.044 |
| Random Forest | 163.201 | 249.323 | 3410.293% | 82.515% | 0.229 |
| Previous-week baseline | 179.340 | 342.038 | 3841.963% | 90.675% | -0.452 |

Random Forest has lower RMSE and higher R² than the listed baselines, but the previous-day baseline has better MAE and WAPE on the final test. The forecasting targets (MAPE < 20%, R² > 0.65) are not met.

## Critical source-data limitation

Daily appointments fall from 1,512 on 2021-04-02 to 1 on 2021-04-03. The average daily count is 333.52 from 2021-03-01 through 2021-04-02 and 3.62 from 2021-04-03 through 2021-05-12. The app displays this warning. The data provider must confirm whether this is an actual operational change or incomplete extraction before operational use.

## Remaining submission/evaluation caveats

- `app.py` was syntax-checked and its model-loading, classification-transform, and forecast helper paths were smoke-tested. A full interactive Streamlit browser session was **not** validated in this audit environment because Streamlit is not installed here. Install `requirements.txt` and run `streamlit run app.py` on the user's machine before submission.
- The current app has Project Overview, No-Show Prediction, and Demand Forecasting pages using sidebar navigation. It forecasts overall daily demand; specialty-specific forecasting/filtering is not implemented in this package.
- No Power BI `.pbix` file or dashboard screenshots are included in this ZIP. Add the user's completed Power BI file/screenshots if the evaluator requires them.
- No GitHub repository URL is embedded. Upload the project folder to the user's GitHub repository and include the repository URL in the submission form.

## Final run command (from the folder containing app.py)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Keep the `data`, `models`, and `notebooks/models` folders in their original locations.


## Final cleanup pass (06 December 2026)

- Removed the generated `__pycache__` directory from the submission package.
- Removed unused heavyweight dependencies (`statsmodels`, `xgboost`, `lightgbm`, and `plotly`) from `requirements.txt`; retained libraries used by the notebooks and application.
- Added `.gitignore` for virtual environments, bytecode, notebook checkpoints, and local Streamlit secrets.
- Made the EDA dataset path work from either the project root or `notebooks/` working directory.
- Made the final EDA missing-value validation cell recreate the original-source audit when its variable is absent, preventing the earlier `NameError` after a kernel restart.
- Added explicit Seaborn chart colors to avoid the `Invalid RGBA argument: None` issue observed during a fresh-kernel chart smoke test.
- Verified the three notebook files are valid JSON and have no stored error outputs in the submitted package.
- Verified all five saved classification/forecasting model artifacts load in the audit runtime.
- Verified the Seaborn chart patterns used in the patched EDA cells run in the audit runtime.
- Verified `app.py` compiles and the ZIP archive passes its integrity test.

### Checks still required on the user's Windows machine

- Run all three notebooks from top to bottom using the project's installed requirements. The EDA notebook has been patched, but a complete fresh-kernel execution of all EDA cells was not completed in this audit runtime.
- Launch `streamlit run app.py` and test the full interactive interface. Streamlit is not installed in the audit runtime, so browser interaction was not verified here.
- Add the Power BI `.pbix` file or dashboard screenshots if required by the evaluator.
- Upload the final folder to GitHub and include the repository URL in the submission.
