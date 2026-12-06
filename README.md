# Medical Appointment No-Show Prediction & Demand Forecasting

GUVI / HCL project for patient no-show risk classification and overall daily appointment-demand forecasting.

## Project contents

```text
Medical_Appointment_No_Show_Prediction/
├── app.py
├── data/
│   └── Medical_appointment_data.csv
├── models/
│   ├── demand_forecasting_model.pkl
│   ├── forecasting_feature_columns.pkl
│   └── forecasting_model_comparison.csv
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Demand_Forecasting.ipynb
│   ├── models/
│   │   ├── classification_preprocessor.pkl
│   │   ├── no_show_classification_model.pkl
│   │   └── no_show_threshold.pkl
│   └── outputs/
│       └── location_quality_audit.csv
├── README.md
├── PROJECT_CORRECTION_NOTES.md
└── requirements.txt
```

## Application modules

1. **Project Overview** – dataset summary and project modules.
2. **No-Show Prediction** – accepts patient, appointment, health and environmental inputs and displays the estimated no-show probability using the saved Logistic Regression model and validation-selected threshold.
3. **Demand Forecasting** – uses historical daily appointment counts and the saved Random Forest regressor to produce recursive 7-, 14- or 30-day forecasts.

The forecasting model predicts overall daily appointment volume. It does not provide specialty-level forecasts. Forecasts are model estimates and do not display prediction intervals. The corrected model is selected by chronological validation.

## Setup in VS Code (Windows)

Open the `Medical_Appointment_No_Show_Prediction` folder in VS Code. In the integrated terminal, run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt and run `.venv\Scripts\activate.bat`, or run the environment's Python executable directly.

## Run the Streamlit application

From the project root (the folder containing `app.py`):

```powershell
streamlit run app.py
```

Keep the supplied `data`, `models`, and `notebooks/models` folders in their original locations. The application resolves artifact paths relative to `app.py`.

## Notebook execution order

1. `notebooks/01_EDA.ipynb`
2. `notebooks/02_Data_Preprocessing.ipynb`
3. `notebooks/03_Demand_Forecasting.ipynb`

Select the same Python environment used for the project dependencies. Run notebooks from top to bottom. The classification notebook reserves the test set for the final evaluation after validation-based model and threshold selection. The forecasting notebook uses four expanding-window chronological validation folds for model selection and a separate final 20% chronological test period.

## Important modeling notes and limitations

- Classification category engineering in `app.py` is aligned with the preprocessing notebook: age groups are `Child`, `Teenager`, `Young Adult`, `Adult`, and `Senior`; appointment periods are `Morning`, `Afternoon`, and `Evening`, with the afternoon period ending before hour 16.
- The application allows appointment dates beyond the historical dataset range. Such future-date predictions are extrapolations because the supplied training data is historical (2020–2021); validate with newer data before operational use.
- The saved classification threshold is 0.45 and was selected on validation data. A probability is a model estimate, not a certainty or a clinical recommendation.
- The corrected demand forecasting notebook retains all valid dated source rows. There are 36 exact duplicate feature rows, but no appointment ID is available to prove they are duplicate appointments.
- The forecasting notebook reports MAE, RMSE, MAPE, WAPE and R². MAPE can be extremely large when actual daily counts are close to zero; interpret it with the other metrics.
- The corrected final test shows the previous-day baseline has lower MAE and WAPE than Random Forest, while Random Forest has lower RMSE and higher R² than the baselines. Do not claim that the ML model is superior on every metric.
- The source series has a sharp volume change: 1,512 appointments on 2021-04-02 and 1 on 2021-04-03. Confirm whether the late-period low counts reflect a real operational change or incomplete data extraction.
- The corrected Random Forest test metrics do not meet the GUVI/HCL targets (MAPE < 20%, R² > 0.65). See `DEMAND_FORECASTING_CORRECTION_REPORT.md`.
- Forecasting is recursive: predicted counts are fed into later forecast steps. Uncertainty is not represented in the current app.

## Reproducibility and artifact note

The ZIP includes the trained model artifacts used by `app.py`. If you retrain either notebook, regenerate and replace the corresponding saved artifacts together. Do not mix a newly trained preprocessor with an older classifier, or a forecasting model with a different feature-column file.
