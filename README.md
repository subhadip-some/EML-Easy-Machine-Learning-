# ML Model Trainer

A Flask web application for uploading CSV datasets, comparing machine-learning algorithms, tuning selected models, and exporting trained pipelines.

## Features

- CSV dataset upload and overview
- Automatic classification/regression task detection
- Classification and regression model training
- Optional grid-search hyperparameter tuning
- Model and report export
- Dataset previews and summary statistics

## Requirements

- Python 3.10 or newer
- pip

## Setup

From the project directory, create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in a browser.

Uploaded datasets are kept in memory and are cleared when the server restarts or the application page is refreshed. Exported `.joblib` models and JSON reports are written to the `exports/` directory.
