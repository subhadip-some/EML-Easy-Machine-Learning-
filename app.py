import io
import json
import os
import uuid
from pathlib import Path

import joblib
import matplotlib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask,jsonify,render_template,request,send_file
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.model_selection import(
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
)

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC,SVR
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor




BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR/"exports"
MODEL_DIR.mkdir(exist_ok=True)

DATASETS = {}

# Uploaded datasets are session/workflow data, not application files.
# Remove CSVs left by older versions when the server starts.
legacy_upload_dir = BASE_DIR/"uploads"
if legacy_upload_dir.exists():
    for legacy_csv in legacy_upload_dir.glob("*.csv"):
        legacy_csv.unlink(missing_ok=True)

def infer_task(df,target):
    series = df[target]
    if pd.api.types.is_numeric_dtype(series):
        if series.nunique() <= 20:
            return "classification"
        return "regression"
    return "classification"

def error_response(message,status = 404):
    return jsonify({"error":message}),status

def get_dataset(dataset_id):
    return DATASETS.get(dataset_id)

def save_dataset(df):
    dataset_id = uuid.uuid4().hex
    DATASETS[dataset_id] = df.copy()
    return dataset_id

def dataset_overview(df):
    return{
        "rows":len(df),
        "columns":len(df.columns),
        "column_names":df.columns.tolist(),
        "dtypes":{column:str(dtype)for column,dtype in df.dtypes.items()},
        "unique_counts":{column : int(df[column].nunique(dropna = True)) for column in df.columns},
        "missing":df.isnull().sum().to_dict(),
        "preview":df.head(10).to_dict(orient="records"),
        "numeric_summary":df.describe(include=[np.number]).round(4).to_dict(),
    }
    

app = Flask(
    __name__,
    template_folder=str(BASE_DIR/"template"),
    static_folder = str(BASE_DIR/"static"),
)
app.config["MAX_CONTENT_LENGTH"] = 16*1024*1024

@app.route("/")
def index():
    DATASETS.clear()
    return render_template("index.html")

@app.route("/api/upload", methods=["POST"])
def upload():
    file = request.files.get("dataset")
    filename = file.filename
    extension = filename.rsplit(".",1)[-1].lower()
    supported_extensions = ["csv","xlsx","xls","json","parquet","tsv","txt"]

    if extension not in supported_extensions:
        return error_response("Unsupported file format")

    try:
        raw = file.stream.read()
        file_buffer = io.BytesIO(raw)
        if extension == "csv":
            encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
            df = None

            for encoding in encodings:
                try:
                    df = pd.read_csv(file_buffer,encoding = encoding)
                    break
                except UnicodeDecodeError:
                    continue
            
        elif extension == "xlsx" or extension == "xls":
            df = pd.read_excel(file_buffer)
        elif extension == "json":
            df = pd.read_json(file_buffer)
        elif extension == "parquet":
            df = pd.read_parquet(file_buffer)
        elif extension == "tsv":
            df = pd.read_csv(file_buffer, sep="\t")
        elif extension == "txt":
            df = pd.read_csv(file_buffer, sep=None, engine="python") 
    except(
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeDecodeError,
        ValueError,
        ImportError,
        OSError
    ) as e:
        return error_response(f"Could not read this file:{e}")
    except Exception as exc:
        return jsonify({"error": f"Could not read dataset: {exc}"}), 400
    if df.empty:
        return jsonify({"error": "The uploaded dataset is empty."}), 400
    if len(df.columns) != len(set(df.columns)):
        return jsonify({"error": "Column names must be unique."}), 400

    dataset_id = save_dataset(df)
    return jsonify({"dataset_id": dataset_id, "overview": dataset_overview(df)})



@app.route("/api/datasets/<dataset_id>")
def overview(dataset_id):
    df = get_dataset(dataset_id)
    if df is None:
        return jsonify({"error":"Dataset not found"}),404
    return jsonify(dataset_overview(df))

@app.route("/api/train",methods=["POST"])
def train():
    payload = request.get_json(silent = True) or {}
    dataset_id = payload.get("dataset_id")
    target = payload.get("target")
    algorithms = payload.get("algorithms") or []
    test_size = float(payload.get("test_size",0.2))
    random_state = int(payload.get("random_state",42))
    tune = bool(payload.get("tune",False))

    df = get_dataset(dataset_id)
    if df is None or not isinstance(df,pd.DataFrame):
        return jsonify({"error":"Dataset not found. Upload the dataset again; uploaded datasets are cleared on refresh or when the server restarts."}),404
    if not target or target not in df.columns:
        return jsonify({"error":"Please select a valid target column."}),400

    data=df.copy()
    X = data.drop(columns=[target])
    y = df[target]
    task = infer_task(data,target)

    classification = task == "classification"
    stratify = y if classification and y.nunique()>1 and y.value_counts().min() >= 2 else None

    try:
        X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=test_size,random_state = random_state)
    except ValueError as e:
        return jsonify({"error":f"could not create train_test_split:{e}"})

    model_options = {
        "classification": {
            "Logistic Regression": (LogisticRegression(max_iter=1000), {"classifier__C": [0.1, 1, 10]}),
            "Decision Tree": (DecisionTreeClassifier(random_state=random_state), {"classifier__max_depth": [3, 5, None]}),
            "Random Forest": (RandomForestClassifier(random_state=random_state), {"classifier__n_estimators": [50, 100]}),
            "KNN": (KNeighborsClassifier(), {"classifier__n_neighbors": [3, 5, 7]}),
            "SVM": (SVC(), {"classifier__C": [0.1, 1, 10]}),
        },
        "regression": {
            "Linear Regression": (LinearRegression(), {}),
            "Ridge": (Ridge(), {"classifier__alpha": [0.1, 1, 10]}),
            "Decision Tree": (DecisionTreeRegressor(random_state=random_state), {"classifier__max_depth": [3, 5, None]}),
            "Random Forest": (RandomForestRegressor(random_state=random_state), {"classifier__n_estimators": [50, 100]}),
            "KNN": (KNeighborsRegressor(), {"classifier__n_neighbors": [3, 5, 7]}),
            "SVR": (SVR(), {"classifier__C": [0.1, 1, 10]}),
        },
    }

    results = []
    for name in algorithms:
        if name not in model_options[task]:
            continue
        estimator,parameters = model_options[task][name]
        pipeline = Pipeline([("classifier",estimator)])
        print(f"{name}: training completed")

        try:
            if tune and parameters:
                model = GridSearchCV(pipeline,parameters,cv=min(3,len(X_train)),n_jobs = -1)
                model.fit(X_train,y_train)
                best_parameters = model.best_params_
            else:
                model = pipeline
                model.fit(X_train,y_train)
                best_parameters = None
            predictions = model.predict(X_test)
            if classification:
                metrics = {
                    "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
                    "precision": round(float(precision_score(y_test, predictions, average="weighted", zero_division=0)), 4),
                    "recall": round(float(recall_score(y_test, predictions, average="weighted", zero_division=0)), 4),
                    "f1": round(float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 4),
                }
            else :
                mse = mean_squared_error(y_test, predictions)
                metrics = {
                    "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
                    "mse": round(float(mse), 4),
                    "rmse": round(float(np.sqrt(mse)), 4),
                    "r2": round(float(r2_score(y_test, predictions)), 4),
                }
            results.append({
                "name":name,
                "metrics":metrics,
                "best_parameters":best_parameters,
                "model_type":task,
            })
        except Exception as e:
            results.append({"name":name,"error":str(e),"model_type":task})
    if not results:
        return jsonify({"error": "No valid algorithms were trained."}), 400
    return jsonify(
        {
            "task": task,
            "target": target,
            "test_size": test_size,
            "random_state": random_state,
            "tuning": tune,
            "results": results,
        }
    )

@app.route("/api/export", methods=["POST"])
def export():
    payload = request.get_json(silent = True) or {}
    dataset_id = payload.get("dataset_id")  
    target = payload.get("target")
    name = payload.get("name")
    df = get_dataset(dataset_id)

    if df is None or not target or target not in df.columns or not name:
        return jsonify({"error":"dataset,target and model name are required"})

    task = infer_task(df,target)
    X= df.drop(columns = [target])
    y = df[target]

    options = {
        "classification": {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC(),
        },
        "regression": {
            "Linear Regression": LinearRegression(),
            "Ridge": Ridge(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(random_state=42),
            "KNN": KNeighborsRegressor(),
            "SVR": SVR(),
        },
    }
    if name not in options[task]:
        return jsonify({"error":"unknown model"}),400

    pipeline = Pipeline([("classifier", options[task][name])])
    pipeline.fit(X,y)
    export_id = uuid.uuid4().hex()
    model_path = MODEL_DIR/f"{export_id}.joblib"
    joblib.dump(pipeline,model_path)

    report = {
        "name":name,
        "task":task,
        "num_of_rows":len(df),
        "target":target,
        "features":[column for column in df.columns if column != target],
        "evaluation":payload.get("metrics"),
    }

    report_path = MODEL_DIR/f"{export_id}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return jsonify({"export_id": export_id, "report": report})

@app.route("/api/export/<export_id>/<kind>")
def download_export(export_id, kind):
    if kind == "model":
        path = MODEL_DIR / f"{export_id}.joblib"
        mimetype = "application/octet-stream"
    elif kind == "report":
        path = MODEL_DIR / f"{export_id}.json"
        mimetype = "application/json"
    else:
        return jsonify({"error": "Unknown export type."}), 404
    if not path.exists():
        return jsonify({"error": "Export not found."}), 404
    filename = f"eml_{kind}_{export_id}{path.suffix}"
  
    return send_file(path, mimetype=mimetype, as_attachment=True, download_name=filename)

if __name__ == "__main__":
    app.run(debug=True)
