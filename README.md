# EML - Easy Machine Learning

**EML (Easy Machine Learning)** is a web-based machine-learning workflow built with Flask and scikit-learn. It lets users upload a CSV dataset, explore the data, train and compare models, optionally tune hyperparameters, and export trained pipelines for later use.

> **Project status:** EML is still under development. Features and interfaces may change, and some workflows may contain limitations or bugs.

## Relationship to EEDA

EML is a sequel to [EEDA](https://github.com/subhadip-some/EEDA). It builds on the idea of making machine-learning experimentation more accessible through a practical, user-friendly workflow.

## Features

- Upload CSV datasets through a browser interface
- Preview dataset rows and inspect column data types
- View summary statistics and missing-value information
- Automatically infer classification or regression tasks
- Train and compare supported classification and regression models
- Evaluate models with appropriate metrics
- Optionally run grid-search or randomized-search hyperparameter tuning
- Export trained pipelines and JSON result reports
- Keep uploaded datasets in application memory for the current server session

## Available Models

The exact options exposed in the interface may evolve. The application currently includes common scikit-learn algorithms such as:

- **Classification:** Logistic Regression, K-Nearest Neighbors, Support Vector Machine, Decision Tree, and Random Forest
- **Regression:** Linear Regression, Ridge, K-Nearest Neighbors, Support Vector Machine, Decision Tree, and Random Forest

## Technology Stack

- Python
- Flask
- pandas and NumPy
- scikit-learn
- joblib
- Matplotlib and Seaborn

## Getting Started

### Prerequisites

- Python 3.10 or newer
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/subhadip-some/EML-Easy-Machine-Learning-.git
cd EML-Easy-Machine-Learning-
```

### 2. Create and Activate a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Usage

1. Upload a CSV dataset from the application page.
2. Review the dataset preview and summary.
3. Select the target column and configure the workflow.
4. Choose one or more available models.
5. Run training and review the reported metrics.
6. Export the trained pipeline or JSON report if the selected workflow supports export.

Task type is inferred from the target column: numeric targets with more than 20 unique values are treated as regression targets, while other targets are treated as classification targets.

## Data and Export Behavior

- Uploaded datasets are stored in application memory, not as persistent uploads.
- Dataset data is cleared when the server restarts or the application page is refreshed.
- The application has a 16 MB upload-size limit.
- Exported `.joblib` pipelines and JSON reports are written to the `exports/` directory.
- Do not upload sensitive or confidential datasets to a shared or public instance.

## Project Structure

```text
.
|-- app.py              # Flask application and ML workflows
|-- requirements.txt    # Python dependencies
|-- template/           # HTML templates
|-- static/             # Browser JavaScript and styles
|-- exports/            # Generated model and report exports
`-- README.md
```

## Development Notes

The project is actively evolving, so implementations and interfaces may change. Before opening a pull request, please make sure your changes:

- are focused and reasonably scoped;
- preserve existing behavior unless the change intentionally alters it;
- include clear names and comments only where needed;
- are manually tested against the relevant workflow; and
- do not add secrets, private datasets, or generated export artifacts.

## Contributing

Contributions are welcome. Whether you are fixing a bug, improving documentation, proposing a feature, or refining the user experience, please follow this workflow:

1. Check existing issues and pull requests to avoid duplicate work.
2. Open an issue to discuss substantial features or behavior changes.
3. Fork the repository and create a focused feature or bug-fix branch.
4. Make and test the changes locally.
5. Submit a pull request with:
   - a clear description of the problem and solution;
   - the motivation for the change;
   - relevant tests or manual verification steps;
   - screenshots or recordings for visible UI changes; and
   - any known limitations or follow-up work.

Please keep pull requests small enough to review and avoid unrelated cleanup.

## Reporting Issues

When reporting a bug, include:

- what you expected to happen;
- what actually happened;
- steps to reproduce the issue;
- Python version and operating system;
- relevant console or browser error messages; and
- any non-sensitive sample dataset or a minimal description of the data shape.

Please remove credentials, personal information, and sensitive data from reports and attachments.

## Known Limitations

- This project is under active development and may not be production-ready.
- Uploaded datasets are kept in memory and are not durable.
- Features and model options may change.
- Very large datasets may be constrained by server memory and the configured upload limit.

## License

No license has been added to this repository yet. Please contact the maintainer before assuming permission to reuse or distribute the project.
