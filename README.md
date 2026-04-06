# Heart Disease Prediction

A Streamlit-based heart disease prediction app using machine learning models trained on the UCI Cleveland dataset.

## Project Overview

- `app.py`: Streamlit front-end for data loading, model training, and prediction.
- `ml_pipeline.py`: Machine learning backend for preprocessing, training, evaluation, and prediction.
- `data/processed.cleveland.data`: UCI Cleveland heart disease dataset used by the app.
- `requirements.txt`: Python package dependencies.

## Features

- Load and preprocess heart disease dataset
- Train Decision Tree and KNN models with `GridSearchCV`
- Predict heart disease risk from user inputs
- Show model performance metrics (accuracy, precision, recall, F1 score)

## Setup

1. Create and activate a Python virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

Then open the URL shown in the terminal.

## Notes

- The app uses a bundled dataset file in `data/processed.cleveland.data` if available.
- The prediction interface requires training a model first.

## License

This repository is provided as-is for learning and demonstration purposes.
