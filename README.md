# MachineGuard – AI-Based Predictive Maintenance System

**An intelligent predictive maintenance dashboard using Machine Learning to identify potential equipment failures and support condition monitoring.**

## Overview

MachineGuard is a machine-learning-based predictive maintenance application designed to analyse equipment data and identify patterns associated with potential failures.

The project uses two datasets:

- **AI4I 2020 Predictive Maintenance Dataset** – provides machine operating parameters and failure labels.
- **NASA IMS Bearing Dataset** – provides vibration measurements for bearing condition analysis.

The trained Random Forest models are integrated into an interactive Streamlit dashboard, allowing users to enter equipment parameters and obtain model predictions.

## Key Features

- Interactive web-based dashboard built using Streamlit.
- Separate prediction modules for AI4I and NASA IMS data.
- Random Forest-based predictive models.
- Vibration feature analysis using RMS, kurtosis and dominant frequency.
- Model performance comparison using evaluation metrics.
- Confusion matrix visualisation.
- Batch prediction through CSV file upload.
- Downloadable prediction results.

## System Architecture

```text
             DATASETS
                 |
        -------------------
        |                 |
      AI4I              NASA IMS
        |                 |
  Data Processing    Vibration Signals
        |                 |
  Feature Selection  Feature Extraction
        |                 |
  Random Forest      Random Forest
        |                 |
        -------------------
                 |
          Trained Models
                 |
          Streamlit App
                 |
       MachineGuard Dashboard
                 |
       Predictions & Analytics
```

## Datasets

### 1. AI4I 2020 Predictive Maintenance Dataset

The AI4I dataset contains industrial operating parameters and machine failure information.

**Features used:**
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

**Target:** Machine failure classification.

### 2. NASA IMS Bearing Dataset

The NASA IMS dataset contains vibration measurements collected from bearing experiments.

The project extracts the following features from vibration signals:

- **RMS:** Represents the overall vibration level.
- **Kurtosis:** Helps identify impulsive vibration characteristics.
- **Dominant Frequency:** Represents the frequency component with the highest magnitude.

**Note:** The NASA IMS dataset does not provide the same directly labelled failure records as AI4I. In this project, provisional class labels are derived from the chronological progression of the measurements for experimental model evaluation. These labels should not be interpreted as independently verified failure labels.

## Machine Learning Models

### Random Forest Classifier

Random Forest is used as the primary supervised learning algorithm for both datasets.

It combines predictions from multiple decision trees to produce a final classification.

### Isolation Forest

Isolation Forest is also evaluated as an unsupervised anomaly-detection approach.

It identifies observations that differ from the general data distribution. An anomaly does not necessarily indicate an actual equipment failure.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Joblib | Model loading |
| Streamlit | Web application |
| Plotly | Interactive visualisations |
| Jupyter Notebook | Model development and experimentation |

## Project Structure

```text
MachineGuard/
│
├── app.py
├── requirements.txt
│
└── models/
    ├── ai4i_random_forest.pkl
    └── nasa_random_forest.pkl
```

The original model-training notebooks and datasets are maintained separately from the deployment application.

## Installation and Local Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/MachineGuard.git
```

### 2. Navigate to the project directory

```bash
cd MachineGuard
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Deployment

MachineGuard can be deployed using **Streamlit Community Cloud**.

1. Upload the project files to a GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub account.
4. Select the MachineGuard repository.
5. Set the main file path to `app.py`.
6. Deploy the application.

## Limitations

- Model predictions depend on the quality and representativeness of the training data.
- AI4I and NASA IMS use separate datasets and independent prediction pipelines.
- NASA IMS provisional labels are based on chronological progression and do not represent independently confirmed failure events.
- An anomaly detected by Isolation Forest should not automatically be considered an equipment failure.
- The application provides model-based predictions and is not a replacement for physical inspection or industrial safety systems.

## Future Scope

- Integration with real-time vibration and temperature sensors.
- IoT-based equipment monitoring.
- Real-time anomaly alerts.
- Improved degradation and remaining useful life estimation.
- Deployment on industrial edge devices.

## Project Information

**Project Name:** MachineGuard – AI-Based Predictive Maintenance System

**Domain:** Machine Learning | Predictive Maintenance | Industrial IoT

**Institution:** Muthoot Institute of Technology and Science, Kochi

**Developed by:** Hrithika Pramod

---

*MachineGuard aims to demonstrate how machine learning can support predictive maintenance through equipment data analysis and intelligent condition monitoring.*
