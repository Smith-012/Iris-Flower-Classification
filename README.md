# Iris Flower Classification

## Portfolio Summary
This is a polished version of the Iris classifier that compares more than one model and records the final result in artifact form. It is intentionally compact but still shows a real model-selection workflow.

## What Makes It Portfolio-Ready

- Competing models such as SVM and Random Forest
- Cross-validation model selection using macro F1
- Persisted model and metrics report
- Clean, easy-to-explain classification problem

## 🌸 What This Project Does

This project classifies iris flowers into three species (Setosa, Versicolor, Virginica) based on their physical measurements using machine learning. Given measurements of sepal length/width and petal length/width, the model predicts which of the three species the flower belongs to. It demonstrates:

- **Multi-class classification**: Building models to predict among 3 categories
- **Feature scaling importance**: Understanding why numeric features need normalization
- **Model comparison**: Training two different classifier types (SVM, Random Forest) to find the best fit
- **Cross-validation**: Using K-fold cross-validation with macro F1 score as the evaluation metric
- **Clean baseline problem**: A well-studied dataset perfect for demonstrating ML fundamentals
- **Interactive predictions**: Web app for real-time species classification with SHAP explanations

### Problem Statement

Iris flower classification is one of the most famous datasets in machine learning. This project correctly identifies iris species based on morphological features. Understanding which measurements best distinguish species helps in botany, horticulture, and taxonomy research.

### Key Features Used

- **Sepal Length**: Outer leaf-like part length in cm
- **Sepal Width**: Outer leaf-like part width in cm
- **Petal Length**: Inner colored part length in cm
- **Petal Width**: Inner colored part width in cm

All features are numeric and continuous, ranging from 0-8 cm. Total of 150 samples (50 per species).

### Target Classes

1. **Setosa**: Smaller flowers, distinct measurements
2. **Versicolor**: Medium-sized flowers, intermediate characteristics
3. **Virginica**: Larger flowers, different petal properties

### Models Trained

1. **Support Vector Machine (SVM)**: Non-linear kernel for complex decision boundaries
2. **Random Forest**: Ensemble approach leveraging feature interactions

## Tech Stack

- Python 3
- Pandas
- Scikit-learn
- Joblib

## Dataset
Place the CSV file here:

- `data/iris.csv`

Target column names supported by the project:

- `species`
- `Species`
- `target`
- `class`

## Installation

### Development
```bash
pip install -r requirements.txt
# or with pinned versions
pip install -r requirements-lock.txt
```

### Production (via pip)
```bash
pip install -e .
```

This registers the CLI command `train-iris` globally.

## Training

```bash
# Using the CLI (after install -e .)
train-iris --data data/iris.csv --out artifacts

# Or directly
python main.py --data data/iris.csv --out artifacts
```

Outputs:
- `artifacts/model.joblib` – trained classifier
- `artifacts/metrics.txt` – evaluation metrics (accuracy, F1, classification report)

## Inference

### Batch Prediction
```bash
python inference.py --model artifacts/model.joblib --input new_flowers.csv --output predictions.json
```

### Programmatic Usage
```python
from inference import load_model, predict
import pandas as pd

model = load_model("artifacts/model.joblib")
df = pd.read_csv("new_flowers.csv")
result = predict(model, df)
print(result)  # {"predictions": [...], "classes": [...]}
```

## Interactive Web App (Streamlit)

### Launch the Web App
```bash
# Install Streamlit and SHAP first
pip install streamlit shap

# Run the app
streamlit run app.py
```

The app provides:
- **Interactive predictions**: Input flower measurements and get species classification
- **SHAP explanations**: Visualize feature importance for predictions
- **Confidence scores**: See probability distribution across all species
- **Dataset overview**: Explore Iris species characteristics

**Browser**: Opens automatically at `http://localhost:8501`

## Jupyter Notebooks

Explore the analysis and training workflow:

```bash
jupyter notebook notebooks/
```

**Available notebooks:**
- `01_eda.ipynb` - Exploratory Data Analysis (feature distributions, species separation, correlations)
- Add more notebooks for detailed analysis

## Docker

```bash
# Build
docker build -t iris-classifier:latest .

# Train in container
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/artifacts:/app/artifacts iris-classifier:latest

# Predict
docker run --rm -v $(pwd):/app iris-classifier:latest python inference.py --input /app/new_flowers.csv
```

## Testing

```bash
python -m unittest discover -v tests
```

## Production Guide

### Prerequisites
- Python 3.11+
- Docker (optional, for containerized deployment)
- Git

### Local Setup

```bash
# Clone the repo
git clone <repo-url>
cd Portfolio-Task-3-Iris-Production-Style

# Install dependencies (locked versions recommended for production)
pip install -r requirements-lock.txt
# or
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Production Monitoring

**Key Metrics:**
- **Classification Accuracy**: Should remain ≥ baseline (see artifacts/metrics.txt)
- **Per-Class Performance**: Monitor precision, recall, F1 per species
- **Input Validation**: Ensure sepal/petal dimensions are within expected ranges
- **Inference Latency**: Track prediction time

**Alerts:**
- Set alert if accuracy drops > 5% from baseline
- Alert if any class F1-score degrades significantly
- Alert if > 5% of requests fail validation
- Alert if average latency exceeds 30ms per sample

**Logging:**
All inference runs log validation and prediction stats:
```
2026-05-26 10:30:45 - INFO - Input validation passed: 30 samples
2026-05-26 10:30:46 - INFO - Loaded model from artifacts/model.joblib
2026-05-26 10:30:47 - INFO - Generated predictions for 30 samples
```

### CI/CD

GitHub Actions workflow at `.github/workflows/ci.yml` runs:
- Dependency installation
- Unit tests (`python -m unittest discover`)
- On every push/PR

### Model Retraining

To retrain with new data:
```bash
python main.py --data data/iris_updated.csv --out artifacts
```

New artifacts will overwrite previous `model.joblib` and `metrics.txt`.

### Maintenance

- Keep `requirements-lock.txt` synchronized with production environment
- Test any dependency upgrades in staging first
- Monitor feature distributions for measurement drift
- Archive old models before retraining

## Project Flow

1. Load the Iris dataset.
2. Detect the species label column.
3. Split data using stratification.
4. Compare candidate classifiers (SVM, Random Forest) under cross-validation.
5. Save the best model and final metrics.

## 📊 Limitations

### Current Constraints

1. **Small Dataset**: Only 150 samples total (50 per species); may not capture full variation
2. **Limited Feature Set**: Only 4 measurements; real botanical classification uses many more features
3. **Fixed Species Set**: Trained only on Setosa, Versicolor, Virginica; cannot identify other iris species
4. **Geographic Specificity**: Original data collected from specific regions; may not generalize globally
5. **No Temporal Information**: Measurements are static; seasonal variations not captured
6. **No Environmental Context**: Soil quality, light, water conditions not included
7. **Measurement Error**: Real-world flower measurements have noise and human error

### Model Trade-offs

- **Simplicity vs. Performance**: Simple models are interpretable but may miss complex patterns
- **Feature Scaling Dependency**: Some algorithms require feature normalization, creating pipeline complexity
- **Class Balance**: Dataset is perfectly balanced (50-50-50) which is unrealistic for real botanical populations

## 🚀 Future Scope

### Short-term Enhancements (Weeks)

1. **Feature Engineering**: Add derived features like sepal area, petal ratio, overall size ratio
2. **More Classifiers**: Add Logistic Regression, K-Nearest Neighbors, Naive Bayes to comparison
3. **ROC Curves**: Generate per-class ROC curves and AUC scores for each model
4. **Confusion Matrix Analysis**: Add detailed confusion matrix with visualization
5. **Cross-validation Curves**: Plot learning curves showing train/validation accuracy

### Medium-term Extensions (Months)

1. **Multi-class Probability**: Show confidence scores for each species prediction
2. **API Development**: Build REST API for real-time species classification
3. **Interactive Visualization**: Create Streamlit app with feature space visualization
4. **Outlier Detection**: Identify unusual flowers that don't fit standard patterns
5. **Sensitivity Analysis**: Show how small changes in measurements affect predictions
6. **Ensemble Methods**: Combine multiple models with voting/stacking for improved accuracy

### Long-term Vision (Years)

1. **Hierarchical Classification**: Build decision tree showing how species progressively differentiate
2. **Similarity Search**: Find most similar flowers to a new measurement
3. **Generalization Study**: Test on iris datasets from different regions/time periods
4. **Feature Importance Analysis**: Understand which measurements matter most for each species pair
5. **Hybrid Model**: Combine traditional ML with domain knowledge from botanists
6. **Mobile App**: Deploy model on mobile devices for real-time flower identification from photos

### Research Opportunities

- Investigate whether Versicolor-Virginica boundary is truly distinct or a continuum
- Compare classification performance across different cross-validation strategies
- Analyze whether measurement correlations vary by species
- Study how model performance degrades with measurement noise
- Compare with hand-crafted botanical rules for classification

## Project Structure

```
.
├── main.py              # Training script
├── inference.py         # Inference with validation
├── app.py               # Streamlit interactive web app
├── pyproject.toml       # Package metadata
├── Dockerfile           # Container definition
├── Makefile             # Convenience commands
├── requirements.txt     # Python dependencies
├── requirements-lock.txt # Pinned versions
├── LICENSE              # MIT
├── README.md            # This file
├── .gitignore           # Git ignore patterns
├── .github/workflows/ci.yml # GitHub Actions
├── data/
│   └── iris.csv         # Training dataset
├── notebooks/           # Jupyter notebooks
│   └── 01_eda.ipynb     # Exploratory Data Analysis
├── artifacts/           # Trained model & metrics
└── tests/
    └── test_quick.py    # Smoke tests
```

## Tech Stack

- **Python 3.11+**
- **Pandas** – data manipulation
- **Scikit-learn** – ML models and preprocessing
- **Joblib** – model persistence
- **Matplotlib & Seaborn** – visualization
