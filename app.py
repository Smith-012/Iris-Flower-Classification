"""
Streamlit Interactive App - Iris Flower Classification
Shows model predictions with SHAP explainability
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Iris Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 3em; color: #2ca02c; font-weight: bold; text-align: center; margin-bottom: 0.5em; }
    .metric-card { background-color: #f0f2f6; padding: 1.5em; border-radius: 0.5em; border-left: 4px solid #2ca02c; }
    .prediction-box { background-color: #e6f4ea; padding: 2em; border-radius: 0.5em; text-align: center; }
    .species-name { color: #2ca02c; font-weight: bold; font-size: 2em; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🌸 Iris Flower Classifier</div>', unsafe_allow_html=True)

# Load model and preprocessor
@st.cache_resource
def load_model_and_data():
    model = joblib.load("artifacts/model.joblib")
    df_train = pd.read_csv("data/iris.csv")
    return model, df_train

try:
    model, df_train = load_model_and_data()
except FileNotFoundError:
    st.error("⚠️ Model not found! Please run `python main.py --data data/iris.csv --out artifacts` first.")
    st.stop()

# Sidebar - Input features
st.sidebar.header("🌺 Flower Measurements")

col1, col2 = st.sidebar.columns(2)
with col1:
    sepal_length = st.slider("Sepal Length (cm)", min_value=4.0, max_value=8.0, value=5.5, step=0.1)
    sepal_width = st.slider("Sepal Width (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1)

with col2:
    petal_length = st.slider("Petal Length (cm)", min_value=1.0, max_value=7.0, value=3.5, step=0.1)
    petal_width = st.slider("Petal Width (cm)", min_value=0.1, max_value=2.5, value=1.0, step=0.1)

# Create input dataframe
input_data = pd.DataFrame({
    'sepal_length': [sepal_length],
    'sepal_width': [sepal_width],
    'petal_length': [petal_length],
    'petal_width': [petal_width]
})

# Main prediction
st.markdown("---")
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📊 Flower Species")
    
    try:
        # Make prediction
        if isinstance(model, dict):
            preprocessor = model.get('preprocessor')
            classifier = model.get('model')
        else:
            if hasattr(model, 'named_steps'):
                preprocessor = model.named_steps.get('preprocessor')
                classifier = model.named_steps.get('clf')
            else:
                preprocessor = None
                classifier = model
        
        # Transform input
        if preprocessor:
            input_transformed = preprocessor.transform(input_data)
        else:
            input_transformed = input_data
        
        # Get prediction and probability
        prediction = classifier.predict(input_transformed)[0]
        probabilities = classifier.predict_proba(input_transformed)[0]
        classes = classifier.classes_
        
        # Display prediction
        species_emoji = {"setosa": "🌷", "versicolor": "🌺", "virginica": "🌸"}.get(prediction.lower(), "🌸")
        st.markdown(f'<div class="prediction-box"><div class="species-name">{species_emoji} {prediction}</div></div>', unsafe_allow_html=True)
        
        # Show probabilities
        st.markdown("### Prediction Confidence")
        prob_df = pd.DataFrame({
            'Species': classes,
            'Probability': probabilities
        }).sort_values('Probability', ascending=False)
        
        for idx, row in prob_df.iterrows():
            st.progress(row['Probability'], text=f"{row['Species']}: {row['Probability']:.1%}")
        
        # Model metrics
        st.markdown("### Model Performance")
        metrics_file = Path("artifacts/metrics.txt")
        if metrics_file.exists():
            metrics_text = metrics_file.read_text()
            for line in metrics_text.split('\n')[:5]:
                if line.strip():
                    st.text(line)
    
    except Exception as e:
        st.error(f"❌ Prediction error: {str(e)}")

with col2:
    st.subheader("🔍 SHAP Explainability")
    
    try:
        # Create SHAP explainer
        explainer = shap.TreeExplainer(classifier) if hasattr(classifier, 'tree_') else shap.KernelExplainer(classifier.predict_proba, input_transformed[:1])
        
        if hasattr(explainer, 'shap_values'):
            shap_values = explainer.shap_values(input_transformed)
        else:
            shap_values = explainer.shap_values(input_transformed)
        
        # Handle multiclass
        if isinstance(shap_values, list):
            # Use the first class's SHAP values
            shap_vals = shap_values[0]
        else:
            shap_vals = shap_values
        
        # Plot feature importance
        fig, ax = plt.subplots(figsize=(10, 4))
        feature_names = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']
        
        importance = np.abs(shap_vals[0]) if len(shap_vals[0]) > 0 else np.abs(shap_vals[0])
        importance_indices = np.argsort(importance)
        
        ax.barh(range(len(feature_names)), importance[importance_indices])
        ax.set_yticks(range(len(feature_names)))
        ax.set_yticklabels([feature_names[i] for i in importance_indices])
        ax.set_xlabel('SHAP Value (Impact on Prediction)')
        ax.set_title('Feature Importance')
        plt.tight_layout()
        st.pyplot(fig)
    
    except Exception as e:
        st.warning(f"SHAP visualization: {str(e)}")
        st.info("📊 Feature importance loading...")

# Dataset Info
st.markdown("---")
st.subheader("📈 Dataset Overview")

# Count species
species_counts = df_train['species'].value_counts() if 'species' in df_train.columns else df_train.iloc[:, -1].value_counts()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Samples", len(df_train))
    setosa = species_counts.get('setosa', species_counts.get('Iris-setosa', 0))
    st.metric("Setosa", f"{setosa} ({setosa/len(df_train):.1%})")

with col2:
    st.metric("Total Features", 4)
    versicolor = species_counts.get('versicolor', species_counts.get('Iris-versicolor', 0))
    st.metric("Versicolor", f"{versicolor} ({versicolor/len(df_train):.1%})")

with col3:
    st.metric("Sepal Length Avg", f"{df_train['sepal_length'].mean():.2f} cm")
    virginica = species_counts.get('virginica', species_counts.get('Iris-virginica', 0))
    st.metric("Virginica", f"{virginica} ({virginica/len(df_train):.1%})")

with col4:
    st.metric("Petal Length Avg", f"{df_train['petal_length'].mean():.2f} cm")

st.markdown("""
---
**📚 About This App:**
- Built with Streamlit for interactive predictions
- Uses SHAP for model explainability
- Classic Iris flower classification dataset
- Model: Support Vector Machine with hyperparameter tuning
""")
