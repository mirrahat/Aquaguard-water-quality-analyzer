<h1 align="center">💧 AquaGuard - Intelligent Water Quality Analysis System</h1>

## 🌊 Project Overview

AquaGuard is an advanced machine learning-powered water quality assessment system designed to predict water potability and provide comprehensive analysis of physicochemical properties. This intelligent system combines predictive analytics with real-time quality scoring to help individuals, organizations, and water treatment facilities make informed decisions about water safety.

### 🎯 Key Objectives

- **Predictive Analysis**: Leverage machine learning algorithms to accurately predict water potability based on 9 key physicochemical parameters
- **Real-time Assessment**: Provide instant water quality scoring and risk evaluation
- **Comprehensive Insights**: Deliver detailed parameter analysis with health recommendations
- **Interactive Visualization**: Offer dynamic data exploration through multiple chart types and statistical views
- **Treatment Guidance**: Suggest appropriate water treatment methods based on detected issues

### ⚡ Core Features

- **Dual Model Prediction**: Compare Random Forest and Decision Tree predictions side-by-side
- **Smart Prediction Engine**: Advanced ML models with confidence scoring
- **Model Performance Metrics**: Real-time display of validation accuracy for both models
- **Quality Score Calculator**: Composite scoring system (0-100) for overall water quality
- **Parameter Health Check**: Individual assessment of all water quality metrics
- **Risk Classification**: Automated risk level determination
- **Correlation Analysis**: Interactive heatmap showing parameter relationships
- **Feature Importance**: Visual comparison of feature importance across models
- **Treatment Recommendations**: Personalized suggestions for water treatment
- **Batch Analysis**: Compare multiple water samples simultaneously
- **Interactive Dashboards**: Real-time visualization with Plotly and Seaborn
- **Statistical Analysis**: Comprehensive statistical summaries and correlations
- **Export Capabilities**: Download analysis results and reports

### 🔬 Water Quality Parameters Analyzed

1. **pH Level**: Acidity/alkalinity measurement (0-14 scale)
2. **Hardness**: Calcium and magnesium concentration (mg/L)
3. **Total Dissolved Solids**: Inorganic and organic materials (mg/L)
4. **Chloramines**: Disinfectant levels (mg/L)
5. **Sulfate**: Naturally occurring sulfate content (mg/L)
6. **Conductivity**: Electrical conductivity measurement (μS/cm)
7. **Organic Carbon**: Total organic carbon content (mg/L)
8. **Trihalomethanes**: Disinfection byproducts (μg/L)
9. **Turbidity**: Water clarity measurement (NTU)

## 🏗️ Project Architecture

### Technology Stack

- **Frontend**: Streamlit (Interactive Web Framework)
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn (Random Forest & Decision Tree Classifiers)
- **Visualization**: Plotly, Seaborn, Matplotlib
- **Model Persistence**: Joblib
- **Styling**: Custom CSS with Gradient Themes

### Project Structure

```
├── water_quality_analyzer.py         # Main application
├── water_utils.py                    # Utility functions and helper classes
├── batch_analyzer.py                 # Batch processing module
├── config.py                         # Configuration management
├── test_system.py                    # Testing script
├── Water Potability.ipynb            # Exploratory data analysis notebook
├── water_potability_predictor.joblib # Trained ML model
├── water_potability.csv              # Dataset
├── water_potability_preprocessed.csv # Cleaned dataset
├── requirements.txt                  # Python dependencies
└── README.md                         # Documentation
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Install required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run water_quality_analyzer.py
   ```

4. **Access the application**:
   - The app will open automatically in your default browser
   - Default URL: `http://localhost:8501`

## 📊 How to Use

### Single Sample Analysis

1. **Input Parameters**: Adjust the sliders in the sidebar to enter your water test values
2. **Run Analysis**: Click the "🔍 Analyze Water Sample" button
3. **Review Results**: 
   - Check the potability prediction and confidence level
   - Review the overall quality score (0-100)
   - Examine individual parameter assessments
   - Read personalized recommendations

### Data Exploration

- **Distributions Tab**: Analyze feature distributions with histograms, box plots, violin plots
- **Correlations Tab**: View correlation heatmap between all parameters
- **Comparisons Tab**: Create scatter plots with trendlines
- **Statistics Tab**: Review detailed statistics for potable vs non-potable water

## 🧪 Methodology

### Data Processing Pipeline

1. **Data Collection**: Water quality measurements from multiple sources
2. **Data Cleaning**: 
   - Handle missing values using median imputation
   - Remove outliers using IQR method
   - Validate data ranges
3. **Feature Engineering**:
   - Normalize features using StandardScaler
   - Create composite quality metrics
4. **Model Training**:
   - Algorithm: Decision Tree Classifier
   - Evaluation: Cross-validation with 5 folds
   - Performance metrics: Accuracy, Precision, Recall, F1-Score
5. **Model Deployment**: Serialized model using Joblib

### Quality Scoring System

The composite quality score is calculated using weighted assessment of all parameters:

- **High Priority** (Weight 1.5): pH Level
- **Priority** (Weight 1.2-1.3): Turbidity, Chloramines, Trihalomethanes
- **Standard** (Weight 1.0): Sulfate, Organic Carbon
- **Secondary** (Weight 0.7-0.8): Hardness, Conductivity, Solids

## 📈 Model Performance

- **Accuracy**: Optimized for balanced prediction
- **Features**: 9 physicochemical parameters
- **Training Data**: Preprocessed dataset with handled missing values
- **Validation**: Confusion matrix and classification reports

## 🎨 Customization

### Themes
The application features a custom gradient theme (purple-blue) that can be modified in `water_quality_analyzer.py`:

```python
custom_css = """
background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
"""
```

### Standards
Water quality standards are defined in `water_utils.py` and can be adjusted based on local regulations.

## 🔮 Future Enhancements

- [ ] Multiple ML model comparison
- [ ] Time-series analysis for water quality trends
- [ ] Geospatial mapping of water quality
- [ ] Mobile-responsive design
- [ ] PDF report generation
- [ ] Multi-language support
- [ ] API integration for real-time sensors
- [ ] Cloud deployment



## 🙏 Acknowledgments

- Water quality standards based on WHO and EPA guidelines
- Built with open-source tools and libraries

## 📧 Contact

For questions, suggestions, or collaboration opportunities, please reach out through the repository.

---

**Developed with 💙 for safer water access worldwide**
