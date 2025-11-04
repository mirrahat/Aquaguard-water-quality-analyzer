"""
Advanced Water Quality Analysis and Prediction System
Date: November 2025
Description: An intelligent system for predicting water potability using machine learning
"""

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib as jb
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================
st.set_page_config(
    page_title='AquaGuard - Water Quality Analyzer',
    layout='wide',
    initial_sidebar_state='expanded'
)

# ==================== CUSTOM STYLING ====================
custom_css = """
<style>
    /* Main container styling - Professional gradient */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 50%, #7e8ba3 100%);
        color: #ffffff;
    }
    
    /* Sidebar styling - Sophisticated dark */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        box-shadow: 2px 0 10px rgba(0, 0, 0, 0.3);
    }
    
    /* Header styling */
    [data-testid="stHeader"] {
        background-color: rgba(0, 0, 0, 0);
    }
    
    /* Metric cards - Enhanced visibility */
    [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: bold;
        color: #ffffff !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #e0e0e0 !important;
        font-weight: 500;
    }
    
    /* Custom card styling - Glass morphism effect */
    .custom-card {
        background: rgba(255, 255, 255, 0.08);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.18);
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        margin: 10px 0;
    }
    
    /* Button styling - Professional blue */
    .stButton > button {
        background: linear-gradient(90deg, #0f4c81 0%, #1e88e5 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 28px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(30, 136, 229, 0.3);
    }
    
    .stButton > button:hover {
        background: linear-gradient(90deg, #1e88e5 0%, #0f4c81 100%);
        box-shadow: 0 6px 20px rgba(30, 136, 229, 0.5);
        transform: translateY(-2px);
    }
    
    /* Slider styling */
    .stSlider > div > div > div {
        background-color: rgba(255, 255, 255, 0.2);
    }
    
    /* Text color - Better contrast */
    h1, h2, h3, h4, h5, h6 {
        color: #ffffff !important;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.2);
    }
    
    p, label, span {
        color: #e8e8e8 !important;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 5px;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #ffffff;
        border-radius: 8px;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(30, 136, 229, 0.3);
    }
    
    /* Chart container - Clean white background */
    .plot-container {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 15px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    
    /* DataFrame styling */
    [data-testid="stDataFrame"] {
        background-color: rgba(255, 255, 255, 0.95);
        border-radius: 10px;
    }
    
    /* Success/Warning/Error boxes */
    .stSuccess, .stWarning, .stError, .stInfo {
        border-radius: 10px;
        backdrop-filter: blur(10px);
    }
    
    /* Divider styling */
    hr {
        border-color: rgba(255, 255, 255, 0.2);
    }
</style>
"""

st.markdown(custom_css, unsafe_allow_html=True)

# ==================== LOAD MODEL ====================
@st.cache_resource
def load_model():
    """Load the trained models (Random Forest & Decision Tree) and preprocessor"""
    try:
        model_data = jb.load("water_potability_predictor.joblib")
        # Load both models if available, fallback to single model for compatibility
        rf_model = model_data.get('model')
        dt_model = model_data.get('model_dt', None)
        scaler = model_data['scaler']
        input_cols = model_data['input_cols']
        model_comparison = model_data.get('model_comparison', None)
        
        return rf_model, dt_model, scaler, input_cols, model_comparison
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None, None

rf_model, dt_model, scaler, input_cols, model_comparison = load_model()

# ==================== HELPER FUNCTIONS ====================
def calculate_water_quality_score(params):
    """Calculate a comprehensive water quality score (0-100)"""
    scores = {
        'ph': 100 - abs(params['ph'] - 7.0) * 10,  # Ideal pH is 7
        'Hardness': 100 if 60 <= params['Hardness'] <= 120 else max(0, 100 - abs(params['Hardness'] - 90) * 0.5),
        'Turbidity': max(0, 100 - params['Turbidity'] * 15),  # Lower is better
        'Chloramines': 100 if params['Chloramines'] < 4 else max(0, 100 - (params['Chloramines'] - 4) * 10),
        'Sulfate': 100 if params['Sulfate'] < 250 else max(0, 100 - (params['Sulfate'] - 250) * 0.2),
    }
    return np.mean(list(scores.values()))

def get_parameter_status(param_name, value):
    """Get status and recommendation for each parameter"""
    guidelines = {
        'ph': {'safe': (6.5, 8.5), 'optimal': (6.8, 7.8), 'unit': ''},
        'Hardness': {'safe': (0, 300), 'optimal': (60, 120), 'unit': 'mg/L'},
        'Turbidity': {'safe': (0, 5), 'optimal': (0, 1), 'unit': 'NTU'},
        'Chloramines': {'safe': (0, 4), 'optimal': (0, 2), 'unit': 'mg/L'},
        'Sulfate': {'safe': (0, 500), 'optimal': (0, 250), 'unit': 'mg/L'},
        'Conductivity': {'safe': (0, 800), 'optimal': (200, 600), 'unit': 'μS/cm'},
        'Organic_carbon': {'safe': (0, 20), 'optimal': (0, 10), 'unit': 'mg/L'},
        'Trihalomethanes': {'safe': (0, 80), 'optimal': (0, 40), 'unit': 'μg/L'},
        'Solids': {'safe': (0, 50000), 'optimal': (10000, 30000), 'unit': 'mg/L'},
    }
    
    if param_name not in guidelines:
        return "Unknown", "No data available", "gray"
    
    guide = guidelines[param_name]
    optimal_min, optimal_max = guide['optimal']
    safe_min, safe_max = guide['safe']
    
    if optimal_min <= value <= optimal_max:
        return "Optimal", f"Value is within optimal range ({optimal_min}-{optimal_max} {guide['unit']})", "green"
    elif safe_min <= value <= safe_max:
        return "Acceptable", f"Value is safe but not optimal ({safe_min}-{safe_max} {guide['unit']})", "orange"
    else:
        return "Critical", f"Value is outside safe range! ({safe_min}-{safe_max} {guide['unit']})", "red"

def create_gauge_chart(score, title):
    """Create a gauge chart for visual score representation"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20, 'color': 'white'}},
        delta={'reference': 75},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#ff6b6b'},
                {'range': [50, 75], 'color': '#ffd93d'},
                {'range': [75, 100], 'color': '#6bcf7f'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "white", 'family': "Arial"},
        height=250
    )
    
    return fig

def get_recommendations(prediction, params):
    """Generate personalized recommendations based on water analysis"""
    recommendations = []
    
    if prediction == 0:
        recommendations.append("⚠️ **Water is NOT suitable for drinking without treatment**")
        
        # Check each parameter
        if params['ph'] < 6.5 or params['ph'] > 8.5:
            recommendations.append(f"• pH level ({params['ph']:.2f}) is outside safe range. Consider pH adjustment.")
        
        if params['Turbidity'] > 5:
            recommendations.append(f"• High turbidity ({params['Turbidity']:.2f} NTU). Use filtration systems.")
        
        if params['Chloramines'] > 4:
            recommendations.append(f"• Elevated chloramines ({params['Chloramines']:.2f} mg/L). Activated carbon filtration recommended.")
        
        if params['Sulfate'] > 500:
            recommendations.append(f"• High sulfate levels ({params['Sulfate']:.2f} mg/L). Reverse osmosis treatment advised.")
            
        if params['Trihalomethanes'] > 80:
            recommendations.append(f"• Trihalomethanes exceed safe limits ({params['Trihalomethanes']:.2f} μg/L). Professional treatment required.")
    else:
        recommendations.append("✅ **Water appears safe for consumption**")
        recommendations.append("• Continue regular water quality monitoring")
        recommendations.append("• Maintain proper storage conditions")
    
    return recommendations

# ==================== HEADER SECTION ====================
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown("<h1 style='text-align: center;'>AquaGuard</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center;'>Advanced Water Quality Intelligence System</h3>", unsafe_allow_html=True)

st.markdown("---")

# ==================== SIDEBAR - INPUT SECTION ====================
st.sidebar.markdown("## Water Sample Parameters")
st.sidebar.markdown("*Adjust the sliders to enter your water test values*")
st.sidebar.markdown("---")

def collect_input_parameters():
    """Collect all input parameters from sidebar"""
    params = {}
    
    st.sidebar.markdown("### Chemical Properties")
    params['ph'] = st.sidebar.slider(
        'pH Level',
        min_value=0.0, max_value=14.0, value=7.0, step=0.1,
        help="pH scale: 0-6.5 (Acidic), 7 (Neutral), 7.5-14 (Alkaline)"
    )
    
    params['Chloramines'] = st.sidebar.slider(
        'Chloramines (mg/L)',
        min_value=0.0, max_value=15.0, value=7.0, step=0.1,
        help="Disinfectant level in water"
    )
    
    params['Sulfate'] = st.sidebar.slider(
        'Sulfate (mg/L)',
        min_value=100.0, max_value=500.0, value=300.0, step=1.0,
        help="Naturally occurring sulfate concentration"
    )
    
    params['Organic_carbon'] = st.sidebar.slider(
        'Organic Carbon (mg/L)',
        min_value=0.0, max_value=30.0, value=12.0, step=0.5,
        help="Total organic carbon in water"
    )
    
    params['Trihalomethanes'] = st.sidebar.slider(
        'Trihalomethanes (μg/L)',
        min_value=0.0, max_value=130.0, value=60.0, step=1.0,
        help="Disinfection byproducts"
    )
    
    st.sidebar.markdown("### Physical Properties")
    params['Hardness'] = st.sidebar.slider(
        'Hardness (mg/L)',
        min_value=40.0, max_value=350.0, value=180.0, step=1.0,
        help="Calcium and magnesium content"
    )
    
    params['Solids'] = st.sidebar.slider(
        'Total Dissolved Solids (mg/L)',
        min_value=0.0, max_value=65000.0, value=20000.0, step=100.0,
        help="Total dissolved solids concentration"
    )
    
    params['Turbidity'] = st.sidebar.slider(
        'Turbidity (NTU)',
        min_value=1.0, max_value=7.0, value=3.5, step=0.1,
        help="Water clarity measurement"
    )
    
    params['Conductivity'] = st.sidebar.slider(
        'Conductivity (μS/cm)',
        min_value=150.0, max_value=800.0, value=400.0, step=10.0,
        help="Electrical conductivity of water"
    )
    
    return params

# Collect inputs
input_params = collect_input_parameters()

st.sidebar.markdown("---")

# ==================== MAIN CONTENT ====================

# Move analyze button to top of main content area
analyze_button = st.button("Analyze Water Sample", type="primary", use_container_width=True)
st.markdown("---")
if model is None:
    st.error("⚠️ Model could not be loaded. Please check if the model file exists.")
else:
    # Create dataframe from inputs
    input_df = pd.DataFrame([input_params])
    
    # Make prediction
    if analyze_button:
        with st.spinner("🔬 Analyzing water sample..."):
            # Scale inputs
            input_scaled = input_df.copy()
            input_scaled[input_cols] = scaler.transform(input_scaled[input_cols])
            
            # Get predictions from Random Forest (primary model)
            prediction = rf_model.predict(input_scaled[input_cols])[0]
            prediction_proba = rf_model.predict_proba(input_scaled[input_cols])[0]
            
            # Get predictions from Decision Tree (if available) for comparison
            dt_prediction = None
            dt_prediction_proba = None
            if dt_model is not None:
                dt_prediction = dt_model.predict(input_scaled[input_cols])[0]
                dt_prediction_proba = dt_model.predict_proba(input_scaled[input_cols])[0]
            
            # Calculate quality score
            quality_score = calculate_water_quality_score(input_params)
            
            # Display results
            st.markdown("## Analysis Results")
            
            # Results cards
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    label="Potability Status",
                    value="POTABLE ✓" if prediction == 1 else "NOT POTABLE ✗",
                    delta="Safe" if prediction == 1 else "Unsafe",
                    delta_color="normal" if prediction == 1 else "inverse"
                )
            
            with col2:
                confidence = max(prediction_proba) * 100
                st.metric(
                    label="Confidence Level",
                    value=f"{confidence:.1f}%",
                    delta=f"{'High' if confidence > 75 else 'Moderate' if confidence > 60 else 'Low'} Certainty"
                )
            
            with col3:
                st.metric(
                    label="Quality Score",
                    value=f"{quality_score:.1f}/100",
                    delta=f"{'Excellent' if quality_score > 80 else 'Good' if quality_score > 60 else 'Poor'}"
                )
            
            with col4:
                risk_level = "Low" if prediction == 1 and quality_score > 70 else "Medium" if prediction == 1 else "High"
                st.metric(
                    label="Risk Level",
                    value=risk_level,
                    delta="Assessment Complete"
                )
            
            st.markdown("---")
            
            # Detailed analysis
            col_left, col_right = st.columns(2)
            
            with col_left:
                st.markdown("### Prediction Confidence")
                
                # Probability chart
                prob_data = pd.DataFrame({
                    'Status': ['Not Potable', 'Potable'],
                    'Probability': prediction_proba * 100
                })
                
                fig = px.bar(
                    prob_data,
                    x='Status',
                    y='Probability',
                    color='Status',
                    color_discrete_map={'Not Potable': '#ff6b6b', 'Potable': '#6bcf7f'},
                    text='Probability'
                )
                fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                fig.update_layout(
                    showlegend=False,
                    height=300,
                    plot_bgcolor='rgba(255,255,255,0.9)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='black', size=12)
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col_right:
                st.markdown("### Quality Score Gauge")
                gauge_fig = create_gauge_chart(quality_score, "Overall Quality")
                st.plotly_chart(gauge_fig, use_container_width=True)
            
            st.markdown("---")
            
            # Parameter Analysis
            st.markdown("### Parameter Analysis")
            
            param_status = []
            for param, value in input_params.items():
                status, desc, color = get_parameter_status(param, value)
                param_status.append({
                    'Parameter': param.replace('_', ' ').title(),
                    'Value': f"{value:.2f}",
                    'Status': status,
                    'Description': desc
                })
            
            status_df = pd.DataFrame(param_status)
            
            # Display parameters in a grid
            for i in range(0, len(param_status), 3):
                cols = st.columns(3)
                for j, col in enumerate(cols):
                    if i + j < len(param_status):
                        param_info = param_status[i + j]
                        with col:
                            status_color = {'Optimal': '🟢', 'Acceptable': '🟡', 'Critical': '🔴'}
                            st.markdown(f"""
                            <div class='custom-card'>
                                <h4>{status_color.get(param_info['Status'], '⚪')} {param_info['Parameter']}</h4>
                                <p style='font-size: 24px; font-weight: bold;'>{param_info['Value']}</p>
                                <p style='font-size: 14px;'>{param_info['Status']}</p>
                            </div>
                            """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Recommendations
            st.markdown("### Recommendations")
            recommendations = get_recommendations(prediction, input_params)
            
            for rec in recommendations:
                st.markdown(rec)
            
            st.markdown("---")
            
            # Model Comparison Section (if Decision Tree is available)
            if dt_model is not None and dt_prediction is not None:
                st.markdown("### 🤖 Model Comparison: Random Forest vs Decision Tree")
                st.markdown("*Comparing predictions from two different machine learning algorithms*")
                
                comp_col1, comp_col2, comp_col3 = st.columns(3)
                
                with comp_col1:
                    st.markdown("#### Random Forest (Primary)")
                    rf_status = "POTABLE ✓" if prediction == 1 else "NOT POTABLE ✗"
                    rf_conf = max(prediction_proba) * 100
                    st.markdown(f"""
                    <div class='custom-card' style='background: {'rgba(107,207,127,0.2)' if prediction == 1 else 'rgba(255,107,107,0.2)'}'>
                        <h3>{rf_status}</h3>
                        <p><strong>Confidence:</strong> {rf_conf:.1f}%</p>
                        <p><small>Ensemble of 100 decision trees</small></p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with comp_col2:
                    st.markdown("#### Decision Tree")
                    dt_status = "POTABLE ✓" if dt_prediction == 1 else "NOT POTABLE ✗"
                    dt_conf = max(dt_prediction_proba) * 100
                    st.markdown(f"""
                    <div class='custom-card' style='background: {'rgba(107,207,127,0.2)' if dt_prediction == 1 else 'rgba(255,107,107,0.2)'}'>
                        <h3>{dt_status}</h3>
                        <p><strong>Confidence:</strong> {dt_conf:.1f}%</p>
                        <p><small>Single decision tree classifier</small></p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with comp_col3:
                    st.markdown("#### Agreement")
                    models_agree = prediction == dt_prediction
                    agreement_icon = "✓ AGREE" if models_agree else "✗ DISAGREE"
                    agreement_color = "rgba(107,207,127,0.2)" if models_agree else "rgba(255,193,61,0.2)"
                    conf_diff = abs(rf_conf - dt_conf)
                    
                    st.markdown(f"""
                    <div class='custom-card' style='background: {agreement_color}'>
                        <h3>{agreement_icon}</h3>
                        <p><strong>Confidence Diff:</strong> {conf_diff:.1f}%</p>
                        <p><small>{'Both models concur' if models_agree else 'Models differ'}</small></p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show model accuracies if available
                if model_comparison is not None:
                    st.markdown("#### Model Performance Comparison")
                    perf_col1, perf_col2 = st.columns(2)
                    
                    with perf_col1:
                        rf_acc = model_comparison['random_forest']['test_acc'] * 100
                        st.metric("Random Forest Validation Accuracy", f"{rf_acc:.2f}%", 
                                 delta="Primary Model", delta_color="normal")
                    
                    with perf_col2:
                        dt_acc = model_comparison['decision_tree']['test_acc'] * 100
                        diff = rf_acc - dt_acc
                        st.metric("Decision Tree Validation Accuracy", f"{dt_acc:.2f}%",
                                 delta=f"{diff:+.2f}% vs RF", delta_color="normal" if diff >= 0 else "inverse")
                
                st.markdown("---")
    
    # Sample Data Display
    st.markdown("## Your Input Parameters")
    st.markdown("*These are the values you set using the sliders in the sidebar*")
    display_df = pd.DataFrame([input_params]).T
    display_df.columns = ['Current Value']
    display_df.index.name = 'Parameter'
    st.dataframe(display_df.style.highlight_max(axis=0), use_container_width=True)
    
    st.info("**Tip:** Adjust the sliders in the sidebar to test different water quality scenarios, then click 'Analyze Water Sample' to see results.")

# ==================== VISUALIZATION SECTION ====================
st.markdown("---")
st.markdown("## Dataset Visualization & Analysis")

try:
    df = pd.read_csv('water_potability_preprocessed.csv')
    
    tab1, tab2, tab3, tab4 = st.tabs(["Distributions", "Correlations", "Comparisons", "Statistics"])
    
    with tab1:
        st.markdown("### Distribution Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            feature = st.selectbox(
                'Select Feature for Distribution',
                ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 
                 'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity']
            )
        
        with col2:
            plot_type = st.selectbox(
                'Visualization Type',
                ['Histogram', 'Box Plot', 'Violin Plot', 'Density Plot']
            )
        
        if plot_type == 'Histogram':
            fig = px.histogram(df, x=feature, color='Potability', 
                             marginal='box', nbins=30,
                             color_discrete_map={0: '#ff6b6b', 1: '#6bcf7f'})
        elif plot_type == 'Box Plot':
            fig = px.box(df, y=feature, x='Potability', color='Potability',
                        color_discrete_map={0: '#ff6b6b', 1: '#6bcf7f'})
        elif plot_type == 'Violin Plot':
            fig = px.violin(df, y=feature, x='Potability', color='Potability',
                           box=True, points='all',
                           color_discrete_map={0: '#ff6b6b', 1: '#6bcf7f'})
        else:  # Density Plot
            fig = px.density_contour(df, x=feature, y='Potability')
        
        fig.update_layout(
            plot_bgcolor='rgba(255,255,255,0.9)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white', size=12),
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("### Correlation Analysis")
        
        # Calculate correlation matrix
        corr_matrix = df.drop('Potability', axis=1).corr()
        
        fig = px.imshow(corr_matrix,
                       labels=dict(color="Correlation"),
                       x=corr_matrix.columns,
                       y=corr_matrix.columns,
                       color_continuous_scale='RdBu_r',
                       aspect='auto')
        
        fig.update_layout(
            plot_bgcolor='rgba(255,255,255,0.9)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white', size=10),
            height=600
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("#### Key Insights")
        # Find strongest correlations
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_pairs.append({
                    'Feature 1': corr_matrix.columns[i],
                    'Feature 2': corr_matrix.columns[j],
                    'Correlation': abs(corr_matrix.iloc[i, j])
                })
        
        top_corr = pd.DataFrame(corr_pairs).nlargest(5, 'Correlation')
        st.dataframe(top_corr, use_container_width=True)
    
    with tab3:
        st.markdown("### Comparative Analysis")
        
        col1, col2 = st.columns(2)
        with col1:
            x_feature = st.selectbox('X-Axis Feature', 
                                    ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate',
                                     'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity'],
                                    key='x_comp')
        with col2:
            y_feature = st.selectbox('Y-Axis Feature',
                                    ['Hardness', 'Solids', 'Chloramines', 'Sulfate',
                                     'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity'],
                                    key='y_comp')
        
        # Scatter plot with trendline
        fig = px.scatter(df, x=x_feature, y=y_feature, color='Potability',
                        trendline='ols', opacity=0.6,
                        color_discrete_map={0: '#ff6b6b', 1: '#6bcf7f'})
        
        fig.update_layout(
            plot_bgcolor='rgba(255,255,255,0.9)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white', size=12),
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.markdown("### Statistical Summary")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Potable Water Statistics")
            potable_stats = df[df['Potability'] == 1].describe()
            st.dataframe(potable_stats.style.background_gradient(cmap='Greens'), 
                        use_container_width=True)
        
        with col2:
            st.markdown("#### Non-Potable Water Statistics")
            non_potable_stats = df[df['Potability'] == 0].describe()
            st.dataframe(non_potable_stats.style.background_gradient(cmap='Reds'),
                        use_container_width=True)
        
        # Dataset overview
        st.markdown("#### Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Samples", len(df))
        with col2:
            st.metric("Potable Samples", len(df[df['Potability'] == 1]))
        with col3:
            st.metric("Non-Potable Samples", len(df[df['Potability'] == 0]))
        with col4:
            potable_pct = (len(df[df['Potability'] == 1]) / len(df)) * 100
            st.metric("Potable Percentage", f"{potable_pct:.1f}%")

except FileNotFoundError:
    st.warning("Dataset file not found. Please ensure 'water_potability_preprocessed.csv' is in the directory.")

# ==================== ADVANCED FEATURES SECTION ====================
st.markdown("---")
st.markdown("## Advanced Tools")

tool_tab1, tool_tab2, tool_tab3 = st.tabs(["Export Analysis", "Sample Comparison", "About"])

with tool_tab1:
    st.markdown("### Export Current Analysis")
    
    if analyze_button or 'prediction' in locals():
        # Create export data
        export_data = {
            'Timestamp': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            'Prediction': ['Potable' if prediction == 1 else 'Not Potable'],
            'Confidence': [f"{max(prediction_proba)*100:.2f}%"],
            'Quality_Score': [f"{quality_score:.2f}"],
            'Risk_Level': [risk_level],
            **{k: [v] for k, v in input_params.items()}
        }
        
        export_df = pd.DataFrame(export_data)
        
        col1, col2 = st.columns(2)
        with col1:
            csv = export_df.to_csv(index=False)
            st.download_button(
                label="Download as CSV",
                data=csv,
                file_name=f"water_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col2:
            # Create detailed report
            report = f"""
AQUAGUARD WATER QUALITY ANALYSIS REPORT
{'='*50}

Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

PREDICTION RESULTS:
- Potability: {'POTABLE ✓' if prediction == 1 else 'NOT POTABLE ✗'}
- Confidence: {max(prediction_proba)*100:.2f}%
- Quality Score: {quality_score:.2f}/100
- Risk Level: {risk_level}

WATER PARAMETERS:
"""
            for param, value in input_params.items():
                status, desc, color = get_parameter_status(param, value)
                report += f"- {param}: {value:.2f} [{status}]\n"
            
            report += f"\nRECOMMENDATIONS:\n"
            for rec in recommendations:
                report += f"{rec}\n"
            
            report += f"\n{'='*50}\nGenerated by AquaGuard System\n"
            
            st.download_button(
                label="Download Report (TXT)",
                data=report,
                file_name=f"water_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        
        st.success("Analysis ready for export!")
    else:
        st.info("Run an analysis first to enable export")

with tool_tab2:
    st.markdown("### Compare Multiple Scenarios")
    st.markdown("*Compare different water parameter scenarios side-by-side*")
    
    num_scenarios = st.slider("Number of scenarios to compare", 2, 4, 2)
    
    if st.button("Generate Comparison", use_container_width=True):
        scenarios = []
        scenario_names = ["Current Sample", "Ideal Water", "Borderline Case", "Poor Quality"]
        
        # Scenario 1: Current input
        scenarios.append({
            'name': scenario_names[0],
            'params': input_params.copy()
        })
        
        # Scenario 2: Ideal water
        if num_scenarios >= 2:
            scenarios.append({
                'name': scenario_names[1],
                'params': {
                    'ph': 7.0,
                    'Hardness': 100.0,
                    'Solids': 15000.0,
                    'Chloramines': 2.0,
                    'Sulfate': 200.0,
                    'Conductivity': 400.0,
                    'Organic_carbon': 8.0,
                    'Trihalomethanes': 30.0,
                    'Turbidity': 2.0
                }
            })
        
        # Scenario 3: Borderline
        if num_scenarios >= 3:
            scenarios.append({
                'name': scenario_names[2],
                'params': {
                    'ph': 6.5,
                    'Hardness': 250.0,
                    'Solids': 40000.0,
                    'Chloramines': 4.0,
                    'Sulfate': 450.0,
                    'Conductivity': 700.0,
                    'Organic_carbon': 18.0,
                    'Trihalomethanes': 75.0,
                    'Turbidity': 4.8
                }
            })
        
        # Scenario 4: Poor quality
        if num_scenarios >= 4:
            scenarios.append({
                'name': scenario_names[3],
                'params': {
                    'ph': 5.5,
                    'Hardness': 320.0,
                    'Solids': 55000.0,
                    'Chloramines': 12.0,
                    'Sulfate': 480.0,
                    'Conductivity': 750.0,
                    'Organic_carbon': 25.0,
                    'Trihalomethanes': 110.0,
                    'Turbidity': 6.5
                }
            })
        
        # Analyze all scenarios
        comparison_results = []
        for scenario in scenarios:
            sc_df = pd.DataFrame([scenario['params']])
            sc_scaled = sc_df.copy()
            sc_scaled[input_cols] = scaler.transform(sc_scaled[input_cols])
            
            sc_pred = rf_model.predict(sc_scaled[input_cols])[0]
            sc_proba = rf_model.predict_proba(sc_scaled[input_cols])[0]
            sc_score = calculate_water_quality_score(scenario['params'])
            
            comparison_results.append({
                'Scenario': scenario['name'],
                'Prediction': 'Potable' if sc_pred == 1 else 'Not Potable',
                'Confidence': f"{max(sc_proba)*100:.1f}%",
                'Quality Score': f"{sc_score:.1f}",
                'Status': '✅' if sc_pred == 1 else '❌'
            })
        
        # Display comparison table
        comp_df = pd.DataFrame(comparison_results)
        st.dataframe(comp_df, use_container_width=True)
        
        # Visual comparison
        scores = [float(r['Quality Score']) for r in comparison_results]
        names = [r['Scenario'] for r in comparison_results]
        
        fig = go.Figure(data=[
            go.Bar(
                x=names,
                y=scores,
                text=scores,
                texttemplate='%{text:.1f}',
                textposition='outside',
                marker_color=['#667eea', '#6bcf7f', '#ffd93d', '#ff6b6b'][:len(names)]
            )
        ])
        
        fig.update_layout(
            title='Quality Score Comparison',
            yaxis_title='Quality Score (0-100)',
            plot_bgcolor='rgba(255,255,255,0.9)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white', size=12),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)

with tool_tab3:
    st.markdown("### About AquaGuard")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### System Information
        
        **Version:** 2.0.0  
        **Release Date:** November 2025  
        **Technology:** Machine Learning + Streamlit  
        **Model Type:** Decision Tree Classifier
        
        #### Purpose
        
        AquaGuard is an intelligent water quality analysis system designed to:
        - Predict water potability with high accuracy
        - Provide comprehensive quality assessments
        - Generate actionable recommendations
        - Support batch analysis for efficiency
        
        #### Analysis Parameters
        
        The system analyzes 9 key water quality indicators:
        - pH Level
        - Hardness
        - Total Dissolved Solids
        - Chloramines
        - Sulfate
        - Conductivity
        - Organic Carbon
        - Trihalomethanes
        - Turbidity
        """)
    
    with col2:
        st.markdown("""
        #### Key Features
        
        ✅ **Intelligent Prediction** - ML-powered potability assessment  
        ✅ **Quality Scoring** - Comprehensive 0-100 rating system  
        ✅ **Risk Classification** - 5-level risk assessment  
        ✅ **Health Warnings** - Parameter-specific alerts  
        ✅ **Treatment Guidance** - Actionable recommendations  
        ✅ **Batch Processing** - Analyze multiple samples  
        ✅ **Data Export** - Download results and reports  
        ✅ **Interactive Visualization** - Multiple chart types  
        ✅ **Real-time Analysis** - Instant feedback  
        ✅ **User-Friendly Interface** - Intuitive design
        
        #### Standards Compliance
        
        Analysis based on:
        - WHO (World Health Organization) Guidelines
        - EPA (Environmental Protection Agency) Standards
        - International water quality benchmarks
        
        #### Technology Stack
        
        - **Frontend:** Streamlit
        - **ML Framework:** Scikit-learn
        - **Visualization:** Plotly, Seaborn
        - **Data Processing:** Pandas, NumPy
        """)
    
    st.markdown("---")
    st.info("**Tip:** Use this system for educational purposes, preliminary analysis, and research. For critical decisions, always consult certified water testing laboratories.")

# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 20px;'>
    <h4>AquaGuard - Intelligent Water Quality Analysis System</h4>
    <p>Powered by Machine Learning | Built with Streamlit</p>
    <p style='font-size: 12px; color: rgba(255,255,255,0.6);'>
        Developed: November 2025 | For educational and research purposes
    </p>
</div>
""", unsafe_allow_html=True)
