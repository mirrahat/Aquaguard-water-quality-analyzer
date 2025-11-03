"""
Batch Water Quality Prediction Module
Allows analysis of multiple water samples at once
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib as jb
from water_utils import WaterQualityAnalyzer, DataValidator

def batch_prediction_page():
    """
    Streamlit page for batch water sample prediction
    """
    st.markdown("## 📋 Batch Water Quality Analysis")
    st.markdown("Upload a CSV file with multiple water samples for simultaneous analysis")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="File should contain columns: ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity"
    )
    
    # Template download
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📥 Download Template CSV"):
            template_data = {
                'sample_id': ['Sample_1', 'Sample_2', 'Sample_3'],
                'ph': [7.0, 6.5, 8.0],
                'Hardness': [180.0, 200.0, 150.0],
                'Solids': [20000.0, 25000.0, 18000.0],
                'Chloramines': [7.0, 8.0, 6.0],
                'Sulfate': [300.0, 350.0, 280.0],
                'Conductivity': [400.0, 450.0, 380.0],
                'Organic_carbon': [12.0, 14.0, 10.0],
                'Trihalomethanes': [60.0, 70.0, 55.0],
                'Turbidity': [3.5, 4.0, 3.0]
            }
            template_df = pd.DataFrame(template_data)
            csv = template_df.to_csv(index=False)
            st.download_button(
                label="Download",
                data=csv,
                file_name="water_samples_template.csv",
                mime="text/csv"
            )
    
    if uploaded_file is not None:
        try:
            # Load data
            df = pd.read_csv(uploaded_file)
            
            st.success(f"✅ Successfully loaded {len(df)} water samples")
            
            # Display data preview
            with st.expander("📊 View Data Preview"):
                st.dataframe(df.head(10), use_container_width=True)
            
            # Validate data
            required_cols = ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate',
                           'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity']
            
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
                return
            
            # Process button
            if st.button("🔬 Analyze All Samples", use_container_width=True):
                with st.spinner("Analyzing water samples..."):
                    # Load model
                    model_data = jb.load("water_potability_predictor.joblib")
                    model = model_data['model']
                    scaler = model_data['scaler']
                    input_cols = model_data['input_cols']
                    
                    # Prepare data
                    df_input = df[required_cols].copy()
                    
                    # Scale features
                    df_scaled = df_input.copy()
                    df_scaled[input_cols] = scaler.transform(df_scaled[input_cols])
                    
                    # Make predictions
                    predictions = model.predict(df_scaled[input_cols])
                    prediction_probas = model.predict_proba(df_scaled[input_cols])
                    
                    # Calculate quality scores
                    quality_scores = []
                    for idx, row in df_input.iterrows():
                        params = row.to_dict()
                        score = WaterQualityAnalyzer.calculate_composite_score(params)
                        quality_scores.append(score)
                    
                    # Add results to dataframe
                    results_df = df.copy()
                    results_df['Prediction'] = ['Potable' if p == 1 else 'Not Potable' for p in predictions]
                    results_df['Confidence'] = [max(prob) * 100 for prob in prediction_probas]
                    results_df['Quality_Score'] = quality_scores
                    results_df['Risk_Level'] = [
                        WaterQualityAnalyzer.get_risk_level(score, pred)[0]
                        for score, pred in zip(quality_scores, predictions)
                    ]
                    
                    # Display summary statistics
                    st.markdown("### 📊 Analysis Summary")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        total = len(results_df)
                        st.metric("Total Samples", total)
                    
                    with col2:
                        potable = sum(predictions == 1)
                        st.metric("Potable", potable, f"{(potable/total)*100:.1f}%")
                    
                    with col3:
                        not_potable = sum(predictions == 0)
                        st.metric("Not Potable", not_potable, f"{(not_potable/total)*100:.1f}%")
                    
                    with col4:
                        avg_score = np.mean(quality_scores)
                        st.metric("Avg Quality Score", f"{avg_score:.1f}/100")
                    
                    st.markdown("---")
                    
                    # Visualizations
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Prediction distribution
                        fig1 = px.pie(
                            values=[potable, not_potable],
                            names=['Potable', 'Not Potable'],
                            title='Potability Distribution',
                            color_discrete_sequence=['#6bcf7f', '#ff6b6b']
                        )
                        fig1.update_layout(
                            plot_bgcolor='rgba(255,255,255,0.9)',
                            paper_bgcolor='rgba(0,0,0,0)',
                            font=dict(color='white')
                        )
                        st.plotly_chart(fig1, use_container_width=True)
                    
                    with col2:
                        # Quality score distribution
                        fig2 = px.histogram(
                            results_df,
                            x='Quality_Score',
                            nbins=20,
                            title='Quality Score Distribution',
                            color='Prediction',
                            color_discrete_map={'Potable': '#6bcf7f', 'Not Potable': '#ff6b6b'}
                        )
                        fig2.update_layout(
                            plot_bgcolor='rgba(255,255,255,0.9)',
                            paper_bgcolor='rgba(0,0,0,0)',
                            font=dict(color='white')
                        )
                        st.plotly_chart(fig2, use_container_width=True)
                    
                    # Risk level distribution
                    risk_counts = results_df['Risk_Level'].value_counts()
                    fig3 = px.bar(
                        x=risk_counts.index,
                        y=risk_counts.values,
                        title='Risk Level Distribution',
                        labels={'x': 'Risk Level', 'y': 'Count'},
                        color=risk_counts.index,
                        color_discrete_map={
                            'Low': '#6bcf7f',
                            'Low-Medium': '#9ee5a3',
                            'Medium': '#ffd93d',
                            'Medium-High': '#ffb347',
                            'High': '#ff6b6b'
                        }
                    )
                    fig3.update_layout(
                        plot_bgcolor='rgba(255,255,255,0.9)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='white'),
                        showlegend=False
                    )
                    st.plotly_chart(fig3, use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Detailed results table
                    st.markdown("### 📋 Detailed Results")
                    
                    # Add color coding
                    def highlight_potability(row):
                        if row['Prediction'] == 'Potable':
                            return ['background-color: rgba(107, 207, 127, 0.3)'] * len(row)
                        else:
                            return ['background-color: rgba(255, 107, 107, 0.3)'] * len(row)
                    
                    styled_df = results_df.style.apply(highlight_potability, axis=1)
                    st.dataframe(styled_df, use_container_width=True)
                    
                    # Export results
                    st.markdown("### 💾 Export Results")
                    
                    csv_export = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv_export,
                        file_name="water_quality_analysis_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                    
                    # Flagged samples (high risk)
                    high_risk = results_df[results_df['Risk_Level'].isin(['High', 'Medium-High'])]
                    if len(high_risk) > 0:
                        st.markdown("### ⚠️ Flagged Samples (High Risk)")
                        st.dataframe(high_risk, use_container_width=True)
                        
                        st.warning(f"⚠️ {len(high_risk)} sample(s) require immediate attention!")
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.info("Please ensure your CSV file has the correct format and column names.")

if __name__ == "__main__":
    st.set_page_config(page_title="Batch Analysis", page_icon="📋", layout="wide")
    batch_prediction_page()
