"""
Configuration settings for AquaGuard Water Quality Analysis System
"""

# Application Settings
APP_CONFIG = {
    'title': 'AquaGuard - Water Quality Analyzer',
    'layout': 'wide',
    'version': '2.0.0'
}

# Color Themes
COLOR_THEMES = {
    'primary': {
        'gradient_start': '#667eea',
        'gradient_end': '#764ba2',
        'sidebar_start': '#2c3e50',
        'sidebar_end': '#34495e'
    },
    'status': {
        'success': '#6bcf7f',
        'warning': '#ffd93d',
        'error': '#ff6b6b',
        'info': '#4FC3F7'
    }
}

# Model Settings
MODEL_CONFIG = {
    'model_file': 'water_potability_predictor.joblib',
    'features': [
        'ph', 'Hardness', 'Solids', 'Chloramines', 
        'Sulfate', 'Conductivity', 'Organic_carbon', 
        'Trihalomethanes', 'Turbidity'
    ],
    'confidence_threshold': 0.75,
    'quality_score_weight': {
        'ph': 1.5,
        'Turbidity': 1.3,
        'Chloramines': 1.2,
        'Trihalomethanes': 1.2,
        'Sulfate': 1.0,
        'Organic_carbon': 1.0,
        'Hardness': 0.8,
        'Conductivity': 0.8,
        'Solids': 0.7
    }
}

# Parameter Display Names and Units
PARAMETER_INFO = {
    'ph': {
        'display_name': 'pH Level',
        'unit': '',
        'description': 'Measure of acidity or alkalinity'
    },
    'Hardness': {
        'display_name': 'Water Hardness',
        'unit': 'mg/L',
        'description': 'Calcium and magnesium content'
    },
    'Solids': {
        'display_name': 'Total Dissolved Solids',
        'unit': 'mg/L',
        'description': 'Measure of dissolved materials'
    },
    'Chloramines': {
        'display_name': 'Chloramines',
        'unit': 'mg/L',
        'description': 'Disinfectant level'
    },
    'Sulfate': {
        'display_name': 'Sulfate',
        'unit': 'mg/L',
        'description': 'Naturally occurring mineral'
    },
    'Conductivity': {
        'display_name': 'Electrical Conductivity',
        'unit': 'μS/cm',
        'description': 'Ability to conduct electricity'
    },
    'Organic_carbon': {
        'display_name': 'Total Organic Carbon',
        'unit': 'mg/L',
        'description': 'Organic matter content'
    },
    'Trihalomethanes': {
        'display_name': 'Trihalomethanes',
        'unit': 'μg/L',
        'description': 'Disinfection byproducts'
    },
    'Turbidity': {
        'display_name': 'Turbidity',
        'unit': 'NTU',
        'description': 'Water clarity measurement'
    }
}

# Slider Ranges (min, max, default, step)
SLIDER_RANGES = {
    'ph': (0.0, 14.0, 7.0, 0.1),
    'Hardness': (40.0, 350.0, 180.0, 1.0),
    'Solids': (0.0, 65000.0, 20000.0, 100.0),
    'Chloramines': (0.0, 15.0, 7.0, 0.1),
    'Sulfate': (100.0, 500.0, 300.0, 1.0),
    'Conductivity': (150.0, 800.0, 400.0, 10.0),
    'Organic_carbon': (0.0, 30.0, 12.0, 0.5),
    'Trihalomethanes': (0.0, 130.0, 60.0, 1.0),
    'Turbidity': (1.0, 7.0, 3.5, 0.1)
}

# Help Text for Parameters
PARAMETER_HELP = {
    'ph': 'pH scale ranges from 0-14. Values below 7 are acidic, 7 is neutral, and above 7 are alkaline. Ideal drinking water pH is between 6.5-8.5.',
    'Hardness': 'Water hardness is caused by dissolved calcium and magnesium. Measured in mg/L of calcium carbonate equivalent.',
    'Solids': 'Total dissolved solids (TDS) include inorganic salts and small amounts of organic matter. High TDS can affect taste.',
    'Chloramines': 'Chloramines are disinfectants used to treat drinking water. Safe levels are typically below 4 mg/L.',
    'Sulfate': 'Naturally occurring mineral found in rocks and soil. High levels can cause a laxative effect.',
    'Conductivity': 'Measures water\'s ability to conduct electricity. Higher conductivity usually indicates higher dissolved solids.',
    'Organic_carbon': 'Total organic carbon (TOC) measures the amount of carbon in organic compounds. High levels may support bacterial growth.',
    'Trihalomethanes': 'Byproducts formed when chlorine reacts with organic matter. Long-term exposure to high levels may pose health risks.',
    'Turbidity': 'Measures water clarity. Higher turbidity indicates more suspended particles and potential contamination.'
}

# Chart Configuration
CHART_CONFIG = {
    'default_height': 500,
    'color_scale': 'RdBu_r',
    'template': 'plotly_white',
    'font_size': 12,
    'show_legend': True
}

# Export Settings
EXPORT_CONFIG = {
    'csv_encoding': 'utf-8',
    'date_format': '%Y-%m-%d_%H-%M-%S',
    'include_timestamp': True
}

# Data Validation Rules
VALIDATION_RULES = {
    'max_batch_size': 1000,
    'required_columns': [
        'ph', 'Hardness', 'Solids', 'Chloramines',
        'Sulfate', 'Conductivity', 'Organic_carbon',
        'Trihalomethanes', 'Turbidity'
    ],
    'allow_missing': False
}

# Messages and Text
MESSAGES = {
    'welcome': 'Welcome to AquaGuard - Your intelligent water quality analysis companion',
    'loading': 'Loading model and analyzing data...',
    'success': 'Analysis completed successfully!',
    'error_model': 'Unable to load prediction model. Please check if the model file exists.',
    'error_file': 'Error reading file. Please ensure it\'s a valid CSV with correct columns.',
    'no_data': 'No data available for analysis.'
}

# Analysis Thresholds
THRESHOLDS = {
    'high_confidence': 0.80,
    'medium_confidence': 0.60,
    'excellent_quality': 80,
    'good_quality': 60,
    'acceptable_quality': 40
}
