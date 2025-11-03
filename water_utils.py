"""
Utility functions for water quality analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List

class WaterQualityAnalyzer:
    """
    A comprehensive analyzer for water quality assessment
    """
    
    # WHO and EPA guidelines for water quality
    WATER_STANDARDS = {
        'ph': {
            'min': 6.5,
            'max': 8.5,
            'optimal_min': 6.8,
            'optimal_max': 7.8,
            'unit': '',
            'name': 'pH Level'
        },
        'Hardness': {
            'min': 0,
            'max': 300,
            'optimal_min': 60,
            'optimal_max': 120,
            'unit': 'mg/L',
            'name': 'Water Hardness'
        },
        'Solids': {
            'min': 0,
            'max': 50000,
            'optimal_min': 10000,
            'optimal_max': 30000,
            'unit': 'mg/L',
            'name': 'Total Dissolved Solids'
        },
        'Chloramines': {
            'min': 0,
            'max': 4,
            'optimal_min': 0,
            'optimal_max': 2,
            'unit': 'mg/L',
            'name': 'Chloramine Content'
        },
        'Sulfate': {
            'min': 0,
            'max': 500,
            'optimal_min': 0,
            'optimal_max': 250,
            'unit': 'mg/L',
            'name': 'Sulfate Level'
        },
        'Conductivity': {
            'min': 0,
            'max': 800,
            'optimal_min': 200,
            'optimal_max': 600,
            'unit': 'μS/cm',
            'name': 'Electrical Conductivity'
        },
        'Organic_carbon': {
            'min': 0,
            'max': 20,
            'optimal_min': 0,
            'optimal_max': 10,
            'unit': 'mg/L',
            'name': 'Total Organic Carbon'
        },
        'Trihalomethanes': {
            'min': 0,
            'max': 80,
            'optimal_min': 0,
            'optimal_max': 40,
            'unit': 'μg/L',
            'name': 'Trihalomethanes'
        },
        'Turbidity': {
            'min': 0,
            'max': 5,
            'optimal_min': 0,
            'optimal_max': 1,
            'unit': 'NTU',
            'name': 'Water Turbidity'
        }
    }
    
    @staticmethod
    def assess_parameter(param_name: str, value: float) -> Dict[str, str]:
        """
        Assess a single water quality parameter
        
        Args:
            param_name: Name of the parameter
            value: Measured value
            
        Returns:
            Dictionary with assessment results
        """
        if param_name not in WaterQualityAnalyzer.WATER_STANDARDS:
            return {
                'status': 'Unknown',
                'level': 'gray',
                'message': 'No standards available for this parameter'
            }
        
        std = WaterQualityAnalyzer.WATER_STANDARDS[param_name]
        
        # Check if within optimal range
        if std['optimal_min'] <= value <= std['optimal_max']:
            return {
                'status': 'Optimal',
                'level': 'success',
                'message': f'Within optimal range ({std["optimal_min"]}-{std["optimal_max"]} {std["unit"]})',
                'score': 100
            }
        
        # Check if within safe range
        elif std['min'] <= value <= std['max']:
            deviation = min(
                abs(value - std['optimal_min']),
                abs(value - std['optimal_max'])
            )
            score = max(50, 100 - (deviation / std['max']) * 50)
            
            return {
                'status': 'Acceptable',
                'level': 'warning',
                'message': f'Within safe range ({std["min"]}-{std["max"]} {std["unit"]}) but not optimal',
                'score': score
            }
        
        # Outside safe range
        else:
            return {
                'status': 'Critical',
                'level': 'error',
                'message': f'Outside safe range! Should be {std["min"]}-{std["max"]} {std["unit"]}',
                'score': 0
            }
    
    @staticmethod
    def calculate_composite_score(parameters: Dict[str, float]) -> float:
        """
        Calculate overall water quality composite score
        
        Args:
            parameters: Dictionary of parameter names and values
            
        Returns:
            Composite score (0-100)
        """
        scores = []
        weights = {
            'ph': 1.5,
            'Turbidity': 1.3,
            'Chloramines': 1.2,
            'Trihalomethanes': 1.2,
            'Sulfate': 1.0,
            'Hardness': 0.8,
            'Conductivity': 0.8,
            'Organic_carbon': 1.0,
            'Solids': 0.7
        }
        
        total_weight = 0
        
        for param, value in parameters.items():
            if param in WaterQualityAnalyzer.WATER_STANDARDS:
                assessment = WaterQualityAnalyzer.assess_parameter(param, value)
                weight = weights.get(param, 1.0)
                scores.append(assessment['score'] * weight)
                total_weight += weight
        
        if total_weight == 0:
            return 0
        
        return sum(scores) / total_weight
    
    @staticmethod
    def generate_health_warnings(parameters: Dict[str, float]) -> List[str]:
        """
        Generate health warnings based on parameter values
        
        Args:
            parameters: Dictionary of parameter names and values
            
        Returns:
            List of warning messages
        """
        warnings = []
        
        # pH warnings
        if 'ph' in parameters:
            ph = parameters['ph']
            if ph < 6.5:
                warnings.append("⚠️ Low pH (acidic water) may corrode pipes and leach metals")
            elif ph > 8.5:
                warnings.append("⚠️ High pH (alkaline water) may cause scaling and bitter taste")
        
        # Turbidity warnings
        if 'Turbidity' in parameters and parameters['Turbidity'] > 5:
            warnings.append("⚠️ High turbidity may indicate contamination and interfere with disinfection")
        
        # Chloramines warnings
        if 'Chloramines' in parameters and parameters['Chloramines'] > 4:
            warnings.append("⚠️ Excessive chloramines may cause taste/odor issues")
        
        # Trihalomethanes warnings
        if 'Trihalomethanes' in parameters and parameters['Trihalomethanes'] > 80:
            warnings.append("🚨 CRITICAL: Trihalomethanes exceed safe limits - potential cancer risk")
        
        # Sulfate warnings
        if 'Sulfate' in parameters and parameters['Sulfate'] > 500:
            warnings.append("⚠️ High sulfate levels may cause laxative effects")
        
        # Hardness warnings
        if 'Hardness' in parameters:
            hardness = parameters['Hardness']
            if hardness > 300:
                warnings.append("⚠️ Very hard water may cause scale buildup")
            elif hardness < 60:
                warnings.append("ℹ️ Soft water may be corrosive to pipes")
        
        # Conductivity warnings
        if 'Conductivity' in parameters and parameters['Conductivity'] > 800:
            warnings.append("⚠️ High conductivity indicates elevated dissolved solids")
        
        # Organic carbon warnings
        if 'Organic_carbon' in parameters and parameters['Organic_carbon'] > 20:
            warnings.append("⚠️ High organic carbon may support bacterial growth")
        
        return warnings
    
    @staticmethod
    def suggest_treatment_methods(parameters: Dict[str, float]) -> List[str]:
        """
        Suggest water treatment methods based on parameters
        
        Args:
            parameters: Dictionary of parameter names and values
            
        Returns:
            List of treatment suggestions
        """
        treatments = []
        
        # pH adjustment
        if 'ph' in parameters:
            if parameters['ph'] < 6.5:
                treatments.append("📌 pH Adjustment: Add neutralizing filter or calcite")
            elif parameters['ph'] > 8.5:
                treatments.append("📌 pH Adjustment: Use acid injection or carbon filter")
        
        # Turbidity treatment
        if 'Turbidity' in parameters and parameters['Turbidity'] > 1:
            treatments.append("📌 Filtration: Install sediment filter or multimedia filter")
        
        # Chloramines removal
        if 'Chloramines' in parameters and parameters['Chloramines'] > 2:
            treatments.append("📌 Dechloramination: Use activated carbon filter or Vitamin C")
        
        # Trihalomethanes removal
        if 'Trihalomethanes' in parameters and parameters['Trihalomethanes'] > 40:
            treatments.append("📌 Advanced Treatment: Granular activated carbon or reverse osmosis")
        
        # Hardness treatment
        if 'Hardness' in parameters and parameters['Hardness'] > 120:
            treatments.append("📌 Water Softening: Install ion exchange softener")
        
        # Sulfate removal
        if 'Sulfate' in parameters and parameters['Sulfate'] > 250:
            treatments.append("📌 Sulfate Removal: Use reverse osmosis or distillation")
        
        # High TDS
        if 'Solids' in parameters and parameters['Solids'] > 30000:
            treatments.append("📌 TDS Reduction: Reverse osmosis system recommended")
        
        if not treatments:
            treatments.append("✅ No specific treatment required - maintain regular monitoring")
        
        return treatments
    
    @staticmethod
    def classify_water_hardness(hardness: float) -> str:
        """
        Classify water based on hardness level
        
        Args:
            hardness: Hardness value in mg/L
            
        Returns:
            Classification string
        """
        if hardness < 60:
            return "Soft"
        elif hardness < 120:
            return "Moderately Hard"
        elif hardness < 180:
            return "Hard"
        else:
            return "Very Hard"
    
    @staticmethod
    def get_risk_level(score: float, prediction: int) -> Tuple[str, str]:
        """
        Determine risk level based on score and prediction
        
        Args:
            score: Water quality score
            prediction: Model prediction (0 or 1)
            
        Returns:
            Tuple of (risk_level, color_code)
        """
        if prediction == 1 and score >= 80:
            return ("Low", "success")
        elif prediction == 1 and score >= 60:
            return ("Low-Medium", "info")
        elif prediction == 1 and score < 60:
            return ("Medium", "warning")
        elif prediction == 0 and score >= 50:
            return ("Medium-High", "warning")
        else:
            return ("High", "error")


class DataValidator:
    """Validate water quality data inputs"""
    
    @staticmethod
    def validate_input(param_name: str, value: float) -> Tuple[bool, str]:
        """
        Validate a single input parameter
        
        Args:
            param_name: Name of parameter
            value: Value to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if param_name not in WaterQualityAnalyzer.WATER_STANDARDS:
            return True, ""
        
        std = WaterQualityAnalyzer.WATER_STANDARDS[param_name]
        
        # Check for reasonable bounds (allow some margin beyond standards)
        absolute_min = std['min'] - (std['max'] * 0.1)
        absolute_max = std['max'] * 1.5
        
        if value < absolute_min:
            return False, f"{param_name} value too low (minimum: {absolute_min:.2f})"
        
        if value > absolute_max:
            return False, f"{param_name} value too high (maximum: {absolute_max:.2f})"
        
        return True, ""
    
    @staticmethod
    def validate_batch(parameters: Dict[str, float]) -> Tuple[bool, List[str]]:
        """
        Validate multiple parameters
        
        Args:
            parameters: Dictionary of parameters
            
        Returns:
            Tuple of (all_valid, list_of_errors)
        """
        errors = []
        
        for param, value in parameters.items():
            is_valid, error = DataValidator.validate_input(param, value)
            if not is_valid:
                errors.append(error)
        
        return len(errors) == 0, errors
