"""
Web UI for Personalized Diet Recommendation System
==================================================

A Flask-based web interface for the diet recommendation system.
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import json
import os
from diet_recommendation_system import DietRecommendationSystem
import plotly.graph_objs as go
import plotly.utils
import plotly.express as px

app = Flask(__name__)

# Initialize and auto-train the diet recommendation system on startup
diet_system = DietRecommendationSystem()
try:
    diet_system.load_data()
    diet_system.preprocess_data()
    X_init, X_pca_init = diet_system.feature_engineering()
    diet_system.build_nutrition_prediction_models(X_init, X_pca_init)
    diet_system.build_disease_classification_models(X_init)
    diet_system.build_preference_clustering(X_init)
    diet_system.build_recommendation_engine(X_init)
    _ = diet_system.evaluate_system()
    print("Diet system initialized and trained at startup.")
except Exception as e:
    print(f"Startup initialization failed: {e}")

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/api/load_data', methods=['POST'])
def load_data():
    """Deprecated: Data loads at startup; return current stats."""
    try:
        stats = {
            'total_patients': len(diet_system.patient_data) if diet_system.patient_data is not None else 0,
            'features': len(diet_system.patient_data.columns) if diet_system.patient_data is not None else 0,
            'missing_values': int(diet_system.patient_data.isnull().sum().sum()) if diet_system.patient_data is not None else 0
        }
        return jsonify({'success': True, 'stats': stats, 'message': 'Data already loaded at startup'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/train_models', methods=['POST'])
def train_models():
    """Train all ML models"""
    try:
        # Feature engineering
        X, X_pca = diet_system.feature_engineering()
        
        # Build all models
        diet_system.build_nutrition_prediction_models(X, X_pca)
        diet_system.build_disease_classification_models(X)
        diet_system.build_preference_clustering(X)
        diet_system.build_recommendation_engine(X)
        
        # Evaluate system
        evaluation_results = diet_system.evaluate_system()
        
        return jsonify({'success': True, 'evaluation': evaluation_results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/get_recommendation', methods=['POST'])
def get_recommendation():
    """Get personalized diet recommendation"""
    try:
        data = request.json
        
        # Extract patient information in terms of model's original column names
        patient_info = {
            'Age': float(data.get('age', 30)),
            'Gender': data.get('gender', 'Male'),
            'Height_cm': float(data.get('height', 170)),
            'Weight_kg': float(data.get('weight', 70)),
            'BMI': float(data.get('weight', 70)) / ((float(data.get('height', 170)) / 100) ** 2),
            'Chronic_Disease': data.get('chronic_disease', 'None'),
            'Blood_Pressure_Systolic': float(data.get('blood_pressure_systolic', 120)),
            'Blood_Pressure_Diastolic': float(data.get('blood_pressure_diastolic', 80)),
            'Cholesterol_Level': float(data.get('cholesterol_level', 200)),
            'Blood_Sugar_Level': float(data.get('blood_sugar_level', 100)),
            'Genetic_Risk_Factor': data.get('genetic_risk_factor', 'No'),
            'Allergies': data.get('allergies', 'None'),
            'Daily_Steps': float(data.get('daily_steps', 8000)),
            'Exercise_Frequency': int(data.get('exercise_frequency', 3)),
            'Sleep_Hours': float(data.get('sleep_hours', 8)),
            'Alcohol_Consumption': data.get('alcohol_consumption', 'No'),
            'Smoking_Habit': data.get('smoking_habit', 'No'),
            'Dietary_Habits': data.get('dietary_habits', 'Regular'),
            'Preferred_Cuisine': data.get('preferred_cuisine', 'Western'),
            'Food_Aversions': data.get('food_aversions', 'None')
        }
        
        # Generate recommendations using the system's internal transformers
        recommendations = diet_system.generate_recommendations(patient_info)
        
        # Generate explanations
        explanations = diet_system.explain_recommendations(patient_info, recommendations)
        
        return jsonify({
            'success': True,
            'recommendations': recommendations,
            'explanations': explanations,
            'patient_info': patient_info
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/get_visualizations', methods=['POST'])
def get_visualizations():
    """Generate visualization data"""
    try:
        if diet_system.patient_data is None:
            return jsonify({'success': False, 'error': 'Data not loaded'})
        
        # BMI distribution
        bmi_data = diet_system.patient_data['BMI'].values
        
        # Disease distribution
        disease_counts = diet_system.patient_data['Chronic_Disease'].value_counts()
        
        # Age distribution
        age_data = diet_system.patient_data['Age'].values
        
        visualizations = {
            'bmi_distribution': bmi_data.tolist(),
            'disease_distribution': disease_counts.to_dict(),
            'age_distribution': age_data.tolist()
        }
        
        return jsonify({'success': True, 'visualizations': visualizations})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
