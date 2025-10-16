#!/usr/bin/env python3
"""
Test script for diet recommendation system
"""

from diet_recommendation_system import DietRecommendationSystem
import json

def test_recommendations():
    print("Testing Diet Recommendation System...")
    
    # Initialize system
    system = DietRecommendationSystem()
    
    # Load and initialize
    system.load_data()
    system.preprocess_data()
    X_init, X_pca_init = system.feature_engineering()
    system.build_nutrition_prediction_models(X_init, X_pca_init)
    system.build_disease_classification_models(X_init)
    system.build_preference_clustering(X_init)
    system.build_recommendation_engine(X_init)
    
    # Test patient data
    test_patient = {
        'Age': 30,
        'Gender': 'Male',
        'Height_cm': 175,
        'Weight_kg': 70,
        'BMI': 22.9,
        'Chronic_Disease': 'None',
        'Blood_Pressure_Systolic': 120,
        'Blood_Pressure_Diastolic': 80,
        'Cholesterol_Level': 180,
        'Blood_Sugar_Level': 90,
        'Genetic_Risk_Factor': 'No',
        'Allergies': 'None',
        'Daily_Steps': 8000,
        'Exercise_Frequency': 3,
        'Sleep_Hours': 7.5,
        'Alcohol_Consumption': 'No',
        'Smoking_Habit': 'No',
        'Dietary_Habits': 'Regular',
        'Caloric_Intake': 2000,
        'Protein_Intake': 80,
        'Carbohydrate_Intake': 250,
        'Fat_Intake': 70,
        'Preferred_Cuisine': 'Western',
        'Food_Aversions': 'None'
    }
    
    print("\nTest Patient Data:")
    for key, value in test_patient.items():
        print(f"  {key}: {value}")
    
    # Generate recommendations
    print("\nGenerating recommendations...")
    recommendations = system.generate_recommendations(test_patient)
    
    print("\nRecommendations:")
    for key, value in recommendations.items():
        print(f"  {key}: {value}")
    
    # Generate explanations
    print("\nGenerating explanations...")
    explanations = system.explain_recommendations(test_patient, recommendations)
    
    print("\nExplanations:")
    for key, value in explanations.items():
        print(f"  {key}: {value}")
    
    print("\nTest completed successfully!")

if __name__ == "__main__":
    test_recommendations()