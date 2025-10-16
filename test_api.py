import requests
import json

# Test data
test_data = {
    'age': 30,
    'gender': 'Male',
    'height': 170,
    'weight': 70,
    'chronic_disease': 'None',
    'blood_pressure_systolic': 120,
    'blood_pressure_diastolic': 80,
    'cholesterol_level': 200,
    'blood_sugar_level': 100,
    'genetic_risk_factor': 'No',
    'allergies': 'None',
    'daily_steps': 8000,
    'exercise_frequency': 3,
    'sleep_hours': 8,
    'alcohol_consumption': 'No',
    'smoking_habit': 'No',
    'dietary_habits': 'Regular',
    'preferred_cuisine': 'Western',
    'food_aversions': 'None'
}

# Send request
response = requests.post('http://localhost:5000/api/get_recommendation', json=test_data)
print("Status Code:", response.status_code)
print("Response:", response.json())