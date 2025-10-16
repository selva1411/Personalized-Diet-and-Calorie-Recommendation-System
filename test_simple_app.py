"""
Test script for the simple diet recommendation app
"""

import requests
import time

def test_app():
    """Test if the simple app is working"""
    try:
        # Test if the main page loads
        print("Testing if the main page loads...")
        response = requests.get('http://127.0.0.1:5000', timeout=10)
        print(f"Main page status code: {response.status_code}")
        
        if response.status_code == 200:
            print("✓ Main page loads successfully")
        else:
            print(f"✗ Main page failed with status code: {response.status_code}")
            
        # Test the recommendation API
        print("\nTesting the recommendation API...")
        test_data = {
            "age": "30",
            "gender": "Male",
            "height": "170",
            "weight": "70",
            "chronic_disease": "None",
            "blood_pressure_systolic": "120",
            "blood_pressure_diastolic": "80",
            "cholesterol_level": "200",
            "blood_sugar_level": "100",
            "genetic_risk_factor": "No",
            "allergies": "None",
            "daily_steps": "8000",
            "exercise_frequency": "3",
            "sleep_hours": "8",
            "alcohol_consumption": "No",
            "smoking_habit": "No",
            "dietary_habits": "Regular",
            "preferred_cuisine": "Mediterranean",
            "food_aversions": "None",
            "country": "Greece"
        }
        
        api_response = requests.post(
            'http://127.0.0.1:5000/api/get_recommendation',
            json=test_data,
            headers={'Content-Type': 'application/json'},
            timeout=30
        )
        
        print(f"API status code: {api_response.status_code}")
        
        if api_response.status_code == 200:
            result = api_response.json()
            print(f"API success: {result.get('success', False)}")
            
            if result.get('success'):
                print("✓ API returns successful response")
                
                # Check if we have recommendations
                recommendations = result.get('recommendations', {})
                if recommendations:
                    print("✓ Recommendations generated successfully")
                    
                    # Check for key components
                    print(f"Calories: {recommendations.get('Recommended_Calories', 'N/A')}")
                    print(f"Protein: {recommendations.get('Recommended_Protein', 'N/A')}g")
                    print(f"Carbs: {recommendations.get('Recommended_Carbs', 'N/A')}g")
                    print(f"Fats: {recommendations.get('Recommended_Fats', 'N/A')}g")
                    print(f"BMI: {recommendations.get('BMI', 'N/A')}")
                    print(f"Disease Risk: {recommendations.get('Disease_Risk', 'N/A')}")
                    
                    # Check for meal plan
                    meal_plan = recommendations.get('Meal_Plan', [])
                    if isinstance(meal_plan, list) and len(meal_plan) > 0:
                        print(f"✓ Meal plan generated with {len(meal_plan)} meals")
                        print("Sample meals:")
                        for i, meal in enumerate(meal_plan[:3], 1):
                            print(f"  {i}. {meal}")
                    else:
                        print("⚠ Meal plan is empty or invalid")
                else:
                    print("✗ No recommendations in response")
            else:
                print(f"✗ API returned error: {result.get('error', 'Unknown error')}")
        else:
            print(f"✗ API request failed with status code: {api_response.status_code}")
            
    except requests.exceptions.ConnectionError as e:
        print(f"✗ Cannot connect to the application: {e}")
        print("Make sure the app is running on http://127.0.0.1:5000")
    except requests.exceptions.Timeout:
        print("✗ Request timed out")
    except Exception as e:
        print(f"✗ Error testing application: {e}")

if __name__ == "__main__":
    print("Testing the Simple Diet Recommendation System...")
    print("=" * 50)
    test_app()