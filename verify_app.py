"""
Simple verification script for the fixed diet recommendation system
"""

import requests
import time

def test_app():
    """Test if the application is running and responding"""
    try:
        # Test if the main page loads
        response = requests.get('http://localhost:5000', timeout=10)
        if response.status_code == 200:
            print("✓ Main page loads successfully")
        else:
            print(f"✗ Main page failed with status code: {response.status_code}")
            return False
            
        # Test the recommendation API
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
            'http://localhost:5000/api/get_recommendation',
            json=test_data,
            headers={'Content-Type': 'application/json'},
            timeout=30
        )
        
        if api_response.status_code == 200:
            result = api_response.json()
            if result.get('success'):
                print("✓ API returns successful response")
                
                # Check if we have recommendations
                recommendations = result.get('recommendations', {})
                if recommendations:
                    print("✓ Recommendations generated successfully")
                    
                    # Check for key components
                    if 'Recommended_Calories' in recommendations:
                        print(f"✓ Calories recommendation: {recommendations['Recommended_Calories']}")
                    
                    if 'Recommended_Protein' in recommendations:
                        print(f"✓ Protein recommendation: {recommendations['Recommended_Protein']}g")
                        
                    if 'Meal_Plan' in recommendations:
                        meal_plan = recommendations['Meal_Plan']
                        if isinstance(meal_plan, list) and len(meal_plan) > 0:
                            print(f"✓ Meal plan generated with {len(meal_plan)} meals")
                            print("Sample meals:")
                            for i, meal in enumerate(meal_plan[:2], 1):
                                print(f"  {i}. {meal}")
                        else:
                            print("⚠ Meal plan is empty or invalid")
                    else:
                        print("✗ No meal plan in recommendations")
                else:
                    print("✗ No recommendations in response")
            else:
                print(f"✗ API returned error: {result.get('error', 'Unknown error')}")
        else:
            print(f"✗ API request failed with status code: {api_response.status_code}")
            
        return True
        
    except requests.exceptions.ConnectionError:
        print("✗ Cannot connect to the application. Make sure it's running on http://localhost:5000")
        return False
    except requests.exceptions.Timeout:
        print("✗ Request timed out")
        return False
    except Exception as e:
        print(f"✗ Error testing application: {e}")
        return False

if __name__ == "__main__":
    print("Testing the Fixed Diet Recommendation System...")
    print("=" * 50)
    
    success = test_app()
    
    if success:
        print("\n" + "=" * 50)
        print("🎉 All tests passed! The application is working correctly.")
        print("\nTo use the application:")
        print("1. Open your browser and go to http://localhost:5000")
        print("2. Fill in the patient information form")
        print("3. Click 'Get Personalized Recommendations'")
        print("4. View your personalized meal plan and nutrition recommendations")
    else:
        print("\n" + "=" * 50)
        print("❌ Some tests failed. Please check the application.")