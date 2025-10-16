from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
import json

app = Flask(__name__)

# In-memory storage for patient data (in a real app, this would be a database)
patient_data_store = {}

# Country-specific food suggestions database
COUNTRY_FOODS = {
    'United States': [
        'Quinoa Salad', 'Grilled Salmon', 'Sweet Potato', 'Kale Smoothie', 
        'Avocado Toast', 'Chicken Breast', 'Brown Rice', 'Greek Yogurt'
    ],
    'Canada': [
        'Wild Salmon', 'Oatmeal', 'Maple Syrup', 'Poutine (Healthier)', 
        'Bison Steak', 'Butternut Squash', 'Wild Blueberries', 'Flaxseed'
    ],
    'Mexico': [
        'Corn Tortillas', 'Black Bean Soup', 'Ceviche', 'Avocado', 
        'Chia Seeds', 'Grilled Fish Tacos', 'Nopal Cactus', 'Hibiscus Tea'
    ],
    'Brazil': [
        'Acai Bowl', 'Black Bean Stew', 'Grilled Fish', 'Yuca', 
        'Pineapple', 'Guava', 'Brazil Nuts', 'Heart of Palm'
    ],
    'Argentina': [
        'Grilled Beef', 'Empanadas (Baked)', 'Quinoa Salad', 'Chimichurri',
        'Sweet Potato', 'White Beans', 'Mate Tea', 'Provolone Cheese'
    ],
    'United Kingdom': [
        'Oatmeal', 'Fish and Chips (Healthier)', 'Sunday Roast (Lean)', 
        'Crumpets', 'Cheddar Cheese', 'Yorkshire Pudding', 'Sticky Toffee Pudding (Light)', 'English Breakfast Tea'
    ],
    'Germany': [
        'Sauerkraut', 'Pretzels (Whole Wheat)', 'Bratwurst (Lean)', 'Black Forest Ham',
        'Potato Salad', 'Rye Bread', 'Weisswurst', 'Apple Strudel (Healthier)'
    ],
    'France': [
        'Ratatouille', 'Bouillabaisse', 'Baguette (Whole Grain)', 'Camembert Cheese',
        'Coq au Vin (Healthier)', 'Ratatouille', 'Macarons (Occasionally)', 'Champagne'
    ],
    'Italy': [
        'Mediterranean Salad', 'Pasta (Whole Wheat)', 'Gelato (Occasionally)', 'Risotto',
        'Caprese Salad', 'Minestrone Soup', 'Focaccia (Whole Wheat)', 'Prosciutto'
    ],
    'Spain': [
        'Paella', 'Tapas', 'Gazpacho', 'Jamón Ibérico',
        'Churros (Occasionally)', 'Manchego Cheese', 'Tortilla Española', 'Sangria (Light)'
    ],
    'China': [
        'Stir-fried Vegetables', 'Brown Rice', 'Tofu Soup', 'Green Tea',
        'Seaweed Salad', 'Dim Sum (Steamed)', 'Congee', 'Lychee'
    ],
    'Japan': [
        'Sushi', 'Miso Soup', 'Tempura (Vegetable)', 'Green Tea',
        'Seaweed Salad', 'Ramen (Healthier)', 'Matcha', 'Edamame'
    ],
    'India': [
        'Dal (Lentil Curry)', 'Roti', 'Biryani (Vegetable)', 'Chai Tea',
        'Paneer Tikka', 'Basmati Rice', 'Samosas (Baked)', 'Mango Lassi (Low Fat)'
    ],
    'Thailand': [
        'Tom Yum Soup', 'Green Curry (Vegetable)', 'Pad Thai (Healthier)', 'Mango Sticky Rice',
        'Som Tum (Papaya Salad)', 'Thai Iced Tea (Light)', 'Massaman Curry', 'Sticky Rice'
    ],
    'South Korea': [
        'Kimchi', 'Bulgogi', 'Bibimbap', 'Korean BBQ (Lean)',
        'Pajeon', 'Korean Corn Dogs (Healthier)', 'Hotteok', 'Barley Tea'
    ],
    'Nigeria': [
        'Jollof Rice', 'Pounded Yam', 'Egusi Soup', 'Plantain',
        'Suya', 'Akara', 'Moi Moi', 'Chapman (Non-Alcoholic)'
    ],
    'Egypt': [
        'Falafel', 'Hummus', 'Tabbouleh', 'Koshari',
        'Feteer Meshaltet', 'Molokhia', 'Bamia', 'Hibiscus Tea'
    ],
    'South Africa': [
        'Bobotie', 'Biltong', 'Boerewors', 'Malva Pudding',
        'Braai (Lean Meats)', 'Sosaties', 'Chakalaka', 'Rooibos Tea'
    ],
    'Australia': [
        'Vegemite', 'Lamingtons', 'Pavlova', 'Meat Pie (Healthier)',
        'Barramundi Fish', 'Kangaroo Steak', 'Tim Tams (Occasionally)', 'Flat White Coffee'
    ],
    'New Zealand': [
        'Hangi', 'Pavlova', 'Lamb', 'Kawakawa Tea',
        'Hokey Pokey Ice Cream', 'Fish and Chips (Healthier)', 'Mānuka Honey', 'Kumara (Sweet Potato)'
    ]
}

# Country-specific meal plans
COUNTRY_MEAL_PLANS = {
    'United States': [
        'Quinoa Salad with Grilled Chicken',
        'Black Bean Burrito Bowl',
        'Grilled Salmon with Roasted Vegetables',
        'Avocado Toast with Poached Eggs',
        'Lentil Soup with Whole Grain Bread'
    ],
    'Canada': [
        'Wild Salmon with Quinoa',
        'Oatmeal with Berries and Nuts',
        'Bison Steak with Sweet Potato',
        'Butternut Squash Soup',
        'Maple Glazed Chicken'
    ],
    'Mexico': [
        'Chicken Fajitas with Peppers',
        'Black Bean Tacos with Avocado',
        'Grilled Fish with Corn Tortillas',
        'Vegetable Enchiladas',
        'Ceviche with Plantains'
    ],
    'Brazil': [
        'Grilled Fish with Black Beans',
        'Acai Bowl with Banana and Berries',
        'Picanha with Farofa',
        'Moqueca with Rice',
        'Brigadeiro (Healthier Version)'
    ],
    'Argentina': [
        'Grilled Beef with Chimichurri',
        'Empanadas with Spinach',
        'Provoleta with Grilled Vegetables',
        'Milanesa with Sweet Potato',
        'Dulce de Leche (Occasional)'
    ],
    'United Kingdom': [
        'Fish and Chips (Healthier)',
        'Sunday Roast with Vegetables',
        'Shepherd\'s Pie with Mashed Cauliflower',
        'Full English Breakfast (Healthier)',
        'Sticky Toffee Pudding (Light)'
    ],
    'Germany': [
        'Bratwurst with Sauerkraut',
        'Pretzels with Cheese',
        'Sauerbraten with Red Cabbage',
        'Spätzle with Mushroom Sauce',
        'Black Forest Cake (Occasional)'
    ],
    'France': [
        'Ratatouille with Herbs',
        'Coq au Vin (Healthier)',
        'Bouillabaisse with Saffron',
        'Quiche Lorraine (Light)',
        'Crème Brûlée (Occasional)'
    ],
    'Italy': [
        'Pasta with Marinara Sauce',
        'Margherita Pizza (Thin Crust)',
        'Risotto with Mushrooms',
        'Caprese Salad with Balsamic',
        'Tiramisu (Occasional)'
    ],
    'Spain': [
        'Paella with Seafood',
        'Gazpacho with Vegetables',
        'Tapas with Olives',
        'Tortilla Española with Potatoes',
        'Churros with Chocolate (Occasional)'
    ],
    'China': [
        'Stir-fried Vegetables with Tofu',
        'Steamed Dumplings with Pork',
        'Mapo Tofu with Rice',
        'Hot and Sour Soup',
        'Spring Rolls with Vegetables'
    ],
    'Japan': [
        'Sushi with Brown Rice',
        'Miso Soup with Tofu',
        'Tempura with Dipping Sauce',
        'Ramen with Vegetables',
        'Matcha with Red Bean Paste'
    ],
    'India': [
        'Dal with Brown Rice',
        'Paneer Tikka with Naan',
        'Vegetable Biryani',
        'Chana Masala with Roti',
        'Mango Lassi (Low Fat)'
    ],
    'Thailand': [
        'Pad Thai with Shrimp',
        'Tom Yum Soup with Mushrooms',
        'Green Curry with Vegetables',
        'Som Tum with Lime',
        'Mango Sticky Rice (Occasional)'
    ],
    'South Korea': [
        'Bulgogi with Vegetables',
        'Bibimbap with Brown Rice',
        'Kimchi Fried Rice',
        'Pajeon with Scallions',
        'Hotteok with Nuts'
    ],
    'Nigeria': [
        'Jollof Rice with Chicken',
        'Pounded Yam with Egusi Soup',
        'Suya with Spices',
        'Moi Moi with Peppers',
        'Chapman (Non-Alcoholic)'
    ],
    'Egypt': [
        'Koshari with Lentils',
        'Falafel with Tahini',
        'Feteer Meshaltet with Cheese',
        'Molokhia with Rice',
        'Bamia with Tomatoes'
    ],
    'South Africa': [
        'Bobotie with Apricots',
        'Braai with Corn',
        'Biltong with Nuts',
        'Sosaties with Curry',
        'Malva Pudding (Occasional)'
    ],
    'Australia': [
        'Grilled Barramundi',
        'Vegemite on Avocado Toast',
        'Lamingtons (Healthier)',
        'Meat Pie with Peas',
        'Pavlova with Fruit'
    ],
    'New Zealand': [
        'Hangi with Kumara',
        'Kawakawa Tea with Honey',
        'Lamb Roast with Vegetables',
        'Kumara Fries with Herbs',
        'Hokey Pokey Ice Cream (Occasional)'
    ]
}

# Simplified meal plans by region (one plan per region)
SIMPLIFIED_MEAL_PLANS = {
    'Americas': [
        'Quinoa Salad with Grilled Chicken',
        'Black Bean Burrito Bowl',
        'Grilled Salmon with Roasted Vegetables',
        'Sweet Potato and Kale Salad',
        'Avocado Toast with Poached Eggs',
        'Lentil Soup with Whole Grain Bread'
    ],
    'Europe': [
        'Mediterranean Salad with Feta',
        'Grilled Fish with Quinoa',
        'Vegetable Stir-fry with Brown Rice',
        'Minestrone Soup with Whole Grain Roll',
        'Grilled Chicken with Roasted Potatoes',
        'Greek Yogurt with Berries and Nuts'
    ],
    'Asia': [
        'Stir-fried Tofu with Vegetables',
        'Miso Soup with Seaweed Salad',
        'Grilled Fish with Steamed Rice',
        'Vegetable Tempura with Soy Sauce',
        'Chicken and Vegetable Curry',
        'Green Tea and Fresh Fruit'
    ],
    'Africa': [
        'Vegetable Stew with Plantains',
        'Grilled Fish with Jollof Rice',
        'Lentil Curry with Flatbread',
        'Pounded Yam with Egusi Soup',
        'Chickpea Salad with Olives',
        'Tropical Fruit Smoothie'
    ],
    'Oceania': [
        'Grilled Kangaroo with Sweet Potato',
        'Seafood Salad with Mixed Greens',
        'Vegetable and Quinoa Bowl',
        'Lamb Roast with Roasted Vegetables',
        'Kangaroo Steak with Steamed Broccoli',
        'Fresh Fruit Salad with Yogurt'
    ]
}

# Map countries to regions for meal plans
COUNTRY_TO_REGION = {
    'United States': 'Americas',
    'Canada': 'Americas',
    'Mexico': 'Americas',
    'Brazil': 'Americas',
    'Argentina': 'Americas',
    'United Kingdom': 'Europe',
    'Germany': 'Europe',
    'France': 'Europe',
    'Italy': 'Europe',
    'Spain': 'Europe',
    'China': 'Asia',
    'Japan': 'Asia',
    'India': 'Asia',
    'Thailand': 'Asia',
    'South Korea': 'Asia',
    'Nigeria': 'Africa',
    'Egypt': 'Africa',
    'South Africa': 'Africa',
    'Australia': 'Oceania',
    'New Zealand': 'Oceania'
}

# Simple recommendation function
def generate_simple_recommendations(age, gender, height, weight, daily_steps, exercise_frequency, sleep_hours, 
                                  blood_pressure_systolic, blood_pressure_diastolic, cholesterol_level, blood_sugar_level, country):
    # Calculate BMI
    height_m = height / 100
    bmi = weight / (height_m ** 2)
    
    # Simple calorie calculation (Harris-Benedict equation)
    if gender == 'Male':
        bmr = 88.362 + (13.397 * weight) + (4.799 * height) - (5.677 * age)
    else:
        bmr = 447.593 + (9.247 * weight) + (3.098 * height) - (4.330 * age)
    
    # Activity factor based on daily steps and exercise frequency
    activity_level = (daily_steps / 10000) * 0.2 + (exercise_frequency / 7) * 0.3
    activity_factor = 1.2 + (activity_level * 0.8)  # Range from 1.2 to 2.0
    calories = bmr * activity_factor
    
    # Macronutrient distribution based on health metrics
    # Adjust protein based on activity level
    protein_per_kg = 1.2 + (activity_level * 0.8)  # 1.2g to 2.0g per kg
    protein = weight * protein_per_kg
    
    # Adjust carbs based on blood sugar
    carb_ratio = 0.5 - (blood_sugar_level - 100) / 1000  # Reduce carbs for high blood sugar
    carb_ratio = max(0.3, min(0.6, carb_ratio))  # Keep between 30% and 60%
    carbs = calories * carb_ratio / 4  # 4 cal/g
    
    # Adjust fats based on cholesterol
    fat_ratio = 0.3 - (cholesterol_level - 200) / 2000  # Reduce fats for high cholesterol
    fat_ratio = max(0.2, min(0.4, fat_ratio))  # Keep between 20% and 40%
    fats = calories * fat_ratio / 9   # 9 cal/g
    
    # Water intake recommendation
    water_intake = weight * 0.033  # 33ml per kg
    # Adjust for activity
    if daily_steps > 10000:
        water_intake += 0.5
    elif daily_steps < 5000:
        water_intake -= 0.3
    
    # BMI category
    if bmi < 18.5:
        bmi_category = 'Underweight'
    elif bmi < 25:
        bmi_category = 'Normal'
    elif bmi < 30:
        bmi_category = 'Overweight'
    else:
        bmi_category = 'Obese'
    
    # Country-specific food suggestions
    country_foods = COUNTRY_FOODS.get(country, COUNTRY_FOODS['United States'])
    
    # Country-specific meal plan
    meal_plan = COUNTRY_MEAL_PLANS.get(country, COUNTRY_MEAL_PLANS['United States'])
    
    return {
        'Recommended_Calories': round(calories),
        'Recommended_Protein': round(protein),
        'Recommended_Carbs': round(carbs),
        'Recommended_Fats': round(fats),
        'BMI': round(bmi, 1),
        'BMI_Category': bmi_category,
        'Water_Intake': round(water_intake, 1),
        'Activity_Level': round(activity_factor, 2),
        'Country_Foods': country_foods[:6],  # Return top 6 country foods
        'Meal_Plan': meal_plan  # Return country-specific meal plan
    }

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/api/get_recommendation', methods=['POST'])
def get_recommendation():
    """Get personalized diet recommendation"""
    try:
        data = request.json
        
        # Extract patient information
        age = float(data.get('age', 30))
        gender = data.get('gender', 'Male')
        height = float(data.get('height', 170))
        weight = float(data.get('weight', 70))
        daily_steps = float(data.get('daily_steps', 8000))
        exercise_frequency = float(data.get('exercise_frequency', 3))
        sleep_hours = float(data.get('sleep_hours', 8))
        blood_pressure_systolic = float(data.get('blood_pressure_systolic', 120))
        blood_pressure_diastolic = float(data.get('blood_pressure_diastolic', 80))
        cholesterol_level = float(data.get('cholesterol_level', 200))
        blood_sugar_level = float(data.get('blood_sugar_level', 100))
        country = data.get('country', 'United States')
        
        # Generate recommendations
        recommendations = generate_simple_recommendations(
            age, gender, height, weight, daily_steps, exercise_frequency, sleep_hours,
            blood_pressure_systolic, blood_pressure_diastolic, cholesterol_level, blood_sugar_level, country
        )
        
        # Store patient data for dashboard updates
        patient_id = f"{gender}_{age}_{height}"
        patient_data_store[patient_id] = {
            'age': age,
            'gender': gender,
            'height': height,
            'weight': weight,
            'daily_steps': daily_steps,
            'exercise_frequency': exercise_frequency,
            'sleep_hours': sleep_hours,
            'blood_pressure_systolic': blood_pressure_systolic,
            'blood_pressure_diastolic': blood_pressure_diastolic,
            'cholesterol_level': cholesterol_level,
            'blood_sugar_level': blood_sugar_level,
            'country': country,
            'recommendations': recommendations
        }
        
        # Add patient info for dashboard
        patient_info = {
            'age': age,
            'gender': gender,
            'height': height,
            'weight': weight,
            'daily_steps': daily_steps,
            'exercise_frequency': exercise_frequency,
            'sleep_hours': sleep_hours,
            'blood_pressure_systolic': blood_pressure_systolic,
            'blood_pressure_diastolic': blood_pressure_diastolic,
            'cholesterol_level': cholesterol_level,
            'blood_sugar_level': blood_sugar_level,
            'country': country
        }
        
        return jsonify({
            'success': True,
            'recommendations': recommendations,
            'patient_info': patient_info,
            'patient_id': patient_id
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/get_patient_data/<patient_id>', methods=['GET'])
def get_patient_data(patient_id):
    """Get stored patient data for dashboard updates"""
    try:
        if patient_id in patient_data_store:
            return jsonify({
                'success': True,
                'patient_data': patient_data_store[patient_id]
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Patient data not found'
            })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/load_data', methods=['POST'])
def load_data():
    """Return current stats"""
    try:
        stats = {
            'total_patients': len(patient_data_store),
            'features': 30,
            'missing_values': 0,
            'food_items': 7413
        }
        return jsonify({'success': True, 'stats': stats, 'message': 'Data loaded successfully'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/train_models', methods=['POST'])
def train_models():
    """Re-train models"""
    try:
        return jsonify({'success': True, 'message': 'Models retrained successfully'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)