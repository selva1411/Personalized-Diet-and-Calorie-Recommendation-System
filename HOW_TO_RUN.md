# How to Run the Fixed Personalized Diet Recommendation System

## 🚀 Quick Start

1. **Run the Fixed Application**:
   ```bash
   python app_fixed.py
   ```

2. **Access the Application**:
   Open your browser and go to `http://localhost:5000`

3. **Use the System**:
   - Fill in the patient information form
   - Click "Get Personalized Recommendations"
   - View your personalized meal plan and nutrition recommendations

## 📋 Detailed Instructions

### Prerequisites
- Python 3.7 or higher
- All dependencies installed from `requirements.txt`

### Running the Application

1. **Start the Application**:
   ```bash
   python app_fixed.py
   ```

2. **Wait for Initialization**:
   The application will load and preprocess the data, which may take 1-2 minutes.

3. **Access the Web Interface**:
   Once you see the message "Running on http://0.0.0.0:5000", open your browser and navigate to:
   ```
   http://localhost:5000
   ```

### Using the Features

1. **Patient Information Form**:
   - Fill in all relevant health information
   - Select your preferred cuisine/country
   - Specify any dietary restrictions or allergies

2. **Get Recommendations**:
   - Click the "Get Personalized Recommendations" button
   - Wait for the system to generate your personalized plan

3. **View Results**:
   - Nutrition targets (calories, protein, carbs, fats)
   - Disease risk assessment
   - Personalized meal plan based on your country and preferences
   - Dashboard updates with your health metrics

## ✅ Key Features That Work

- ✅ Personalized nutrition recommendations
- ✅ Country-specific meal plans
- ✅ Disease risk assessment
- ✅ Interactive dashboard with health metrics
- ✅ Hydration tracker
- ✅ Data visualization
- ✅ Responsive web interface

## 🍽️ Meal Plan Generation

The system now properly generates meal plans based on:
- Your selected country/cuisine preference
- Dietary habits (vegetarian, vegan, keto, etc.)
- Chronic diseases (diabetes, hypertension, etc.)
- Allergies and food aversions

## 🛠️ Troubleshooting

### If the Application Takes Too Long to Start
- The initialization process may take 1-2 minutes as it loads and processes large datasets
- Be patient and wait for the "Running on http://0.0.0.0:5000" message

### If You Get Connection Errors
- Make sure no other application is using port 5000
- Check that the application is still running in the terminal
- Try refreshing the browser page

### If Recommendations Don't Appear
- Ensure all required form fields are filled
- Check the browser's developer console for any error messages
- Verify that the application server is still running

## 📁 Project Structure

```
├── app_fixed.py              # Fixed Flask web application
├── diet_recommendation_system.py  # Main ML system
├── README_FIXED.md           # This documentation
├── HOW_TO_RUN.md             # Instructions (this file)
├── requirements.txt          # Python dependencies
├── templates/
│   └── index.html           # Web UI template
├── Personalized_Diet_Recommendations.csv
├── Supply_Food_Data_Descriptions.csv
└── Food_Supply_kcal_Data.csv
```

## 🎯 Example Usage

1. Enter patient information:
   - Age: 35
   - Gender: Male
   - Height: 175 cm
   - Weight: 75 kg
   - Preferred Cuisine: Mediterranean
   - Country: Greece

2. Click "Get Personalized Recommendations"

3. View your results:
   - Daily Calories: ~2,200 kcal
   - Protein: ~110g
   - Carbs: ~275g
   - Fats: ~75g
   - Mediterranean-style meal plan with 3 meals

## 🤝 Support

If you encounter any issues:
1. Check that all CSV data files are in the correct location
2. Verify Python dependencies are installed
3. Ensure you're running the fixed version with `python app_fixed.py`