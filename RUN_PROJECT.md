# How to Run the Personalized Diet Recommendation System

## 🚀 Option 1: Run the Simplified Version (Recommended - Faster Startup)

The simplified version provides all the core functionality with faster startup time.

1. **Run the Simplified Application**:
   ```bash
   python app_simple.py
   ```

2. **Access the Application**:
   Open your browser and go to `http://127.0.0.1:5000` or `http://localhost:5000`

3. **Use the System**:
   - Fill in the patient information form
   - Click "Get Personalized Recommendations"
   - View your personalized meal plan and nutrition recommendations

## 🚀 Option 2: Run the Full ML Version (Original Fixed Version)

This version uses the full machine learning models but takes longer to initialize.

1. **Run the Fixed Application**:
   ```bash
   python app_fixed.py
   ```

2. **Wait for Initialization**:
   The application will load and preprocess the data, which may take 2-5 minutes.

3. **Access the Web Interface**:
   Once you see the message "Running on http://0.0.0.0:5000", open your browser and navigate to:
   ```
   http://localhost:5000
   ```

## ✅ Features That Work

Both versions provide:

- ✅ Personalized nutrition recommendations (calories, protein, carbs, fats)
- ✅ Country-specific meal plans based on your preferences
- ✅ Disease risk assessment
- ✅ Interactive dashboard with health metrics
- ✅ Hydration tracker
- ✅ Data visualization
- ✅ Responsive web interface

## 🍽️ How to Use the Meal Recommendation Feature

1. **Fill in Patient Information**:
   - Enter your age, gender, height, and weight
   - Provide health metrics (blood pressure, cholesterol, blood sugar)
   - Specify lifestyle factors (daily steps, exercise frequency, sleep)
   - Select your preferred cuisine/country
   - Indicate any dietary restrictions or allergies

2. **Get Recommendations**:
   - Click the "Get Personalized Recommendations" button
   - Wait for the system to generate your personalized plan

3. **View Results**:
   - See your nutrition targets
   - View your personalized meal plan
   - Check your disease risk assessment
   - Monitor health metrics on the dashboard

## 🛠️ Troubleshooting

### If the Application Doesn't Start
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Check that no other application is using port 5000
- Try running the command prompt as administrator

### If the Web Page Doesn't Load
- Try `http://127.0.0.1:5000` instead of `http://localhost:5000`
- Check your firewall settings
- Make sure the application is still running in the terminal

### If Recommendations Don't Appear
- Ensure all required form fields are filled
- Check the browser's developer console for any error messages
- Refresh the page and try again

## 📁 Project Structure

```
├── app_simple.py             # Simplified Flask web application (faster startup)
├── app_fixed.py              # Fixed Flask web application (full ML models)
├── diet_recommendation_system.py  # Main ML system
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
3. Try the simplified version if the full version takes too long to start