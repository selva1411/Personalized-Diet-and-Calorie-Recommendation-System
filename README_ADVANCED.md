# NutriSmart - Advanced Personalized Diet & Calorie Recommendation System

## Overview

NutriSmart is a state-of-the-art personalized diet and calorie recommendation system that leverages machine learning to provide tailored nutrition advice based on individual health profiles, lifestyle factors, and dietary preferences. This advanced system addresses the gaps identified in existing literature by incorporating adaptive learning, health condition management, cultural preferences, and explainable AI.

## Key Features

### 1. AI-Powered Personalization
- Machine learning algorithms analyze user data to provide personalized nutrition plans
- Adaptive learning system that improves recommendations based on user feedback
- Real-time adjustment to changing lifestyle and health conditions

### 2. Comprehensive Health Assessment
- BMI calculator and tracker with visual indicators
- Disease risk assessment for conditions like diabetes, hypertension, and heart disease
- Health risk scoring based on multiple biomarkers

### 3. Advanced Nutrition Tracking
- Daily calorie, protein, carbohydrate, and fat recommendations
- Macronutrient distribution visualization
- Meal planning with culturally appropriate options
- Food substitution suggestions based on dietary restrictions

### 4. Lifestyle Integration
- Activity level assessment based on daily steps and exercise frequency
- Sleep quality tracking and recommendations
- Hydration tracking with personalized water intake goals
- Alcohol and smoking habit considerations

### 5. Cultural & Dietary Preferences
- Support for multiple dietary habits (Vegetarian, Vegan, Keto, Mediterranean, etc.)
- Cuisine preferences from around the world
- Allergy and food aversion accommodations
- Regional food availability considerations

### 6. Explainable AI
- Clear explanations for all recommendations
- Transparent decision-making process
- Trust-building through understandable insights

## Literature Survey Implementation

This system incorporates findings from 16 research papers in the field:

### Adaptive Learning (Based on References 5 & 10)
- Reinforcement learning techniques to improve recommendations over time
- User feedback integration for continuous system enhancement

### Health Condition Management (Based on References 6 & 14)
- Specialized diets for diabetes, hypertension, heart disease, and other conditions
- Disease risk prediction models

### Cultural Preferences (Based on References 7 & 11)
- K-Means clustering for grouping users with similar preferences
- USDA nutrition database integration for comprehensive food information

### Explainable AI (Based on Reference 8)
- Clear explanations for all recommendations
- Transparency in decision-making process

### Nutritional Balance (Based on References 1 & 12)
- Optimization algorithms for balanced meal planning
- Micronutrient consideration alongside macronutrients

### Deficiency Prevention (Based on Reference 13)
- Vitamin and mineral deficiency prediction
- Targeted food recommendations to address nutritional gaps

## Technology Stack

- **Backend**: Python, Flask, Scikit-learn, Pandas, NumPy
- **Frontend**: HTML5, CSS3, Bootstrap 5, JavaScript
- **Machine Learning**: Random Forest, K-Means Clustering, Linear Regression
- **Visualization**: Plotly.js, Custom Dashboard Components

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd machine-learning-project
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   python app_simple.py
   ```

4. Access the application at `http://localhost:5000`

## Usage

1. **User Profile Creation**: Fill in your health and lifestyle information
2. **Health Assessment**: View your BMI, health risk score, and disease risk assessment
3. **Personalized Recommendations**: Receive tailored nutrition and calorie recommendations
4. **Meal Planning**: Get meal suggestions based on your preferences and nutritional needs
5. **Tracking**: Monitor your progress with the integrated dashboard
6. **Feedback**: Provide feedback to help the system learn and improve

## API Endpoints

- `POST /api/get_recommendation` - Get personalized diet recommendations
- `POST /api/load_data` - Load system statistics
- `POST /api/train_models` - Retrain machine learning models
- `POST /api/submit_feedback` - Submit user feedback for adaptive learning
- `POST /api/get_dashboard_data` - Get data for health dashboard

## Future Enhancements

1. Integration with wearable devices for real-time health data
2. Mobile application development
3. Advanced computer vision for food image recognition
4. Social features for community support
5. Integration with grocery delivery services
6. Advanced nutritional analysis using deep learning

## Research Gap Addressed

This system addresses the following gaps identified in the literature:

1. **Personalization**: Unlike generic diet apps, our system creates truly individualized plans
2. **Adaptability**: The system adjusts recommendations as lifestyle and health change
3. **Cultural Sensitivity**: Recommendations consider regional and cultural food preferences
4. **Explainability**: Clear explanations build user trust in AI recommendations
5. **Comprehensiveness**: Holistic approach considering nutrition, health, and lifestyle
6. **Privacy**: Secure handling of sensitive health data

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Research community for foundational work in personalized nutrition
- Open-source ML libraries and frameworks
- Healthcare professionals for domain expertise

---
**Built with  using Python, Machine Learning, and Modern Web Technologies**