"""
Personalized Diet Recommendation ML System
==========================================

A comprehensive machine learning system for personalized diet recommendations
using patient data, country-level food availability, and food category mappings.

System Components:
1. Data Integration and Preprocessing
2. Feature Engineering
3. Nutrition Target Prediction
4. Disease Risk Classification
5. Food Preference Modeling
6. Recommendation Generation
7. Explainability and Visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder, MinMaxScaler
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.feature_selection import RFE
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
import xgboost as xgb
import lightgbm as lgb
from mlxtend.frequent_patterns import apriori, association_rules
import shap
import lime
import lime.lime_tabular
import warnings
import os
warnings.filterwarnings('ignore')

class DietRecommendationSystem:
    def __init__(self):
        self.patient_data = None
        self.food_categories = None
        self.country_food_data = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.models = {}
        self.feature_importance = {}
        
    def load_data(self):
        """Load all datasets"""
        print("Loading datasets...")
        # Use more robust path handling
        base_path = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
        patient_data_path = os.path.join(base_path, 'Personalized_Diet_Recommendations.csv')
        food_categories_path = os.path.join(base_path, 'Supply_Food_Data_Descriptions.csv')
        country_food_data_path = os.path.join(base_path, 'Food_Supply_kcal_Data.csv')
        
        self.patient_data = pd.read_csv(patient_data_path)
        self.food_categories = pd.read_csv(food_categories_path)
        self.country_food_data = pd.read_csv(country_food_data_path)
        
        print(f"Patient data shape: {self.patient_data.shape}")
        print(f"Food categories shape: {self.food_categories.shape}")
        print(f"Country food data shape: {self.country_food_data.shape}")
        
    def preprocess_data(self):
        """Data preprocessing pipeline"""
        print("\n=== Data Preprocessing ===")
        
        # Handle missing values
        print("Handling missing values...")
        
        # For numerical columns - use KNN imputation
        numerical_cols = self.patient_data.select_dtypes(include=[np.number]).columns
        categorical_cols = self.patient_data.select_dtypes(include=['object']).columns

        # persist for inference time
        self.numerical_cols = list(numerical_cols)
        self.categorical_cols = [c for c in categorical_cols if c != 'Patient_ID']
        
        # KNN imputation for numerical data
        knn_imputer = KNNImputer(n_neighbors=5)
        self.patient_data[numerical_cols] = knn_imputer.fit_transform(self.patient_data[numerical_cols])
        
        # Mode imputation for categorical data
        mode_imputer = SimpleImputer(strategy='most_frequent')
        self.patient_data[categorical_cols] = mode_imputer.fit_transform(self.patient_data[categorical_cols])
        
        # Encode categorical variables
        print("Encoding categorical variables...")
        for col in categorical_cols:
            if col not in ['Patient_ID']:  # Skip ID column
                le = LabelEncoder()
                self.patient_data[col] = le.fit_transform(self.patient_data[col].astype(str))
                self.label_encoders[col] = le
        
        # Normalize numerical features
        print("Normalizing features...")
        self.patient_data[numerical_cols] = self.scaler.fit_transform(self.patient_data[numerical_cols])
        
        print("Data preprocessing completed!")
        
    def feature_engineering(self):
        """Extract health and lifestyle features"""
        print("\n=== Feature Engineering ===")
        
        # Create derived features
        print("Creating derived features...")
        
        # Health risk score based on multiple factors
        health_risk_features = ['BMI', 'Blood_Pressure_Systolic', 'Blood_Pressure_Diastolic', 
                               'Cholesterol_Level', 'Blood_Sugar_Level']
        
        # Calculate composite health score
        self.patient_data['Health_Risk_Score'] = (
            self.patient_data['BMI'] * 0.3 +
            self.patient_data['Blood_Pressure_Systolic'] * 0.2 +
            self.patient_data['Cholesterol_Level'] * 0.2 +
            self.patient_data['Blood_Sugar_Level'] * 0.3
        )
        
        # Activity level score
        self.patient_data['Activity_Score'] = (
            self.patient_data['Daily_Steps'] * 0.6 +
            self.patient_data['Exercise_Frequency'] * 0.4
        )
        
        # Lifestyle score
        self.patient_data['Lifestyle_Score'] = (
            self.patient_data['Sleep_Hours'] * 0.5 +
            (1 - self.patient_data['Alcohol_Consumption']) * 0.3 +
            (1 - self.patient_data['Smoking_Habit']) * 0.2
        )
        
        # Feature selection using RFE
        print("Performing feature selection with RFE...")
        
        # Prepare features for nutrition prediction
        feature_cols = [col for col in self.patient_data.columns 
                       if col not in ['Patient_ID', 'Recommended_Calories', 'Recommended_Protein', 
                                     'Recommended_Carbs', 'Recommended_Fats', 'Recommended_Meal_Plan']]
        
        X = self.patient_data[feature_cols]

        # persist for inference time
        self.feature_cols = list(feature_cols)
        
        # RFE for calorie prediction
        rfe_calories = RFE(estimator=RandomForestRegressor(n_estimators=100, random_state=42), n_features_to_select=15)
        rfe_calories.fit(X, self.patient_data['Recommended_Calories'])
        
        self.feature_importance['calories'] = dict(zip(feature_cols, rfe_calories.ranking_))
        
        # PCA for dimensionality reduction
        print("Applying PCA for dimensionality reduction...")
        pca = PCA(n_components=0.95)  # Retain 95% variance
        X_pca = pca.fit_transform(X)
        
        print(f"PCA reduced features from {X.shape[1]} to {X_pca.shape[1]} components")
        
        return X, X_pca
        
    def build_nutrition_prediction_models(self, X, X_pca):
        """Build models for calorie and macro prediction"""
        print("\n=== Nutrition Target Prediction ===")
        
        targets = ['Recommended_Calories', 'Recommended_Protein', 'Recommended_Carbs', 'Recommended_Fats']
        
        for target in targets:
            print(f"\nBuilding models for {target}...")
            
            y = self.patient_data[target]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            models = {
                'Linear Regression': LinearRegression(),
                'Ridge Regression': Ridge(alpha=2.0),
                'Lasso Regression': Lasso(alpha=0.2),
                'Random Forest': RandomForestRegressor(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=5,
                    random_state=42
                ),
                'XGBoost': xgb.XGBRegressor(
                    random_state=42,
                    n_estimators=500,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                ),
                'LightGBM': lgb.LGBMRegressor(
                    random_state=42,
                    n_estimators=500,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    verbose=-1
                )
            }
            
            best_model = None
            best_score = float('inf')
            
            for name, model in models.items():
                # Cross-validation
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error')
                cv_score = -cv_scores.mean()
                
                print(f"{name} CV RMSE: {np.sqrt(cv_score):.2f}")
                
                if cv_score < best_score:
                    best_score = cv_score
                    best_model = model
            
            # Train best model
            best_model.fit(X_train, y_train)
            y_pred = best_model.predict(X_test)
            
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            
            print(f"Best model for {target}: RMSE={rmse:.2f}, R²={r2:.2f}")
            
            self.models[target] = best_model
            
            # Model-specific pruning
            if hasattr(best_model, 'feature_importances_'):
                print("Applying feature importance pruning...")
                importance_threshold = np.percentile(best_model.feature_importances_, 70)
                important_features = np.where(best_model.feature_importances_ > importance_threshold)[0]
                print(f"Selected {len(important_features)} most important features")
    
    def build_disease_classification_models(self, X):
        """Build models for disease risk and dietary objective classification"""
        print("\n=== Disease Risk Classification ===")
        
        # Create disease risk categories
        disease_conditions = []
        for idx, row in self.patient_data.iterrows():
            if row['Chronic_Disease'] == 0:  # None
                disease_conditions.append('Healthy')
            elif row['Chronic_Disease'] == 1:  # Hypertension
                disease_conditions.append('Hypertension')
            elif row['Chronic_Disease'] == 2:  # Diabetes
                disease_conditions.append('Diabetes')
            elif row['Chronic_Disease'] == 3:  # Heart Disease
                disease_conditions.append('Heart_Disease')
            elif row['Chronic_Disease'] == 4:  # Obesity
                disease_conditions.append('Obesity')
            else:
                disease_conditions.append('Other')
        
        self.patient_data['Disease_Category'] = disease_conditions
        
        # Encode disease categories
        le_disease = LabelEncoder()
        y_disease = le_disease.fit_transform(self.patient_data['Disease_Category'])
        self.label_encoders['Disease_Category'] = le_disease
        
        X_train, X_test, y_train, y_test = train_test_split(X, y_disease, test_size=0.2, random_state=42)
        
        classification_models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=8, min_samples_leaf=5),
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=5,
                random_state=42
            ),
            'XGBoost': xgb.XGBClassifier(
                random_state=42,
                n_estimators=400,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                eval_metric='mlogloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                random_state=42,
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                verbose=-1
            )
        }
        
        best_classifier = None
        best_f1 = 0
        
        for name, model in classification_models.items():
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1_macro')
            cv_f1 = cv_scores.mean()
            
            print(f"{name} CV F1-Score: {cv_f1:.3f}")
            
            if cv_f1 > best_f1:
                best_f1 = cv_f1
                best_classifier = model
        
        # Train best classifier
        best_classifier.fit(X_train, y_train)
        y_pred = best_classifier.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='macro')
        recall = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')
        
        print(f"Best classifier: Accuracy={accuracy:.3f}, Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
        
        self.models['disease_classification'] = best_classifier
        
        # Decision tree pruning
        if hasattr(best_classifier, 'tree_'):
            print("Applying decision tree pruning...")
            # Pruning is handled internally by sklearn DecisionTreeClassifier
        
        return y_disease
    
    def build_preference_clustering(self, X):
        """Build food preference and cuisine clustering models"""
        print("\n=== Food Preference Clustering ===")
        
        # Prepare features for clustering
        clustering_features = ['Preferred_Cuisine', 'Dietary_Habits', 'Food_Aversions']
        X_cluster = self.patient_data[clustering_features]
        
        # K-Means clustering
        print("Performing K-Means clustering...")
        kmeans = KMeans(n_clusters=5, random_state=42)
        kmeans_labels = kmeans.fit_predict(X_cluster)
        
        # Agglomerative clustering
        print("Performing Agglomerative clustering...")
        agg_clustering = AgglomerativeClustering(n_clusters=5)
        agg_labels = agg_clustering.fit_predict(X_cluster)
        
        # Evaluate clustering quality
        kmeans_silhouette = silhouette_score(X_cluster, kmeans_labels)
        kmeans_davies_bouldin = davies_bouldin_score(X_cluster, kmeans_labels)
        
        agg_silhouette = silhouette_score(X_cluster, agg_labels)
        agg_davies_bouldin = davies_bouldin_score(X_cluster, agg_labels)
        
        print(f"K-Means - Silhouette: {kmeans_silhouette:.3f}, Davies-Bouldin: {kmeans_davies_bouldin:.3f}")
        print(f"Agglomerative - Silhouette: {agg_silhouette:.3f}, Davies-Bouldin: {agg_davies_bouldin:.3f}")
        
        # Choose best clustering method
        if kmeans_silhouette > agg_silhouette:
            self.models['preference_clustering'] = kmeans
            self.patient_data['Preference_Cluster'] = kmeans_labels
            print("Selected K-Means clustering")
        else:
            self.models['preference_clustering'] = agg_clustering
            self.patient_data['Preference_Cluster'] = agg_labels
            print("Selected Agglomerative clustering")
        
        # Association rule mining for food preferences
        print("Performing association rule mining...")
        
        try:
            # Create binary matrix for food preferences
            food_preferences = pd.get_dummies(self.patient_data[['Preferred_Cuisine', 'Dietary_Habits']])
            
            # Ensure all values are binary (0 or 1)
            food_preferences = food_preferences.astype(bool).astype(int)
            
            # Apply Apriori algorithm
            frequent_itemsets = apriori(food_preferences, min_support=0.1, use_colnames=True)
            
            if len(frequent_itemsets) > 0:
                rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)
                print(f"Found {len(rules)} association rules")
                self.models['association_rules'] = rules
            else:
                print("No frequent itemsets found")
                self.models['association_rules'] = None
        except Exception as e:
            print(f"Association rule mining failed: {e}")
            self.models['association_rules'] = None
    
    def build_recommendation_engine(self, X):
        """Build recommendation system"""
        print("\n=== Recommendation Engine ===")
        
        # Content-based filtering using cosine similarity
        print("Building content-based filtering...")
        
        # Create user-item matrix
        user_features = X
        item_features = self.patient_data[['Recommended_Calories', 'Recommended_Protein', 
                                          'Recommended_Carbs', 'Recommended_Fats']]
        
        # Calculate cosine similarity
        from sklearn.metrics.pairwise import cosine_similarity
        similarity_matrix = cosine_similarity(user_features)
        
        # Collaborative filtering using SVD
        print("Building collaborative filtering...")
        
        # Create user-item rating matrix (simplified)
        user_item_matrix = np.random.rand(len(self.patient_data), 10)  # Placeholder
        
        svd = TruncatedSVD(n_components=5, random_state=42)
        user_factors = svd.fit_transform(user_item_matrix)
        
        self.models['content_similarity'] = similarity_matrix
        self.models['collaborative_svd'] = svd
        self.models['user_factors'] = user_factors
        
        print("Recommendation engine built!")
    
    def generate_recommendations(self, patient_profile):
        """Generate personalized recommendations"""
        print("\n=== Generating Recommendations ===")
        
        # If input is a dict of raw fields, transform to model feature vector
        if isinstance(patient_profile, dict):
            x_vec = []
            for col in self.feature_cols:
                if col in self.categorical_cols:
                    le = self.label_encoders.get(col)
                    val = str(patient_profile.get(col, ''))
                    if le is not None:
                        try:
                            enc = le.transform([val])[0]
                        except Exception:
                            # unseen category -> map to most frequent (class 0)
                            enc = 0
                        x_vec.append(enc)
                    else:
                        x_vec.append(0)
                else:
                    # numeric with scaler
                    try:
                        val = float(patient_profile.get(col, 0))
                    except Exception:
                        val = 0.0
                    x_vec.append(val)
            # scale numeric positions using stored scaler
            # Build a dataframe row so we can reuse column alignment
            x_df = pd.DataFrame([dict(zip(self.feature_cols, x_vec))])
            # Only scale the numeric columns that intersect feature_cols and exclude target columns
            target_cols = ['Recommended_Calories', 'Recommended_Protein', 'Recommended_Carbs', 'Recommended_Fats']
            to_scale = [c for c in self.numerical_cols if c in self.feature_cols and c not in target_cols]
            if to_scale:
                x_df[to_scale] = self.scaler.transform(x_df[to_scale])
            patient_vector = x_df[self.feature_cols].values[0]
        else:
            # assume already aligned vector
            patient_vector = patient_profile

        # Predict nutrition targets
        recommendations = {}
        for target in ['Recommended_Calories', 'Recommended_Protein', 'Recommended_Carbs', 'Recommended_Fats']:
            if target in self.models:
                pred = self.models[target].predict([patient_vector])[0]
                recommendations[target] = float(pred)
        
        # Classify disease risk
        if 'disease_classification' in self.models:
            disease_pred = self.models['disease_classification'].predict([patient_vector])[0]
            disease_category = self.label_encoders['Disease_Category'].inverse_transform([disease_pred])[0]
            recommendations['Disease_Risk'] = disease_category
        
        # Find similar users
        if 'content_similarity' in self.models:
            # This would need the patient index - simplified for demo
            recommendations['Similar_Users'] = "Found similar users based on profile"
        
        return recommendations
    
    def explain_recommendations(self, patient_profile, recommendations):
        """Provide explainable recommendations using SHAP and LIME"""
        print("\n=== Explainability ===")
        
        explanations = {}
        
        # SHAP explanations for nutrition prediction
        if 'Recommended_Calories' in self.models:
            try:
                explainer = shap.TreeExplainer(self.models['Recommended_Calories'])
                shap_values = explainer.shap_values([patient_profile])
                explanations['Calorie_Explanation'] = shap_values
            except:
                explanations['Calorie_Explanation'] = "SHAP explanation not available"
        
        # LIME explanations
        try:
            lime_explainer = lime.lime_tabular.LimeTabularExplainer(
                self.patient_data.iloc[:, :-5].values,  # Exclude target columns
                feature_names=self.patient_data.columns[:-5],
                class_names=['Calories'],
                mode='regression'
            )
            lime_explanation = lime_explainer.explain_instance(
                patient_profile, 
                self.models['Recommended_Calories'].predict,
                num_features=10
            )
            explanations['LIME_Explanation'] = lime_explanation
        except:
            explanations['LIME_Explanation'] = "LIME explanation not available"
        
        return explanations
    
    def evaluate_system(self):
        """Comprehensive system evaluation"""
        print("\n=== System Evaluation ===")
        
        # Cross-validation for all models
        evaluation_results = {}
        
        for model_name, model in self.models.items():
            if hasattr(model, 'predict'):
                try:
                    # Use appropriate features based on model type
                    if model_name in ['Recommended_Calories', 'Recommended_Protein', 'Recommended_Carbs', 'Recommended_Fats']:
                        X_eval = self.patient_data.drop(['Patient_ID', 'Recommended_Calories', 'Recommended_Protein', 
                                                       'Recommended_Carbs', 'Recommended_Fats', 'Recommended_Meal_Plan'], axis=1)
                        y_eval = self.patient_data[model_name]
                        
                        cv_scores = cross_val_score(model, X_eval, y_eval, cv=5, scoring='r2')
                        evaluation_results[model_name] = {
                            'CV_R2_Mean': cv_scores.mean(),
                            'CV_R2_Std': cv_scores.std()
                        }
                    elif model_name == 'disease_classification':
                        X_eval = self.patient_data.drop(['Patient_ID', 'Recommended_Calories', 'Recommended_Protein', 
                                                       'Recommended_Carbs', 'Recommended_Fats', 'Recommended_Meal_Plan', 'Disease_Category'], axis=1)
                        y_eval = self.patient_data['Disease_Category']
                        
                        cv_scores = cross_val_score(model, X_eval, y_eval, cv=5, scoring='f1_macro')
                        evaluation_results[model_name] = {
                            'CV_F1_Mean': cv_scores.mean(),
                            'CV_F1_Std': cv_scores.std()
                        }
                except Exception as e:
                    evaluation_results[model_name] = f"Evaluation error: {str(e)}"
        
        return evaluation_results
    
    def run_complete_system(self):
        """Run the complete diet recommendation system"""
        print("=" * 60)
        print("PERSONALIZED DIET RECOMMENDATION ML SYSTEM")
        print("=" * 60)
        
        # Load and preprocess data
        self.load_data()
        self.preprocess_data()
        
        # Feature engineering
        X, X_pca = self.feature_engineering()
        
        # Build all models
        self.build_nutrition_prediction_models(X, X_pca)
        self.build_disease_classification_models(X)
        self.build_preference_clustering(X)
        self.build_recommendation_engine(X)
        
        # Evaluate system
        evaluation_results = self.evaluate_system()
        
        print("\n" + "=" * 60)
        print("SYSTEM EVALUATION RESULTS")
        print("=" * 60)
        
        for model_name, results in evaluation_results.items():
            print(f"\n{model_name}:")
            if isinstance(results, dict):
                for metric, value in results.items():
                    print(f"  {metric}: {value:.3f}")
            else:
                print(f"  {results}")
        
        print("\n" + "=" * 60)
        print("SYSTEM READY FOR RECOMMENDATIONS!")
        print("=" * 60)
        
        return self

def main():
    """Main function to run the system"""
    system = DietRecommendationSystem()
    system.run_complete_system()
    
    # Interactive CLI for user input and terminal output
    print("\n" + "=" * 60)
    print("INTERACTIVE RECOMMENDATIONS (Terminal)")
    print("=" * 60)

    def prompt_float(prompt_text, default_value):
        try:
            value = input(f"{prompt_text} [{default_value}]: ")
            return float(value) if value.strip() != '' else float(default_value)
        except Exception:
            return float(default_value)

    def prompt_int(prompt_text, default_value):
        try:
            value = input(f"{prompt_text} [{default_value}]: ")
            return int(value) if value.strip() != '' else int(default_value)
        except Exception:
            return int(default_value)

    def prompt_str(prompt_text, default_value):
        value = input(f"{prompt_text} [{default_value}]: ")
        return value.strip() if value.strip() != '' else str(default_value)

    while True:
        print("\nEnter user details (press Enter to accept defaults):")
        age = prompt_float('Age', 30)
        gender = prompt_str('Gender (Male/Female/Other)', 'Male')
        height_cm = prompt_float('Height (cm)', 170)
        weight_kg = prompt_float('Weight (kg)', 70)
        bmi = weight_kg / ((height_cm / 100) ** 2) if height_cm > 0 else 0
        chronic_disease = prompt_str('Chronic Disease (None/Hypertension/Diabetes/Heart Disease/Obesity)', 'None')
        bp_sys = prompt_float('Systolic BP', 120)
        bp_dia = prompt_float('Diastolic BP', 80)
        chol = prompt_float('Cholesterol Level', 200)
        sugar = prompt_float('Blood Sugar Level', 100)
        genetic_risk = prompt_str('Genetic Risk Factor (Yes/No)', 'No')
        allergies = prompt_str('Allergies', 'None')
        steps = prompt_float('Daily Steps', 8000)
        exercise_freq = prompt_int('Exercise Frequency (per week)', 3)
        sleep_hours = prompt_float('Sleep Hours', 8)
        alcohol = prompt_str('Alcohol Consumption (Yes/No)', 'No')
        smoking = prompt_str('Smoking Habit (Yes/No)', 'No')
        dietary_habits = prompt_str('Dietary Habits (Regular/Vegetarian/Vegan/Keto)', 'Regular')
        cuisine = prompt_str('Preferred Cuisine (Western/Asian/Mediterranean/Indian)', 'Western')
        aversions = prompt_str('Food Aversions', 'None')

        user_profile = {
            'Age': age,
            'Gender': gender,
            'Height_cm': height_cm,
            'Weight_kg': weight_kg,
            'BMI': bmi,
            'Chronic_Disease': chronic_disease,
            'Blood_Pressure_Systolic': bp_sys,
            'Blood_Pressure_Diastolic': bp_dia,
            'Cholesterol_Level': chol,
            'Blood_Sugar_Level': sugar,
            'Genetic_Risk_Factor': genetic_risk,
            'Allergies': allergies,
            'Daily_Steps': steps,
            'Exercise_Frequency': exercise_freq,
            'Sleep_Hours': sleep_hours,
            'Alcohol_Consumption': alcohol,
            'Smoking_Habit': smoking,
            'Dietary_Habits': dietary_habits,
            'Preferred_Cuisine': cuisine,
            'Food_Aversions': aversions,
        }

        recs = system.generate_recommendations(user_profile)

        print("\n" + "-" * 40)
        print("Recommendations")
        print("-" * 40)
        if 'Recommended_Calories' in recs:
            print(f"Daily Calories: {recs['Recommended_Calories']:.0f} kcal")
        if 'Recommended_Protein' in recs:
            print(f"Protein: {recs['Recommended_Protein']:.0f} g")
        if 'Recommended_Carbs' in recs:
            print(f"Carbohydrates: {recs['Recommended_Carbs']:.0f} g")
        if 'Recommended_Fats' in recs:
            print(f"Fats: {recs['Recommended_Fats']:.0f} g")
        if 'Disease_Risk' in recs:
            print(f"Disease Risk: {recs['Disease_Risk']}")

        again = input("\nGet another recommendation? (y/N): ").strip().lower()
        if again != 'y':
            break

if __name__ == "__main__":
    main()
