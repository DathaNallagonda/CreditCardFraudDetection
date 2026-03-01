"""
Flask Web Application for Credit Card Fraud Detection
"""
import os
import json
import pickle
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, send_file

# Load environment variables from .env file
load_dotenv()
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import warnings
import shap
import matplotlib.pyplot as plt
from groq import Groq

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200MB max file upload
app.config['UPLOAD_FOLDER'] = 'uploads'

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# API Configuration
GROQ_API_KEY = os.getenv('GROQ_API_KEY', '')  # Set GROQ_API_KEY environment variable
groq_client = None

def initialize_groq(api_key=None):
    """Initialize Groq client with API key"""
    global groq_client
    try:
        key = api_key or GROQ_API_KEY
        if key:
            groq_client = Groq(api_key=key)
            return True
    except Exception as e:
        print(f"Warning: Could not initialize Groq: {str(e)}")
    return False

# Try to initialize Groq
initialize_groq()

# Global model and scaler
model = None
scaler = None
feature_names = None

# Global analytics data store
analytics_data = {
    'total_predictions': 0,
    'fraud_detected': 0,
    'legitimate_detected': 0,
    'prediction_history': [],  # [{timestamp, fraud_prob, is_fraud}, ...]
    'fraud_by_hour': {},  # {hour: count}
    'fraud_by_risk_level': {'Low': 0, 'Moderate': 0, 'High': 0, 'Critical': 0},
    'amount_stats': {'min': 0, 'max': 0, 'avg': 0}
}


def risk_level(score):
    """Determine risk level from fraud probability score"""
    if score < 30:
        return "Low Risk"
    elif score < 70:
        return "Medium Risk"
    else:
        return "High Risk"


def generate_groq_explanation(fraud_probability, severity, shap_features, transaction_data):
    """Generate human-understandable explanation"""
    global groq_client
    
    if not groq_client:
        # Provide a basic fallback explanation
        probability_percent = round(fraud_probability * 100, 2)
        return f"Transaction flagged with {probability_percent}% fraud probability at {severity} severity level. Multiple behavioral anomalies detected."
    
    try:
        probability_percent = round(fraud_probability * 100, 2)
        
        # Prepare feature context from SHAP values
        feature_context = ""
        for i, (feature, value) in enumerate(shap_features[:5]):
            impact = "strongly positive" if value > 0 else "strongly negative"
            feature_context += f"\n{i+1}. Feature '{feature}' has {impact} impact (value: {round(value, 4)})"
        
        # Build prompt for Groq
        prompt = f"""You are an expert fraud detection analyst. Analyze this transaction and explain in plain English why it was flagged as suspicious.

Transaction Analysis:
- Fraud Probability: {probability_percent}%
- Risk Severity: {severity}
- Amount: {transaction_data.get('Amount', 'Unknown')}
- Time: {transaction_data.get('Time', 'Unknown')}

Top Contributing Factors:{feature_context}

Please provide:
1. A brief executive summary (2-3 sentences) of why this transaction is suspicious
2. The main red flags detected
3. What legitimate alternative explanations might exist
4. A risk assessment recommendation

Format your response in clear, understandable language for a non-technical person."""

        message = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="llama-3.1-70b-versatile",  # Current reliable Groq model
            temperature=0.3,
            max_tokens=500,
        )
        
        explanation = message.choices[0].message.content
        if explanation and explanation.strip():
            return explanation
        else:
            # Fallback if empty response
            return f"Transaction flagged with {probability_percent}% fraud probability at {severity} severity level."
        
    except Exception as e:
        print(f"Error generating Groq explanation: {str(e)}")
        # Provide a basic fallback if Groq fails
        probability_percent = round(fraud_probability * 100, 2)
        return f"Transaction flagged with {probability_percent}% fraud probability at {severity} severity level. Multiple behavioral anomalies detected."
        return generate_fraud_narrative_single(fraud_probability, severity, shap_features, transaction_data)


def map_dataset_features_with_groq(csv_columns):
    """Intelligently map dataset columns to model features"""
    global groq_client
    
    if not groq_client:
        return None
    
    try:
        # Build the expected features list
        expected_features = ["Amount", "Time"] + [f"V{i}" for i in range(1, 29)]
        
        # Create the JSON template for Groq
        json_template = {feature: "column_name_or_null" for feature in expected_features}
        json_template["success"] = True
        json_template["mapping_confidence"] = 0
        json_template["notes"] = "explanation"
        
        prompt = f"""You are a data scientist mapping columns to a fraud detection model.

MODEL FEATURES (exactly 30): Amount, Time, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25, V26, V27, V28

USER'S CSV COLUMNS: {', '.join(csv_columns)}

Task: Map each model feature to the user's column name.
Rules:
- Amount = column with transaction amounts (e.g., amount, value, transaction_amount)
- Time = column with time/timestamp (e.g., time, timestamp, hour, date)
- V1-V28 = numerical features (use sequential columns if names don't match)

Return ONLY this JSON structure (no other text):
{{
    "Amount": "matched_column_name",
    "Time": "matched_column_name",
    "V1": "matched_column_name",
    "V2": "matched_column_name",
    "V3": "matched_column_name",
    "V4": "matched_column_name",
    "V5": "matched_column_name",
    "V6": "matched_column_name",
    "V7": "matched_column_name",
    "V8": "matched_column_name",
    "V9": "matched_column_name",
    "V10": "matched_column_name",
    "V11": "matched_column_name",
    "V12": "matched_column_name",
    "V13": "matched_column_name",
    "V14": "matched_column_name",
    "V15": "matched_column_name",
    "V16": "matched_column_name",
    "V17": "matched_column_name",
    "V18": "matched_column_name",
    "V19": "matched_column_name",
    "V20": "matched_column_name",
    "V21": "matched_column_name",
    "V22": "matched_column_name",
    "V23": "matched_column_name",
    "V24": "matched_column_name",
    "V25": "matched_column_name",
    "V26": "matched_column_name",
    "V27": "matched_column_name",
    "V28": "matched_column_name",
    "success": true,
    "mapping_confidence": 85,
    "notes": "Mapping explanation"
}}"""

        message = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-70b-versatile",
            temperature=0.1,
            max_tokens=1500,
        )
        
        response_text = message.choices[0].message.content
        print(f"Groq response: {response_text[:200]}")  # Debug logging
        
        # Extract JSON from response
        try:
            # Find JSON in the response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                mapping = json.loads(json_str)
                return mapping
            else:
                print(f"Could not find JSON in response")
                return None
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {str(e)}")
            print(f"Response was: {response_text[:500]}")
            return None
        
    except Exception as e:
        print(f"Error in Groq feature mapping: {str(e)}")
        return None


@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')


@app.route('/train')
def train_page():
    """Model training page"""
    return render_template('train.html')


@app.route('/predict')
def predict_page():
    """Prediction page"""
    return render_template('predict.html')


@app.route('/analytics')
def analytics_page():
    """Analytics dashboard page"""
    return render_template('analytics.html')


@app.route('/api/set-groq-key', methods=['POST'])
def set_groq_key():
    """Set Groq API key"""
    global groq_client, GROQ_API_KEY
    
    try:
        data = request.get_json()
        api_key = data.get('api_key', '').strip()
        
        if not api_key:
            return jsonify({'success': False, 'error': 'API key cannot be empty'}), 400
        
        GROQ_API_KEY = api_key
        os.environ['GROQ_API_KEY'] = api_key
        
        if initialize_groq(api_key):
            return jsonify({'success': True, 'message': 'Groq API key set successfully'}), 200
        else:
            return jsonify({'success': False, 'error': 'Failed to initialize Groq with provided key'}), 400
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/analyze-dataset', methods=['POST'])
def analyze_dataset():
    """Analyze a dataset and determine compatibility with trained model"""
    global model, groq_client
    
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '' or not file.filename.endswith('.csv'):
            return jsonify({'success': False, 'error': 'Only CSV files supported'}), 400
        
        csv_columns = list(pd.read_csv(file, nrows=1).columns)
        
        # Check if model is trained
        if model is None and not os.path.exists('fraud_model.pkl'):
            return jsonify({
                'success': True,
                'action': 'train',
                'message': 'No model trained yet. This dataset will be used for training.',
                'columns': csv_columns,
                'recommendation': 'Train a new model with this dataset'
            }), 200
        
        # Load trained feature names if not in memory
        trained_features = None
        if os.path.exists('fraud_features.pkl'):
            with open('fraud_features.pkl', 'rb') as f:
                trained_features = pickle.load(f)
        
        # Check for exact match
        missing_features = set(trained_features or []) - set(csv_columns)
        extra_features = set(csv_columns) - set(trained_features or [])
        
        if not missing_features and not extra_features:
            return jsonify({
                'success': True,
                'action': 'predict',
                'message': 'Dataset structure matches trained model perfectly!',
                'columns': csv_columns,
                'recommendation': 'Ready to make predictions'
            }), 200
        
        # Try to map features using Groq
        if groq_client:
            mapping = map_dataset_features_with_groq(csv_columns)
            if mapping and mapping.get('success'):
                return jsonify({
                    'success': True,
                    'action': 'predict_mapped',
                    'message': 'Dataset columns can be intelligently mapped to model features.',
                    'columns': csv_columns,
                    'trained_features': trained_features,
                    'mapping': mapping,
                    'confidence': mapping.get('mapping_confidence', 0),
                    'recommendation': f"Use Groq-powered mapping (confidence: {mapping.get('mapping_confidence', 0)}%)"
                }), 200
        
        # Fallback recommendation
        return jsonify({
            'success': True,
            'action': 'retrain',
            'message': 'Dataset structure differs from trained model. Recommended to retrain.',
            'columns': csv_columns,
            'trained_features': trained_features,
            'missing_features': list(missing_features),
            'extra_features': list(extra_features),
            'recommendation': 'Retrain model with this dataset for best results'
        }), 200
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/train', methods=['POST'])
def train_model():
    """Train the fraud detection model"""
    global model, scaler, feature_names
    
    try:
        # Check if CSV file is provided
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'success': False, 'error': 'Only CSV files are supported'}), 400
        
        # Load and prepare dataset
        df = pd.read_csv(file)
        
        if 'Class' not in df.columns:
            return jsonify({'success': False, 'error': 'CSV must contain a "Class" column'}), 400
        
        # Data preparation
        X = df.drop('Class', axis=1)
        y = df['Class']
        feature_names = X.columns.tolist()
        
        # Scale features
        scaler = StandardScaler()
        if 'Amount' in X.columns and 'Time' in X.columns:
            X[['Amount', 'Time']] = scaler.fit_transform(X[['Amount', 'Time']])
        else:
            X = scaler.fit_transform(X)
            X = pd.DataFrame(X, columns=feature_names)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Handle imbalance with optimized SMOTE
        # Using sampling_strategy to generate fewer synthetic samples for faster training
        smote = SMOTE(random_state=42, sampling_strategy=0.7)
        X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
        
        # Train Random Forest with optimized parameters for speed
        # Reduced from 100 to 50 trees for faster training, max_depth reduced for speed
        model = RandomForestClassifier(
            n_estimators=50,           # Reduced from 100 for faster training
            max_depth=15,              # Limit depth to prevent overfitting and speed up
            min_samples_split=10,      # Faster training
            min_samples_leaf=5,        # Faster training
            random_state=42, 
            n_jobs=-1,                 # Use all CPU cores
            verbose=0
        )
        model.fit(X_train_sm, y_train_sm)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        cm = confusion_matrix(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        
        # Save model
        with open('fraud_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        
        with open('fraud_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        
        with open('fraud_features.pkl', 'wb') as f:
            pickle.dump(feature_names, f)
        
        return jsonify({
            'success': True,
            'message': 'Model trained successfully',
            'metrics': {
                'roc_auc': float(roc_auc),
                'accuracy': float((y_pred == y_test).mean()),
                'true_negatives': int(cm[0, 0]),
                'false_positives': int(cm[0, 1]),
                'false_negatives': int(cm[1, 0]),
                'true_positives': int(cm[1, 1])
            }
        }), 200
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/auto-train', methods=['POST'])
def auto_train_flexible():
    """Auto-train model on any dataset with Groq-assisted feature detection"""
    global model, scaler, feature_names
    
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '' or not file.filename.endswith('.csv'):
            return jsonify({'success': False, 'error': 'Only CSV files are supported'}), 400
        
        df = pd.read_csv(file)
        
        # Find target column (Class, Label, Target, etc.)
        target_col = None
        possible_target_names = ['Class', 'Label', 'Target', 'Fraud', 'Fraudulent', 'is_fraud']
        
        for col_name in possible_target_names:
            if col_name in df.columns:
                target_col = col_name
                break
        
        # If target not found, try to use Groq to identify it
        if target_col is None and groq_client:
            try:
                prompt = f"""Given a CSV with these columns: {list(df.columns)}, which column most likely represents the fraud target/label? 
The target should be binary (0/1 or False/True) indicating fraudulent vs legitimate transactions.
Return ONLY the column name, nothing else."""
                
                message = groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama-3.1-70b-versatile",
                    temperature=0.1,
                    max_tokens=50,
                )
                
                potential_target = message.choices[0].message.content.strip().strip("'\"")
                if potential_target in df.columns:
                    target_col = potential_target
            except:
                pass
        
        if target_col is None:
            return jsonify({
                'success': False,
                'error': 'Could not identify target column. CSV must contain a column like Class, Label, Target, Fraud, or Fraudulent'
            }), 400
        
        # Prepare data
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        feature_names = X.columns.tolist()
        
        # Remove non-numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        X = X[numeric_cols]
        feature_names = numeric_cols
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=feature_names)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Handle imbalance with SMOTE
        try:
            smote = SMOTE(random_state=42, sampling_strategy=0.7)
            X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
        except:
            X_train_sm, y_train_sm = X_train, y_train
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=50,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        model.fit(X_train_sm, y_train_sm)
        
        # Evaluate
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        
        # Save model
        with open('fraud_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        with open('fraud_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        with open('fraud_features.pkl', 'wb') as f:
            pickle.dump(feature_names, f)
        
        return jsonify({
            'success': True,
            'message': f'Model auto-trained successfully on {len(df)} records',
            'target_column': target_col,
            'features_used': feature_names,
            'metrics': {
                'roc_auc': float(roc_auc),
                'accuracy': float((y_pred == y_test).mean()),
                'true_negatives': int(cm[0, 0]),
                'false_positives': int(cm[0, 1]),
                'false_negatives': int(cm[1, 0]),
                'true_positives': int(cm[1, 1])
            }
        }), 200
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500





@app.route('/api/predict-csv', methods=['POST'])
def predict_csv():
    """Make predictions on a CSV file"""
    global model, scaler, feature_names, analytics_data
    
    try:
        if model is None:
            if not os.path.exists('fraud_model.pkl'):
                return jsonify({'success': False, 'error': 'Model not trained yet.'}), 400
            
            with open('fraud_model.pkl', 'rb') as f:
                model = pickle.load(f)
            with open('fraud_scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            with open('fraud_features.pkl', 'rb') as f:
                feature_names = pickle.load(f)
        
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
            
        if not file.filename.endswith('.csv'):
            return jsonify({'success': False, 'error': 'Only CSV files supported'}), 400
        
        try:
            df = pd.read_csv(file)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error reading CSV: {str(e)}'}), 400
        
        if len(df) == 0:
            return jsonify({'success': False, 'error': 'CSV file is empty'}), 400
        
        # Ensure all required features are present
        missing = set(feature_names) - set(df.columns)
        if missing:
            return jsonify({'success': False, 'error': f'Missing features: {", ".join(missing)}'}), 400
        
        # Keep only required features in the same order as training
        X = df[feature_names].copy()
        
        # Scale if necessary (match training logic)
        try:
            if 'Amount' in feature_names and 'Time' in feature_names:
                X[['Amount', 'Time']] = scaler.transform(X[['Amount', 'Time']])
            else:
                # If scaler was fit on all features, apply to all
                X_scaled = scaler.transform(X)
                X = pd.DataFrame(X_scaled, columns=feature_names, index=X.index)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error scaling features: {str(e)}'}), 400
        
        # Predict
        try:
            # Ensure X is a numpy array or proper format for the model
            X_array = X.values if isinstance(X, pd.DataFrame) else X
            
            # Make prediction
            predictions = model.predict(X_array)
            probabilities = model.predict_proba(X_array)
            
            # Handle different probability array formats
            if probabilities.ndim == 2:
                y_prob = probabilities[:, 1] if probabilities.shape[1] > 1 else probabilities[:, 0]
            else:
                y_prob = probabilities
                
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error making predictions: {str(e)}'}), 400
        
        # Add results to original dataframe
        result_df = df.copy()
        result_df['Fraud_Probability'] = y_prob
        result_df['Risk_Score_%'] = y_prob * 100
        result_df['Risk_Level'] = result_df['Risk_Score_%'].apply(risk_level)
        
        # Update analytics before saving/returning
        fraud_mask = result_df['Fraud_Probability'] > 0.5
        fraud_count = len(result_df[fraud_mask])
        legitimate_count = len(result_df) - fraud_count
        
        analytics_data['total_predictions'] += len(result_df)
        analytics_data['fraud_detected'] += fraud_count
        analytics_data['legitimate_detected'] += legitimate_count
        
        # Track by hour
        from datetime import datetime
        hour = datetime.now().hour
        analytics_data['fraud_by_hour'][hour] = analytics_data['fraud_by_hour'].get(hour, 0) + fraud_count
        
        # Track by risk level and amount stats for frauds
        fraud_df = result_df[fraud_mask].copy()
        if len(fraud_df) > 0:
            for _, row in fraud_df.iterrows():
                risk_score = row['Risk_Score_%']
                if risk_score < 30:
                    severity = "Low"
                elif risk_score < 60:
                    severity = "Moderate"
                elif risk_score < 85:
                    severity = "High"
                else:
                    severity = "Critical"
                analytics_data['fraud_by_risk_level'][severity] += 1
            
            # Update amount statistics
            if 'Amount' in result_df.columns:
                fraud_amounts = fraud_df['Amount'].astype(float).tolist()
                if fraud_amounts:
                    current_min = analytics_data['amount_stats']['min']
                    current_max = analytics_data['amount_stats']['max']
                    
                    min_amount = min(fraud_amounts)
                    max_amount = max(fraud_amounts)
                    
                    if current_min == 0 or min_amount < current_min:
                        analytics_data['amount_stats']['min'] = min_amount
                    if max_amount > current_max:
                        analytics_data['amount_stats']['max'] = max_amount
        
        # Save results
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], 'predictions.csv')
        result_df.to_csv(output_path, index=False)
        
        return send_file(
            output_path,
            mimetype='text/csv',
            as_attachment=True,
            download_name='fraud_predictions.csv'
        ), 200
    
    except Exception as e:
        return jsonify({'success': False, 'error': f'Unexpected error: {str(e)}'}), 500


@app.route('/api/model-status')
def model_status():
    """Check if model is trained"""
    trained = os.path.exists('fraud_model.pkl')
    return jsonify({'trained': trained}), 200


@app.route('/api/analytics/dashboard')
def get_analytics_dashboard():
    """Get comprehensive analytics data for dashboard"""
    global analytics_data
    
    try:
        # Calculate average fraud amount
        avg_fraud_amount = 0
        if analytics_data['fraud_detected'] > 0 and analytics_data['amount_stats']['max'] > 0:
            avg_fraud_amount = round((analytics_data['amount_stats']['min'] + analytics_data['amount_stats']['max']) / 2, 2)
        
        # Format fraud_by_hour for timeline chart (0-23 hours)
        fraud_timeline = []
        for hour in range(24):
            fraud_timeline.append({
                'hour': hour,
                'frauds': analytics_data['fraud_by_hour'].get(hour, 0)
            })
        
        return jsonify({
            'success': True,
            'total_predictions': analytics_data['total_predictions'],
            'fraud_detected': analytics_data['fraud_detected'],
            'legitimate_detected': analytics_data['legitimate_detected'],
            'fraud_rate': round((analytics_data['fraud_detected'] / max(analytics_data['total_predictions'], 1)) * 100, 2),
            'fraud_by_risk_level': analytics_data['fraud_by_risk_level'],
            'timeline': fraud_timeline,
            'amount_stats': {
                'min': round(analytics_data['amount_stats']['min'], 2) if analytics_data['amount_stats']['min'] > 0 else 0,
                'max': round(analytics_data['amount_stats']['max'], 2),
                'avg': avg_fraud_amount
            }
        }), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/analytics/reset')
def reset_analytics():
    """Reset analytics data"""
    global analytics_data
    
    try:
        analytics_data = {
            'total_predictions': 0,
            'fraud_detected': 0,
            'legitimate_detected': 0,
            'prediction_history': [],
            'fraud_by_hour': {},
            'fraud_by_risk_level': {'Low': 0, 'Moderate': 0, 'High': 0, 'Critical': 0},
            'amount_stats': {'min': 0, 'max': 0, 'avg': 0}
        }
        return jsonify({'success': True, 'message': 'Analytics data reset'}), 200
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/analyze-fraud', methods=['POST'])
def analyze_fraud_endpoint():
    """Analyze a single transaction with human-readable narrative"""
    global model, scaler, feature_names, X, X_test
    
    try:
        if model is None:
            if not os.path.exists('fraud_model.pkl'):
                return jsonify({'success': False, 'error': 'Model not trained yet.'}), 400
            
            with open('fraud_model.pkl', 'rb') as f:
                model = pickle.load(f)
            with open('fraud_scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            with open('fraud_features.pkl', 'rb') as f:
                feature_names = pickle.load(f)
        
        # Get input data
        data = request.get_json()
        
        # Validate required features
        missing = set(feature_names) - set(data.keys())
        if missing:
            return jsonify({'success': False, 'error': f'Missing features: {", ".join(missing)}'}), 400
        
        # Create DataFrame with feature names in correct order
        input_df = pd.DataFrame([{k: data[k] for k in feature_names}])
        
        # Scale if necessary
        try:
            if 'Amount' in feature_names and 'Time' in feature_names:
                input_df[['Amount', 'Time']] = scaler.transform(input_df[['Amount', 'Time']])
            else:
                input_array = scaler.transform(input_df)
                input_df = pd.DataFrame(input_array, columns=feature_names)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error scaling features: {str(e)}'}), 400
        
        # Make prediction
        try:
            input_array = input_df.values if isinstance(input_df, pd.DataFrame) else input_df
            probabilities = model.predict_proba(input_array)
            
            if probabilities.ndim == 2 and probabilities.shape[1] > 1:
                fraud_prob = probabilities[0, 1]
            else:
                fraud_prob = probabilities[0] if probabilities.ndim == 1 else probabilities[0, 0]
            
            risk_score = float(fraud_prob) * 100
            risk = risk_level(risk_score)
            
            # Determine severity
            if risk_score < 30:
                severity = "Low"
            elif risk_score < 60:
                severity = "Moderate"
            elif risk_score < 85:
                severity = "High"
            else:
                severity = "Critical"
            
            # SHAP analysis
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer(input_df)
                shap_array = shap_values.values[0].flatten()
                shap_dict = dict(zip(feature_names, shap_array))
                sorted_features = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
            except Exception as e:
                sorted_features = []
            
            # Generate narrative
            narrative = generate_fraud_narrative_single(fraud_prob, severity, sorted_features, input_df)
            
            return jsonify({
                'success': True,
                'fraud_probability': float(fraud_prob),
                'risk_score': float(risk_score),
                'risk_level': risk,
                'severity': severity,
                'narrative': narrative
            }), 200
            
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error analyzing transaction: {str(e)}'}), 400
    
    except Exception as e:
        return jsonify({'success': False, 'error': f'Unexpected error: {str(e)}'}), 500


@app.route('/api/predict-any-dataset', methods=['POST'])
def predict_any_dataset():
    """Make predictions on any dataset with automatic feature mapping using Groq"""
    global model, scaler, feature_names, groq_client, analytics_data
    
    try:
        if model is None:
            if not os.path.exists('fraud_model.pkl'):
                return jsonify({'success': False, 'error': 'Model not trained yet.'}), 400
            
            with open('fraud_model.pkl', 'rb') as f:
                model = pickle.load(f)
            with open('fraud_scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            with open('fraud_features.pkl', 'rb') as f:
                feature_names = pickle.load(f)
        
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '' or not file.filename.endswith('.csv'):
            return jsonify({'success': False, 'error': 'Only CSV files supported'}), 400
        
        try:
            df = pd.read_csv(file)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error reading CSV: {str(e)}'}), 400
        
        if len(df) == 0:
            return jsonify({'success': False, 'error': 'CSV file is empty'}), 400
        
        # Check if columns match exactly
        csv_columns = list(df.columns)
        missing = set(feature_names) - set(csv_columns)
        
        if not missing:
            # Perfect match - use directly
            X = df[feature_names].copy()
            mapping_used = False
        else:
            # Try to use Groq to map features
            if not groq_client:
                return jsonify({
                    'success': False,
                    'error': 'Groq API key not configured. Please set your Groq API key to use flexible dataset prediction.',
                    'requires_api_key': True,
                    'setup_instructions': 'Go to the Home page and click "Configure API" to set your Groq API key. Get a free key at https://console.groq.com/keys'
                }), 400
            
            mapping = map_dataset_features_with_groq(csv_columns)
            if not mapping or not mapping.get('success'):
                error_msg = 'Dataset structure too different from training data'
                if mapping and mapping.get('notes'):
                    error_msg = mapping.get('notes')
                return jsonify({
                    'success': False,
                    'error': f'Could not automatically map dataset features. {error_msg}',
                    'requires_api_key': False
                }), 400
            
            # Apply feature mapping
            X = pd.DataFrame()
            for feature in feature_names:
                mapped_col = mapping.get(feature)
                if mapped_col and mapped_col in df.columns:
                    X[feature] = df[mapped_col]
                else:
                    return jsonify({
                        'success': False,
                        'error': f'Could not map required feature: {feature}'
                    }), 400
            
            mapping_used = True
        
        # Scale features
        try:
            X_scaled = scaler.transform(X)
            X = pd.DataFrame(X_scaled, columns=feature_names)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error scaling features: {str(e)}'}), 400
        
        # Make predictions
        try:
            predictions = model.predict(X.values)
            probabilities = model.predict_proba(X.values)[:, 1]
            
            # Prepare results
            results = []
            fraud_count = 0
            
            for idx, (pred, prob) in enumerate(zip(predictions, probabilities)):
                risk_score = float(prob) * 100
                risk = risk_level(risk_score)
                
                if risk_score < 30:
                    severity = "Low"
                elif risk_score < 60:
                    severity = "Moderate"
                elif risk_score < 85:
                    severity = "High"
                else:
                    severity = "Critical"
                
                if prob > 0.5:
                    fraud_count += 1
                    analytics_data['fraud_detected'] += 1
                    analytics_data['fraud_by_risk_level'][severity] += 1
                else:
                    analytics_data['legitimate_detected'] += 1
                
                analytics_data['total_predictions'] += 1
                
                results.append({
                    'transaction_index': idx,
                    'fraud_probability': float(prob),
                    'risk_score': float(risk_score),
                    'risk_level': risk,
                    'severity': severity,
                    'is_fraud': int(pred)
                })
            
            return jsonify({
                'success': True,
                'total_transactions': len(df),
                'fraud_detected': fraud_count,
                'mapping_used': mapping_used,
                'predictions': results
            }), 200
            
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error making predictions: {str(e)}'}), 400
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/batch-fraud-analysis', methods=['POST'])
def batch_fraud_analysis_endpoint():
    """Analyze all fraud cases in CSV with narratives"""
    global model, scaler, feature_names, analytics_data
    
    try:
        if model is None:
            if not os.path.exists('fraud_model.pkl'):
                return jsonify({'success': False, 'error': 'Model not trained yet.'}), 400
            
            with open('fraud_model.pkl', 'rb') as f:
                model = pickle.load(f)
            with open('fraud_scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            with open('fraud_features.pkl', 'rb') as f:
                feature_names = pickle.load(f)
        
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '' or not file.filename.endswith('.csv'):
            return jsonify({'success': False, 'error': 'Only CSV files supported'}), 400
        
        try:
            df = pd.read_csv(file)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error reading CSV: {str(e)}'}), 400
        
        if len(df) == 0:
            return jsonify({'success': False, 'error': 'CSV file is empty'}), 400
        
        # Check if all required features are present
        missing = set(feature_names) - set(df.columns)
        mapping_used = False
        
        if missing:
            # Try intelligent feature mapping
            if groq_client:
                mapping = map_dataset_features_with_groq(list(df.columns))
                if mapping and mapping.get('success'):
                    # Apply the mapping
                    df_mapped = df.copy()
                    
                    # Create mapping dictionary: model_feature -> actual_column
                    actual_mapping = {}
                    for model_feature in feature_names:
                        if model_feature in mapping and mapping[model_feature]:
                            actual_column = mapping[model_feature]
                            if actual_column in df.columns:
                                actual_mapping[model_feature] = actual_column
                    
                    # Check if we got all required features
                    still_missing = set(feature_names) - set(actual_mapping.keys())
                    if still_missing:
                        return jsonify({
                            'success': False, 
                            'error': f'Could not map all required features. Missing: {", ".join(still_missing)}',
                            'suggestion': 'Try using the "Flexible Dataset" tab for better results with different dataset structures'
                        }), 400
                    
                    # Reorder columns according to mapping
                    X = df[[actual_mapping[feat] for feat in feature_names]].copy()
                    X.columns = feature_names  # Rename to expected feature names
                    mapping_used = True
                else:
                    return jsonify({
                        'success': False, 
                        'error': f'Missing features: {", ".join(missing)}. Try using the "Flexible Dataset" tab for automatic intelligent mapping.',
                        'missing_features': list(missing)
                    }), 400
            else:
                return jsonify({
                    'success': False, 
                    'error': f'Missing features: {", ".join(missing)}. Please set your Groq API key for automatic feature mapping.',
                    'missing_features': list(missing)
                }), 400
        else:
            # All features present, use directly
            X = df[feature_names].copy()
        
        # Scale if necessary
        try:
            if 'Amount' in feature_names and 'Time' in feature_names:
                X[['Amount', 'Time']] = scaler.transform(X[['Amount', 'Time']])
            else:
                X_scaled = scaler.transform(X)
                X = pd.DataFrame(X_scaled, columns=feature_names, index=X.index)
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error scaling features: {str(e)}'}), 400
        
        # Predict
        try:
            X_array = X.values if isinstance(X, pd.DataFrame) else X
            predictions = model.predict(X_array)
            probabilities = model.predict_proba(X_array)
            
            if probabilities.ndim == 2:
                y_prob = probabilities[:, 1] if probabilities.shape[1] > 1 else probabilities[:, 0]
            else:
                y_prob = probabilities
                
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error making predictions: {str(e)}'}), 400
        
        # Add results to original dataframe
        result_df = df.copy()
        result_df['Fraud_Probability'] = y_prob
        result_df['Risk_Score_%'] = y_prob * 100
        result_df['Risk_Level'] = result_df['Risk_Score_%'].apply(risk_level)
        
        # Filter fraud cases
        fraud_cases = result_df[y_prob > 0.5].copy()
        
        if len(fraud_cases) == 0:
            return jsonify({
                'success': True,
                'total_transactions': len(df),
                'fraud_detected': 0,
                'message': 'No fraudulent transactions detected',
                'fraud_reports': []
            }), 200
        
        # Generate narratives for fraud cases
        try:
            explainer = shap.TreeExplainer(model)
            narratives = []
            
            for idx, row in fraud_cases.iterrows():
                original_idx = df.index.get_loc(idx) if isinstance(df.index, pd.Index) else idx
                input_data = X.iloc[[original_idx]]
                probability = y_prob[original_idx]
                
                # Determine severity
                risk_score = probability * 100
                if risk_score < 30:
                    severity = "Low"
                elif risk_score < 60:
                    severity = "Moderate"
                elif risk_score < 85:
                    severity = "High"
                else:
                    severity = "Critical"
                
                # SHAP analysis
                try:
                    shap_values = explainer(input_data)
                    shap_array = shap_values.values[0].flatten()
                    shap_dict = dict(zip(feature_names, shap_array))
                    sorted_features = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
                except:
                    sorted_features = []
                
                # Generate narrative
                narrative = generate_fraud_narrative_single(probability, severity, sorted_features, input_data)
                
                narratives.append({
                    'transaction_index': int(original_idx),
                    'fraud_probability': float(probability),
                    'risk_score': float(risk_score),
                    'severity': severity,
                    'narrative': narrative
                })
            
            # Update analytics BEFORE returning
            analytics_data['total_predictions'] += len(df)
            analytics_data['fraud_detected'] += len(fraud_cases)
            analytics_data['legitimate_detected'] += (len(df) - len(fraud_cases))
            
            # Track by hour
            from datetime import datetime
            hour = datetime.now().hour
            analytics_data['fraud_by_hour'][hour] = analytics_data['fraud_by_hour'].get(hour, 0) + len(fraud_cases)
            
            # Track by risk level and amount stats
            for idx, row in fraud_cases.iterrows():
                original_idx = df.index.get_loc(idx) if isinstance(df.index, pd.Index) else idx
                risk_score = y_prob[original_idx] * 100
                
                if risk_score < 30:
                    severity = "Low"
                elif risk_score < 60:
                    severity = "Moderate"
                elif risk_score < 85:
                    severity = "High"
                else:
                    severity = "Critical"
                
                analytics_data['fraud_by_risk_level'][severity] += 1
                
                # Track amount if available
                if 'Amount' in df.columns:
                    amount = float(row['Amount'])
                    current_min = analytics_data['amount_stats']['min']
                    current_max = analytics_data['amount_stats']['max']
                    
                    if current_min == 0 or amount < current_min:
                        analytics_data['amount_stats']['min'] = amount
                    if amount > current_max:
                        analytics_data['amount_stats']['max'] = amount
            
            return jsonify({
                'success': True,
                'total_transactions': len(df),
                'fraud_detected': len(fraud_cases),
                'fraud_reports': narratives
            }), 200
            
        except Exception as e:
            return jsonify({'success': False, 'error': f'Error generating narratives: {str(e)}'}), 400
    
    except Exception as e:
        return jsonify({'success': False, 'error': f'Unexpected error: {str(e)}'}), 500




def generate_fraud_narrative_single(probability, severity, shap_features, input_data):
    """Generate human-like fraud narrative for a single transaction"""
    # Always use the detailed fallback narrative (more reliable than Groq API)
    
    # Fallback to original narrative generation
    probability_percent = round(probability * 100, 2)
    
    narrative = ""
    
    if probability_percent > 85:
        narrative += (
            f"This transaction has been classified as highly suspicious with a fraud probability "
            f"of {probability_percent}%. The model detected strong anomaly signals "
            f"across multiple behavioral dimensions. "
        )
    elif probability_percent > 60:
        narrative += (
            f"This transaction shows elevated fraud risk with a probability of "
            f"{probability_percent}%. Certain behavioral indicators deviate from normal patterns. "
        )
    else:
        narrative += (
            f"This transaction shows low to moderate anomaly signals with a fraud probability "
            f"of {probability_percent}%. "
        )
    
    narrative += f"It has been categorized under '{severity}' severity level. "
    
    narrative += (
        "The primary factors contributing to this assessment include abnormal transaction "
        "behavior patterns encoded in the model features. "
    )
    
    # Add detailed explanation for top SHAP features
    for feature, value in shap_features[:3]:
        if isinstance(input_data, pd.DataFrame) and feature in input_data.columns:
            feature_value = input_data[feature].values[0]
            
            if feature == "Amount":
                narrative += (
                    f"The transaction amount of {round(float(feature_value),2)} "
                    f"significantly deviates from the average transaction value. "
                )
            
            elif feature == "Time":
                narrative += (
                    "The transaction occurred at a time that statistically differs "
                    "from typical legitimate transaction timing patterns. "
                )
            
            else:
                narrative += (
                    f"The encoded behavioral feature '{feature}' shows strong anomaly intensity "
                    "compared to legitimate transaction clusters. "
                )
    
    narrative += (
        "Based on the combination of these signals, the system concludes that "
        "the transaction aligns closely with known fraudulent behavior patterns."
    )
    
    return narrative


def analyze_single_transaction(rf_model, X_test, X, input_index=0):
    """Analyze a single transaction with SHAP explainability"""
    if isinstance(X_test, pd.DataFrame) and input_index < len(X_test):
        input_data = X_test.iloc[[input_index]]
    else:
        return None
    
    # Prediction
    prediction = rf_model.predict(input_data)[0]
    probability = rf_model.predict_proba(input_data)[0][1]
    
    # Determine severity
    prob_percent = probability * 100
    if prob_percent < 30:
        severity = "Low"
    elif prob_percent < 60:
        severity = "Moderate"
    elif prob_percent < 85:
        severity = "High"
    else:
        severity = "Critical"
    
    # SHAP analysis
    try:
        explainer = shap.TreeExplainer(rf_model)
        shap_values = explainer(input_data)
        
        # Extract values correctly
        shap_array = shap_values.values[0].flatten()
        
        feature_names = X.columns.tolist()
        shap_dict = dict(zip(feature_names, shap_array))
        
        # Sort by impact
        sorted_features = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        top_reasons = sorted_features[:5]
        
    except Exception as e:
        print(f"SHAP analysis error: {str(e)}")
        top_reasons = []
    
    # Feature meaning dictionary
    feature_meaning = {
        "Time": "Transaction occurred at an unusual time",
        "Amount": "Transaction amount is unusually high compared to normal transactions",
        "V14": "Strong fraud-related behavior detected",
        "V17": "High-risk transaction behavior",
        "V12": "Abnormal account activity pattern"
    }
    
    explanation = []
    
    for feature, value in top_reasons:
        readable_reason = feature_meaning.get(feature, "Unusual transaction pattern detected")
        
        if feature in input_data.columns:
            input_value = input_data[feature].values[0]
            
            if value > 0:
                explanation.append(
                    f"{readable_reason}. Observed value: {round(float(input_value), 2)}. This increased fraud risk."
                )
            else:
                explanation.append(
                    f"{readable_reason}. Observed value: {round(float(input_value), 2)}. This reduced fraud risk."
                )
    
    risk = risk_level(probability * 100)
    
    return {
        'prediction': 'Fraud' if prediction == 1 else 'Legitimate',
        'probability': probability,
        'probability_percent': round(probability * 100, 2),
        'risk_level': risk,
        'severity': severity,
        'explanation': explanation,
        'top_reasons': top_reasons
    }

# -----------------------------


def analyze_fraud_batch(rf_model, X_test, X):
    """Analyze all fraud cases in test set with narratives"""
    try:
        # Predict on entire test set
        rf_pred_all = rf_model.predict(X_test)
        rf_prob_all = rf_model.predict_proba(X_test)[:, 1]
        
        # Create results dataframe
        fraud_results = X_test.copy()
        fraud_results["Predicted_Class"] = rf_pred_all
        fraud_results["Fraud_Probability"] = rf_prob_all
        
        # Filter only predicted frauds
        predicted_frauds = fraud_results[fraud_results["Predicted_Class"] == 1].copy()
        
        if len(predicted_frauds) == 0:
            return predicted_frauds
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(rf_model)
        
        all_fraud_explanations = []
        
        # Feature meaning dictionary
        feature_meaning = {
            "Time": "Transaction occurred at an unusual time",
            "Amount": "Transaction amount is unusually high compared to normal transactions",
        }
        
        # Generate explanation for each fraud
        for index in predicted_frauds.index:
            input_data = X_test.loc[[index]]
            
            shap_values = explainer(input_data)
            shap_array = shap_values.values[0].flatten()
            
            feature_names = X.columns.tolist()
            shap_dict = dict(zip(feature_names, shap_array))
            
            sorted_features = sorted(shap_dict.items(), key=lambda x: abs(float(x[1])), reverse=True)
            top_reasons = sorted_features[:3]
            
            explanation_text = ""
            
            for feature, value in top_reasons:
                readable_reason = feature_meaning.get(feature, 
                                "Abnormal behavioral transaction pattern detected")
                
                if value > 0:
                    explanation_text += readable_reason + ". "
            
            all_fraud_explanations.append(explanation_text)
        
        predicted_frauds["Fraud_Explanation"] = all_fraud_explanations
        return predicted_frauds
        
    except Exception as e:
        print(f"Batch analysis error: {str(e)}")
        return pd.DataFrame()


def generate_fraud_reports(rf_model, X_test, X):
    """Generate comprehensive fraud investigation reports"""
    try:
        # Predict entire test set
        rf_pred_all = rf_model.predict(X_test)
        rf_prob_all = rf_model.predict_proba(X_test)[:, 1]
        
        # Create base dataframe
        fraud_df = X_test.copy()
        fraud_df["Predicted_Class"] = rf_pred_all
        fraud_df["Fraud_Probability"] = rf_prob_all
        
        # Filter fraud cases
        fraud_cases = fraud_df[fraud_df["Predicted_Class"] == 1].copy()
        
        if len(fraud_cases) == 0:
            return fraud_cases
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(rf_model)
        all_reports = []
        
        for idx in fraud_cases.index:
            input_data = X_test.loc[[idx]]
            probability = fraud_cases.loc[idx, "Fraud_Probability"]
            
            # Determine severity
            prob_percent = probability * 100
            if prob_percent < 30:
                severity = "Low"
            elif prob_percent < 60:
                severity = "Moderate"
            elif prob_percent < 85:
                severity = "High"
            else:
                severity = "Critical"
            
            shap_values = explainer(input_data)
            shap_array = shap_values.values[0].flatten()
            
            feature_names = X.columns.tolist()
            shap_dict = dict(zip(feature_names, shap_array))
            
            sorted_features = sorted(
                shap_dict.items(),
                key=lambda x: abs(float(x[1])),
                reverse=True
            )
            
            report = generate_fraud_narrative_single(
                probability,
                severity,
                sorted_features,
                input_data
            )
            
            all_reports.append(report)
        
        fraud_cases["Fraud_Report"] = all_reports
        return fraud_cases
        
    except Exception as e:
        print(f"Report generation error: {str(e)}")
        return pd.DataFrame()


def create_fraud_dashboard(probability, severity, confidence_score=85):
    """Create visualization dashboard for fraud analysis"""
    try:
        fraud_probability_percent = probability * 100
        risk_score = fraud_probability_percent
        
        # Create dashboard
        fig = plt.figure(figsize=(10, 6))
        
        # Fraud Probability Bar
        plt.subplot(2, 2, 1)
        plt.bar(["Fraud Probability"], [fraud_probability_percent])
        plt.ylim(0, 100)
        plt.title("Fraud Probability (%)")
        plt.ylabel("Percentage")
        
        # Severity Indicator
        plt.subplot(2, 2, 2)
        severity_map = {
            "Low": 25,
            "Moderate": 50,
            "High": 75,
            "Critical": 100
        }
        plt.bar(["Severity Level"], [severity_map.get(severity, 50)])
        plt.ylim(0, 100)
        plt.title(f"Severity: {severity}")
        
        # Confidence Score
        plt.subplot(2, 2, 3)
        plt.bar(["Model Confidence"], [confidence_score])
        plt.ylim(0, 100)
        plt.title("Model Confidence (%)")
        
        # Overall Risk Summary
        plt.subplot(2, 2, 4)
        plt.axis('off')
        
        prediction_text = "FRAUD" if fraud_probability_percent > 50 else "LEGITIMATE"
        summary_text = f"""
Prediction: {prediction_text}

Probability: {round(fraud_probability_percent, 2)}%
Severity: {severity}
Confidence: {confidence_score}%

Status: Requires Review
"""
        plt.text(0.1, 0.5, summary_text, fontsize=10, verticalalignment='center')
        
        plt.tight_layout()
        return fig
        
    except Exception as e:
        print(f"Dashboard creation error: {str(e)}")
        return None


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
