import sys
import os
import json
import joblib
import pandas as pd

# Setup path
sys.path.append(os.getcwd())

from rag.enricher.preprocessor import SurveyPreprocessor

def test_sync():
    print("🚀 Starting Preprocessing Synchronization Test...")
    
    # 1. Load expected features
    features_path = "/Users/sdanhash/switchquest-xai/mlruns/0/3d6154dfb8ee46eb972f01d09b3295a8/artifacts/rf_features.pkl"
    
    if not os.path.exists(features_path):
        print(f"❌ Could not find {features_path}. Skipping depth check.")
        feature_names = ["Age", "Gender_OPTION_Female", "Do you follow a specific diet? (you can select more than one option) _OPTION_Vegan"]
    else:
        feature_names = joblib.load(features_path)
        print(f"✅ Loaded {len(feature_names)} feature names from MLflow artifacts.")

    # 2. Setup sample raw data (matching user example)
    raw_data = {
        "Age": "25-34",
        "Gender": "Female",
        "Can you spot sustainable food choices? ": "Definitely not",
        "Do you follow a specific diet? (you can select more than one option) ": ["Vegan", "Flexitarian (little meat, mostly vegetables)"]
    }
    
    # 3. Initialize Preprocessor
    spec_path = "models/preprocessing_spec.json"
    preprocessor = SurveyPreprocessor(spec_path)
    
    # 4. Preprocess
    print("📦 Running preprocessing...")
    processed_df = preprocessor.preprocess(raw_data, feature_names)
    
    # 5. Verify results
    print(f"📊 Processed DataFrame shape: {processed_df.shape}")
    
    # Check specific columns
    checks = {
        "Age": 2, # 25-34 -> 2 in spec
        "Can you spot sustainable food choices? ": 0, # Definitely not -> 0
        "Gender_OPTION_Female": 1.0,
        "Gender_OPTION_Male": 0.0,
        "Do you follow a specific diet? (you can select more than one option) _OPTION_Vegan": 1.0,
        "Do you follow a specific diet? (you can select more than one option) _OPTION_Vegetarian": 0.0
    }
    
    passed = True
    for col, expected in checks.items():
        if col not in processed_df.columns:
            print(f"❌ Missing column: {col}")
            passed = False
            continue
            
        val = processed_df[col].iloc[0]
        if val != expected:
            print(f"❌ {col}: expected {expected}, got {val}")
            passed = False
        else:
            print(f"✅ {col}: {val}")
            
    if passed:
        print("\n✨ SUCCESS: Preprocessing is synchronized with model requirements!")
    else:
        print("\n⚠️ FAILURE: Some features did not match expected values.")

if __name__ == "__main__":
    test_sync()
