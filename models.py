import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib

# Define feature sets
NUMERICAL_FEATURES = [
    'danceability', 'energy', 'key', 'loudness', 'mode', 
    'speechiness', 'acousticness', 'instrumentalness', 
    'liveness', 'valence', 'tempo'
]

def train_and_save_models(data_path='dataset.csv', output_dir='models'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # Impute critical categorical values
    df['artists'] = df['artists'].fillna('Unknown')
    df['album_name'] = df['album_name'].fillna('Unknown')
    df['track_name'] = df['track_name'].fillna('Unknown')
    
    # Drop null targets if any
    df = df.dropna(subset=['track_genre', 'popularity'])
    
    # Prepare features & targets
    X = df[NUMERICAL_FEATURES]
    y_genre = df['track_genre']
    y_popularity = df['popularity']
    
    # Encode genres
    le = LabelEncoder()
    y_genre_encoded = le.fit_transform(y_genre)
    joblib.dump(le, os.path.join(output_dir, 'genre_encoder.joblib'))
    
    # Fit & Save Scaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(output_dir, 'scaler.joblib'))
    
    # Split for Genre Classifier
    X_train_g, X_test_g, y_train_g, y_test_g = train_test_split(
        X_scaled, y_genre_encoded, test_size=0.2, random_state=42, stratify=y_genre_encoded
    )
    
    print("Training Genre Classifier (RandomForest)...")
    # RandomForest handles multiclass (114) well and yields reasonable speeds with parallelization
    genre_clf = RandomForestClassifier(
        n_estimators=100, 
        max_depth=20, 
        n_jobs=-1, 
        random_state=42
    )
    genre_clf.fit(X_train_g, y_train_g)
    
    genre_preds = genre_clf.predict(X_test_g)
    genre_acc = accuracy_score(y_test_g, genre_preds)
    print(f"Genre Classification Accuracy (Val): {genre_acc:.4f}")
    joblib.dump(genre_clf, os.path.join(output_dir, 'genre_classifier.joblib'))
    
    # Split for Popularity Regressor
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        X_scaled, y_popularity, test_size=0.2, random_state=42
    )
    
    print("Training Popularity Regressor (HistGradientBoosting)...")
    # HistGradientBoosting is fast and robust for regression
    pop_reg = HistGradientBoostingRegressor(random_state=42)
    pop_reg.fit(X_train_p, y_train_p)
    
    pop_preds = pop_reg.predict(X_test_p)
    pop_rmse = np.sqrt(mean_squared_error(y_test_p, pop_preds))
    print(f"Popularity Regression RMSE (Val): {pop_rmse:.4f}")
    joblib.dump(pop_reg, os.path.join(output_dir, 'popularity_regressor.joblib'))
    
    print("Model training complete! Files saved in folder:", output_dir)

if __name__ == '__main__':
    train_and_save_models()
