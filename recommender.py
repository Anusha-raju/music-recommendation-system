import pandas as pd
import numpy as np
import os
import joblib
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

NUMERICAL_FEATURES = [
    'danceability', 'energy', 'key', 'loudness', 'mode', 
    'speechiness', 'acousticness', 'instrumentalness', 
    'liveness', 'valence', 'tempo'
]

class MusicRecommender:
    def __init__(self, data_path='dataset.csv', scaler_path='models/scaler.joblib'):
        print("Initializing Recommender...")
        self.df = pd.read_csv(data_path)
        self.df['artists'] = self.df['artists'].fillna('Unknown')
        self.df['album_name'] = self.df['album_name'].fillna('Unknown')
        self.df['track_name'] = self.df['track_name'].fillna('Unknown')
        
        # Deduplicate to prevent same track appearing multiple times in recommendations
        self.df = self.df.drop_duplicates(subset=['track_name', 'artists']).reset_index(drop=True)
        
        # Prepare search text combination
        self.df['search_text'] = (
            self.df['track_name'] + " " + 
            self.df['artists'] + " " + 
            self.df['album_name'] + " " + 
            self.df['track_genre']
        ).str.lower()
        
        # Fit numerical Scaler (or load saved one)
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        else:
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
            self.scaler.fit(self.df[NUMERICAL_FEATURES])
        
        self.X_scaled = self.scaler.transform(self.df[NUMERICAL_FEATURES])
        
        # Build NearestNeighbors tree
        print("Building BallTree for content recommendations...")
        self.nn = NearestNeighbors(n_neighbors=10, algorithm='ball_tree')
        self.nn.fit(self.X_scaled)
        
        # Fit TF-IDF for text-based search
        print("Fitting TF-IDF for text search...")
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        self.tfidf_matrix = self.tfidf.fit_transform(self.df['search_text'])
        
    def search_by_text(self, query, top_n=10):
        """Returns tracks matching the query string via TF-IDF cosine similarity."""
        query = query.lower()
        query_vec = self.tfidf.transform([query])
        cosine_similarities = linear_kernel(query_vec, self.tfidf_matrix).flatten()
        
        # Filter zero similarities (unless all are zero)
        top_indices = cosine_similarities.argsort()[:-top_n-1:-1]
        results = self.df.iloc[top_indices].copy()
        results['score'] = cosine_similarities[top_indices]
        return results[results['score'] > 0]
        
    def get_recommendations_for_track(self, track_id, top_n=10):
        """Recommends tracks similar to the given track_id based on numerical features."""
        matches = self.df[self.df['track_id'] == track_id]
        if len(matches) == 0:
            return pd.DataFrame()
        
        idx = matches.index[0]
        query_vector = self.X_scaled[idx].reshape(1, -1)
        
        distances, indices = self.nn.kneighbors(query_vector, n_neighbors=top_n + 1)
        
        # Exclude the track itself
        rec_indices = indices[0][1:]
        rec_distances = distances[0][1:]
        
        recs = self.df.iloc[rec_indices].copy()
        recs['similarity_score'] = 1 / (1 + rec_distances) # map distance to similarity
        return recs

    def recommend_by_features(self, feature_vector, top_n=10):
        """Given a 1D feature vector, finds the nearest neighbor tracks."""
        feature_vector = np.array(feature_vector).reshape(1, -1)
        query_vector = self.scaler.transform(feature_vector)
        
        distances, indices = self.nn.kneighbors(query_vector, n_neighbors=top_n)
        recs = self.df.iloc[indices[0]].copy()
        recs['similarity_score'] = 1 / (1 + distances[0])
        return recs
