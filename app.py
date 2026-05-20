import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display

# Import our local modules
from recommender import MusicRecommender
from audio_extractor import extract_audio_features
from itunes_helper import enrich_tracks_with_itunes, search_global_itunes

# Set page layout
st.set_page_config(
    page_title="VibeTune: Music Analytics & Recommender",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
        color: #E0E0E0;
    }
    .metric-card {
        background-color: #1E2430;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #384256;
        margin-bottom: 15px;
    }
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
    }
    /* Spotify Style Card Design */
    .spotify-card {
        background-color: #181818;
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #282828;
        margin-bottom: 10px;
    }
    .spotify-title {
        font-weight: 700;
        font-size: 1.05em;
        color: white;
        overflow: hidden;
        text-overflow: ellipsis;
        display: -webkit-box;
        -webkit-line-clamp: 1;
        -webkit-box-orient: vertical;
    }
    .spotify-artist {
        color: #b3b3b3;
        font-size: 0.88em;
        overflow: hidden;
        text-overflow: ellipsis;
        display: -webkit-box;
        -webkit-line-clamp: 1;
        -webkit-box-orient: vertical;
    }
    </style>
    """, unsafe_allow_html=True)

# Define feature constants
NUMERICAL_FEATURES = [
    'danceability', 'energy', 'key', 'loudness', 'mode', 
    'speechiness', 'acousticness', 'instrumentalness', 
    'liveness', 'valence', 'tempo'
]

KEY_MAPPING = {
    0: 'C', 1: 'C#/Db', 2: 'D', 3: 'D#/Eb', 4: 'E', 5: 'F', 
    6: 'F#/Gb', 7: 'G', 8: 'G#/Ab', 9: 'A', 10: 'A#/Bb', 11: 'B'
}

# --- Cached Data & Model Loading ---
@st.cache_resource
def load_recommender():
    return MusicRecommender(data_path='dataset.csv', scaler_path='models/scaler.joblib')

@st.cache_resource
def load_ml_models():
    models_dir = 'models'
    if not os.path.exists(os.path.join(models_dir, 'genre_classifier.joblib')):
        return None, None, None
    
    genre_clf = joblib.load(os.path.join(models_dir, 'genre_classifier.joblib'))
    pop_reg = joblib.load(os.path.join(models_dir, 'popularity_regressor.joblib'))
    genre_enc = joblib.load(os.path.join(models_dir, 'genre_encoder.joblib'))
    scaler = joblib.load(os.path.join(models_dir, 'scaler.joblib'))
    return genre_clf, pop_reg, genre_enc, scaler

# Initialize
recommender = load_recommender()
genre_clf, pop_reg, genre_enc, scaler = load_ml_models()

# --- Sidebar ---
st.sidebar.title("🎵 VibeTune Portal")
st.sidebar.markdown("---")
st.sidebar.info("🌐 **Live iTunes Engine Active**: Album artwork and MP3 previews are automatically fetched 100% free with zero credentials required!")

st.sidebar.markdown("""
**Features Active:**
- **📊 Insights:** Perform deep visual EDA.
- **🔍 Recommender:** Match vibes semantically & spatially.
- **🎙️ Audio Extractor:** Predict from uploads locally.
""")
st.sidebar.markdown("---")

# Check if model exists and show status
if genre_clf is None:
    st.sidebar.warning("⚠️ ML Models not detected. Run `models.py`.")
else:
    st.sidebar.info("🟢 ML Predictors Active")

# --- Track Results Visual Renderer ---
def render_results_visual(df_results):
    if df_results.empty:
        st.info("No matching results to display.")
        return
        
    # Parallelized Apple iTunes Query
    with st.spinner("Fetching Live Art & Previews from iTunes..."):
        df_final = enrich_tracks_with_itunes(df_results)
        
    has_images = 'image_url' in df_final.columns and df_final['image_url'].dropna().shape[0] > 0
    
    if has_images:
        st.markdown("### ✨ Recommendations Grid")
        # Process 2 columns grid
        cols_per_row = 2
        for i in range(0, len(df_final), cols_per_row):
            chunk = df_final.iloc[i:i+cols_per_row]
            cols = st.columns(cols_per_row)
            for j, (idx, track) in enumerate(chunk.iterrows()):
                with cols[j]:
                    art = track.get('image_url') or "https://www.scdn.co/scannables/svg/signature.svg"
                    audio = track.get('preview_url')
                    sc = track.get('similarity_score', track.get('score', 0))
                    
                    sub_c1, sub_c2 = st.columns([1, 2])
                    with sub_c1:
                        st.image(art, use_container_width=True)
                    with sub_c2:
                        st.markdown(f"""
                        <div class="spotify-card">
                            <div class="spotify-title" title="{track['track_name']}">{track['track_name']}</div>
                            <div class="spotify-artist">{track['artists']}</div>
                            <div style="font-size: 0.85em; color:#1DB954; font-weight:bold; margin-top:3px;">Genre: {track['track_genre'].title()}</div>
                            <div style="font-size: 0.8em; color:#888;">Match Score: {sc:.3f}</div>
                        </div>
                        """, unsafe_allow_html=True)
                        if audio:
                            st.audio(audio, format="audio/mp3")
                        else:
                            st.caption("🔇 Audio snippet unavailable.")
    else:
        st.markdown("### ✨ Recommendations List")
        st.dataframe(
            df_final[['track_name', 'artists', 'track_genre', 'popularity']].rename(
                columns={'track_name':'Track', 'artists':'Artist', 'track_genre':'Genre'}
            ), 
            use_container_width=True
        )

# --- Main Content ---
st.title("🎵 VibeTune: Music Analytics & Recommender")
tab2, tab1, tab3 = st.tabs(["🔍 Smart Recommender", "📊 Insights & Extended EDA", "🎙️ Audio Uplink & Predictor"])

# ================== TAB 1: INSIGHTS & EDA ==================
with tab1:
    st.header("📊 Expanded Exploratory Data Analysis")
    st.markdown("""
    This dashboard explores core musical patterns across **114,000 songs** and **114 unique genres** in our dataset.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distribution of Track Popularity")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(recommender.df['popularity'], bins=40, kde=True, color='#1DB954', ax=ax)
        ax.set_title("Popularity Distribution Across Spotify Dataset")
        st.pyplot(fig)
        
    with col2:
        st.subheader("Genre Heatmap: Mood Correlations")
        # Allow selecting specific numeric features
        selected_features = st.multiselect(
            "Select Audio Features for Matrix",
            NUMERICAL_FEATURES,
            default=['danceability', 'energy', 'loudness', 'valence', 'tempo', 'acousticness']
        )
        
        if len(selected_features) > 1:
            corr = recommender.df[selected_features].corr()
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(corr, annot=True, cmap="viridis", fmt=".2f", ax=ax)
            st.pyplot(fig)
            
    st.markdown("---")
    st.subheader("Genre Characteristics Radar / Profile Lookup")
    genre_list = sorted(recommender.df['track_genre'].unique())
    selected_genre = st.selectbox("Select a Genre to Inspect:", genre_list, index=genre_list.index('sad') if 'sad' in genre_list else 0)
    
    genre_stats = recommender.df[recommender.df['track_genre'] == selected_genre][NUMERICAL_FEATURES].mean()
    overall_stats = recommender.df[NUMERICAL_FEATURES].mean()
    
    # Display comparison df
    comparison_df = pd.DataFrame({
        f'Genre Mean ({selected_genre})': [genre_stats[f] for f in NUMERICAL_FEATURES],
        'Global Mean': [overall_stats[f] for f in NUMERICAL_FEATURES]
    }, index=NUMERICAL_FEATURES)
    st.dataframe(comparison_df.style.highlight_max(axis=1, color="#2E3B50"), use_container_width=True)

# ================== TAB 2: RECOMENDER ==================
with tab2:
    st.header("🔍 Smart Recommendation System")
    
    rec_mode = st.radio("Recommendation Source", ["✍️ Describe with Text (e.g. 'sad rain piano')", "🎶 Based on an Existing Song"])
    
    if rec_mode == "✍️ Describe with Text (e.g. 'sad rain piano')":
        user_query = st.text_input("Search query (Keywords, Genre, Mood):", placeholder="e.g. acoustic chill guitar")
        n_recs = st.slider("Number of recommendations:", 4, 20, 8, key="text_slider")
        
        if user_query:
            with st.spinner("Searching corpus..."):
                results = recommender.search_by_text(user_query, top_n=n_recs)
                
            if not results.empty:
                render_results_visual(results)
            else:
                st.warning("No direct text matches. Try words like 'sleep', 'happy', 'indie', 'rock'.")
                
    else:
        # iTunes search toggle
        search_global = st.checkbox("🌎 Search Live iTunes Global Catalog (Highly Recommended!)", value=True)
            
        search_song = st.text_input("Type Song Name or Artist to Find Match:", placeholder="e.g. Yesterday Beatles")
        if search_song:
            if search_global:
                # LIVE GLOBAL SEARCH
                options, err = search_global_itunes(search_song)
                if err:
                    st.error(f"iTunes API Error: {err}")
                elif not options:
                    st.warning("No matching tracks found in the Apple catalog.")
                else:
                    selected_opt = st.selectbox(
                        "Select iTunes track to generate recommendations from:",
                        options=options,
                        format_func=lambda o: o['display']
                    )
                    
                    if selected_opt:
                        st.markdown("#### 🌍 Chosen iTunes Track:")
                        tcol1, tcol2 = st.columns([1, 4])
                        with tcol1:
                            if selected_opt['image']: st.image(selected_opt['image'], width=100)
                        with tcol2:
                            st.markdown(f"**{selected_opt['name']}** by *{selected_opt['artist']}*")
                            if selected_opt['preview']: st.audio(selected_opt['preview'])
                            
                        if st.button("⚡ Run Recommendations for this Global Song"):
                            with st.spinner("Matching track vectors via semantic backup..."):
                                backup_match = recommender.search_by_text(f"{selected_opt['name']} {selected_opt['artist']}", top_n=1)
                                if not backup_match.empty:
                                    # Leverage the local feature vectors of the closest metadata match
                                    closest_song = backup_match.iloc[0]
                                    v_list = [closest_song[f] for f in NUMERICAL_FEATURES]
                                    recs = recommender.recommend_by_features(v_list, top_n=8)
                                    render_results_visual(recs)
                                else:
                                    # Fallback 2: Just search by artist/name directly 
                                    recs = recommender.search_by_text(f"{selected_opt['name']} {selected_opt['artist']}", top_n=8)
                                    render_results_visual(recs)
            else:
                # OFFLINE SEARCH
                matches = recommender.df[
                    recommender.df['track_name'].str.contains(search_song, case=False) | 
                    recommender.df['artists'].str.contains(search_song, case=False)
                ].head(15)
                
                if not matches.empty:
                    selected_song_str = st.selectbox(
                        "Select correct song to find similarities:",
                        options=matches.apply(lambda row: f"{row['track_name']} | {row['artists']} ({row['track_id']})", axis=1)
                    )
                    
                    target_id = selected_song_str.split(" (")[-1][:-1]
                    
                    if st.button("Generate Similar Recommendations"):
                        with st.spinner("Calculating feature similarities..."):
                            recs = recommender.get_recommendations_for_track(target_id, top_n=8)
                            
                        render_results_visual(recs)
                else:
                    st.warning("No matching tracks in local library. " + ("Try turning on 'Search Live Spotify' above!" if sp else "Try another song name."))

# ================== TAB 3: AUDIO ANALYSIS ==================
with tab3:
    st.header("🎙️ Raw Audio Ingestion & Predictive Pipeline")
    st.markdown("""
    Upload your audio file (WAV/MP3). VibeTune will extract structural features using **Librosa**, let you tweak "perceived vibes", 
    and use ML Models to predict its **Genre** and **Popularity**.
    """)
    
    uploaded_file = st.file_uploader("Upload Audio Sample (WAV or MP3)", type=["wav", "mp3"])
    
    if uploaded_file is not None:
        # Save uploaded file locally temporary
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())
            
        st.audio(temp_path, format='audio/wav')
        
        with st.spinner("Ingesting audio & extracting features with Librosa..."):
            try:
                features = extract_audio_features(temp_path)
                st.success("Extraction Successful!")
            except Exception as e:
                st.error(f"Error reading file: {e}")
                features = None
                
        if features:
            # --- Visualization ---
            st.subheader("🌊 Audio Waveform Visualization")
            y, sr = librosa.load(temp_path, duration=15.0)
            fig, ax = plt.subplots(figsize=(12, 3))
            librosa.display.waveshow(y, sr=sr, ax=ax, color="#34ebc6")
            ax.set_title("Uploaded Track Amplitude Envelope (First 15 Seconds)")
            st.pyplot(fig)
            
            # Clean up file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            # Layout for feature display and sliders
            col_l, col_r = st.columns([1, 1.5])
            
            with col_l:
                st.subheader("🎯 Direct Extracted Values")
                # Direct stats card
                st.markdown(f"""
                <div class="metric-card">
                    <h4>Extracted Dynamics:</h4>
                    <ul>
                        <li><b>Estimated Tempo:</b> {features['tempo']:.1f} BPM</li>
                        <li><b>Loudness:</b> {features['loudness']:.2f} dB</li>
                        <li><b>Detected Key:</b> {KEY_MAPPING.get(features['key'], 'Unknown')} ({'Major' if features['mode'] == 1 else 'Minor'})</li>
                        <li><b>Signal Energy:</b> {features['energy']:.3f}</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
                
            with col_r:
                st.subheader("🎛️ Vibe Sliders (Tweak Propensity)")
                st.caption("These high-level features were estimated from spectral proxies. Feel free to adjust based on what you hear:")
                
                user_danceability = st.slider("Danceability", 0.0, 1.0, float(features['danceability']), step=0.05)
                user_acousticness = st.slider("Acousticness", 0.0, 1.0, float(features['acousticness']), step=0.05)
                user_valence = st.slider("Valence (Positive vibe)", 0.0, 1.0, float(features['valence']), step=0.05)
                user_speechiness = st.slider("Speechiness (Vocals)", 0.0, 1.0, float(features['speechiness']), step=0.05)
                user_instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, float(features['instrumentalness']), step=0.05)
                user_liveness = st.slider("Liveness", 0.0, 1.0, float(features['liveness']), step=0.05)
                
            # Prepare the complete final vector
            final_vector = {
                'danceability': user_danceability,
                'energy': float(features['energy']),
                'key': int(features['key']),
                'loudness': float(features['loudness']),
                'mode': int(features['mode']),
                'speechiness': user_speechiness,
                'acousticness': user_acousticness,
                'instrumentalness': user_instrumentalness,
                'liveness': user_liveness,
                'valence': user_valence,
                'tempo': float(features['tempo'])
            }
            
            st.markdown("---")
            st.subheader("🚀 Machine Learning Pipeline Execution")
            
            if genre_clf is None:
                st.warning("Models are currently not loaded. Re-train models to run predictions.")
            else:
                if st.button("Analyze File & Predict Values"):
                    # Format to DataFrame for prediction
                    X_new = pd.DataFrame([final_vector])[NUMERICAL_FEATURES]
                    X_new_scaled = scaler.transform(X_new)
                    
                    # 1. Predict Genre
                    genre_idx = genre_clf.predict(X_new_scaled)[0]
                    predicted_genre = genre_enc.inverse_transform([genre_idx])[0]
                    
                    # Probabilities for confidence (optional but elegant)
                    genre_probs = genre_clf.predict_proba(X_new_scaled)[0]
                    top_3_indices = np.argsort(genre_probs)[-3:][::-1]
                    top_3_genres = genre_enc.inverse_transform(top_3_indices)
                    top_3_confs = genre_probs[top_3_indices]
                    
                    # 2. Predict Popularity
                    est_pop = pop_reg.predict(X_new_scaled)[0]
                    est_pop = max(0, min(100, est_pop))
                    
                    # Display Results
                    r_c1, r_c2 = st.columns(2)
                    
                    with r_c1:
                        st.markdown(f"""
                        <div class="metric-card" style="text-align:center;">
                            <h3>🎭 Predicted Genre</h3>
                            <h1 style="color:#1DB954;">{predicted_genre.title()}</h1>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown("**Alternative Top Confidences:**")
                        for i in range(3):
                            st.write(f"- {top_3_genres[i].title()}: *{top_3_confs[i]*100:.1f}% confidence*")
                            
                    with r_c2:
                        st.markdown(f"""
                        <div class="metric-card" style="text-align:center;">
                            <h3>🔥 Estimated Popularity</h3>
                            <h1 style="color:#ff4b4b;">{est_pop:.1f} / 100</h1>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.progress(float(est_pop / 100.0))
                        
                    st.markdown("---")
                    st.subheader("🎵 Find Similar Songs in Database based on this Upload")
                    # Build 1D list ordered properly
                    vector_list = [final_vector[k] for k in NUMERICAL_FEATURES]
                    recs = recommender.recommend_by_features(vector_list, top_n=6)
                    render_results_visual(recs)
