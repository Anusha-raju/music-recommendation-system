# 🎵 VibeTune: Intelligent Music Analytics & Recommendation Engine

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/framework-Streamlit-FF4B4B)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-green)](https://opensource.org/licenses/MIT)

**VibeTune** is a premium end-to-end Machine Learning and Audio Signal Processing application that profiles, classifies, and recommends music. Built around a robust database of **114,000 tracks**, it features semantic vibe searches, spatial content-based recommendations, a live Apple iTunes public metadata gateway, and an autonomous raw audio feature extraction pipeline utilizing **Librosa**.

---

## ✨ Key Features

### 1. 🔍 Intelligent Search & Recommender
*   **Hybrid Vibe Searching:** Enter natural descriptions (e.g., `"happy energetic acoustic"` or `"sad piano rain"`) leveraging our internal TF-IDF vectorizer for sub-second corpus scans.
*   **Content Similarity:** Uses a high-performance **BallTree Spatial Neighbors** algorithm to instantly find acoustic twins based on mathematical similarity.
*   **No-Duplicate Algorithm:** Cleans track-artist pairs globally to guarantee that recommendations are diverse and unique.

### 2. 🌎 Zero-Key Public Media Engine
*   **Parallel Visual Enrichment:** Integrates Apple iTunes' REST API using multi-threaded `ThreadPoolExecutor` concurrency. Visual card layouts load fully scaled **600x600px high-res artwork** under **~1.2 seconds**.
*   **Live MP3 Audio Player:** Direct integration of 30-second audio stream previews directly into the dashboard.
*   **Global Catalog Search:** Allows searching for literally any song on Earth. If found, the engine uses semantic fallback to extract numerical properties and matches similar tracks in the dataset!

### 3. 🎙️ Audio Signal Processing Pipeline
*   **Raw File Ingestion:** Upload raw MP3 or WAV files directly into the browser.
*   **Structural Extraction:** Uses the `librosa` SDK to extract:
    *   *Dynamic Tempo (BPM) & Beat Tracking*
    *   *Spectral Energy & Mean RMS Amplitude*
    *   *Chroma Energy Normalized Statistics (Keys and Modes)*
    *   *Spectral Flatness & Zero-Crossing Rates (Acousticness / Instrumentalness mappings)*
*   **Heuristic Tuning:** Dynamic sliders allow users to fine-tune "perceived vibes" before submitting the final vector to the predictive ML core.

### 4. 🤖 Multi-Stage ML Predictors
Pre-trained pipelines utilizing `scikit-learn` analyze the signal vectors to output two metrics:
*   **🎭 Genre Profiler:** Multi-class **Random Forest Classifier** predicting across **114 discrete genres**.
*   **🔥 Popularity Estimator:** Continuous **HistGradientBoostingRegressor** calculating theoretical popularity scores (RMSE ~20).

---

## 📂 Repository Structure

```text
├── models/                   # Directory hosting serialized joblib weights
│   ├── genre_classifier.joblib     # Pre-trained Random Forest Model
│   ├── genre_encoder.joblib        # Sklearn Multi-label Encoder
│   ├── popularity_regressor.joblib # HistGradientBoosting Model
│   └── scaler.joblib               # Standard Scaler for feature normalization
│
├── app.py                    # Main Streamlit Dashboard UI & controller
├── audio_extractor.py        # Signal Processing logic (Librosa-to-Vector)
├── recommender.py            # NearestNeighbors Spatial Engine & Deduplicator
├── itunes_helper.py          # Multi-threaded concurrent iTunes REST Client
├── models.py                 # Training pipeline to generate serialized models
├── dataset.csv               # [Add Manually] Library of 114,000 tracks
├── eda.ipynb                 # Jupyter notebook containing initial research
├── requirements.txt          # Python environment package dependency manifest
└── .gitignore                # Config to prevent pushing large datasets/binaries
```

---

## 🛠️ Setup & Installation

Follow these straightforward steps to run the production dashboard locally.

### 1. Clone and Setup Environment
```bash
# Clone repository
git clone https://github.com/your-username/music-recommendation-system.git
cd music-recommendation-system

# Create Python Virtual Environment
python -m venv venv

# Activate environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 2. Install System Dependencies
Install standard Python packages:
```bash
pip install -r requirements.txt
```
*(Note: `librosa` may require system audio decoders like `ffmpeg`. For optimal raw audio uploading support, ensure FFmpeg is installed on your OS).*

### 3. Place Dataset
Download and move your dataset file (`dataset.csv`) into the root directory of this repository. Make sure it has standard columns including: `track_name`, `artists`, `album_name`, `track_genre`, `popularity`, and numerical values like `danceability`, `tempo`, etc.

### 4. Train ML Predictors
Run the ML model builder script once to generate pre-trained pipelines inside the `models/` folder:
```bash
python models.py
```

### 5. Run the Web App Dashboard
Boot up the Streamlit server:
```bash
streamlit run app.py
```
The dashboard will automatically open in your default browser at **`http://localhost:8501`**.

---

## 🚀 Built With
*   **Application Layer:** Python, Streamlit
*   **Numerical Computing & Data:** Pandas, NumPy, Scikit-Learn
*   **Signal Processing:** Librosa (Audio Signal Engine)
*   **Data Visualization:** Matplotlib, Seaborn
*   **Public APIs:** Apple iTunes Search REST Web Services

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.
