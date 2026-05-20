import librosa
import numpy as np
import os

def extract_audio_features(audio_path):
    """
    Extracts numerical features from an audio file and maps them to Spotify-style 
    audio descriptors using a combination of direct measures and heuristic mappings.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file {audio_path} not found.")
        
    # Load audio file (limiting duration to 60s to optimize processing)
    y, sr = librosa.load(audio_path, duration=60.0)
    
    # 1. Tempo
    # Standard librosa tempo estimation
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    if isinstance(tempo, np.ndarray):
         tempo = float(tempo[0])
    else:
         tempo = float(tempo)
    
    # 2. RMS Energy
    rms = librosa.feature.rms(y=y)
    mean_rms = float(np.mean(rms))
    
    # 3. Loudness
    # Map to decibels. Generally Spotify ranges from -60 to 0 db.
    db = librosa.amplitude_to_db([mean_rms], ref=1.0)[0]
    # Rescale to roughly match Spotify's loudness spread (typically centered around -10db)
    loudness = float(np.clip(db, -60, 0))
    
    # 4. Key & Mode using Chromagram
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    mean_chroma = np.mean(chroma, axis=1)
    key = int(np.argmax(mean_chroma))
    
    # Simplified Key Mode logic (Major vs Minor profile correlation)
    # Major profile: tonic, maj 3rd, perfect 5th (idx: 0, 4, 7)
    # Minor profile: tonic, min 3rd, perfect 5th (idx: 0, 3, 7)
    # We shift vectors and correlate
    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    
    # Rotate profile to key index
    major_rotated = np.roll(major_profile, key)
    minor_rotated = np.roll(minor_profile, key)
    
    corr_maj = np.corrcoef(mean_chroma, major_rotated)[0, 1]
    corr_min = np.corrcoef(mean_chroma, minor_rotated)[0, 1]
    mode = 1 if corr_maj >= corr_min else 0
    
    # 5. Spectral Features for Heuristics
    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    spec_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))
    flatness = np.mean(librosa.feature.spectral_flatness(y=y))
    
    # 6. Heuristic Mapping to High-Level Spotify Features
    # We normalize each feature carefully to fall in [0, 1] range.
    
    # Energy: direct mapping of RMS
    energy = float(np.clip(mean_rms * 4.0, 0.0, 1.0))
    
    # Danceability: combination of strong tempo & low spectral flatness variability
    # Higher tempo + clearer beats = higher danceability
    tempo_norm = np.clip((tempo - 60) / 140.0, 0.0, 1.0)
    danceability = float(np.clip(0.4 * tempo_norm + 0.6 * (1.0 - flatness), 0.1, 0.9))
    
    # Acousticness: lower spectral rolloff indicates less high-frequency digital noise
    # Less average energy also tends toward acoustic signals
    acousticness = float(np.clip(1.0 - (spec_rolloff / (sr / 2)), 0.0, 1.0))
    
    # Speechiness: high zero crossing rate and centroid usually indicate speech/vocals
    speechiness = float(np.clip(zcr * 3.0, 0.0, 1.0))
    
    # Instrumentalness: spectral flatness. Pure instruments have high flatness or distinct harmonics.
    # If the variance of RMS is low, it might be consistent instrumentals.
    instrumentalness = float(np.clip(flatness * 2.0, 0.0, 1.0))
    
    # Valence: high tempo + major mode = happy; low tempo + minor mode = sad
    valence_base = 0.5
    if mode == 1:
        valence_base += 0.15
    else:
        valence_base -= 0.15
    valence_base += (tempo - 100) / 200.0
    valence = float(np.clip(valence_base, 0.05, 0.95))
    
    # Liveness: short bursts of transient energy (peaks in RMS vs mean RMS)
    liveness = float(np.clip(np.std(rms) * 2.0, 0.05, 0.8))
    
    feature_vector = {
        'danceability': danceability,
        'energy': energy,
        'key': key,
        'loudness': loudness,
        'mode': mode,
        'speechiness': speechiness,
        'acousticness': acousticness,
        'instrumentalness': instrumentalness,
        'liveness': liveness,
        'valence': valence,
        'tempo': tempo
    }
    
    return feature_vector

if __name__ == '__main__':
    # Optional local debug mode
    import sys
    if len(sys.argv) > 1:
        res = extract_audio_features(sys.argv[1])
        print("Extracted Vector:")
        for k, v in res.items():
            print(f" - {k}: {v:.4f}")
