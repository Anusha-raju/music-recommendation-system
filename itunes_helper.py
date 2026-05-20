import requests
import pandas as pd
import concurrent.futures
import re

ITUNES_SEARCH_URL = "https://itunes.apple.com/search"

def _query_itunes_single(artist, track_name):
    """Performs a single API fetch to Apple iTunes."""
    # Clean name (remove featuring or brackets for better iTunes matching)
    clean_track = re.sub(r'\(.*?\)|feat\..*', '', track_name).strip()
    clean_artist = re.sub(r',.*|&.*', '', artist).strip() # primary artist
    
    params = {
        "term": f"{clean_artist} {clean_track}",
        "media": "music",
        "entity": "song",
        "limit": 1
    }
    
    try:
        resp = requests.get(ITUNES_SEARCH_URL, params=params, timeout=3.5)
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("results", [])
            if results:
                song = results[0]
                # Scale up image from 100x100 to 600x600px for gorgeous look!
                img_100 = song.get("artworkUrl100", "")
                img_600 = img_100.replace("100x100bb", "600x600bb") if img_100 else None
                return {
                    "image_url": img_600,
                    "preview_url": song.get("previewUrl")
                }
    except Exception:
        pass
    return {"image_url": None, "preview_url": None}

def enrich_tracks_with_itunes(df_recs):
    """
    Takes a recommendations dataframe and concurrently fetches metadata
    for all songs in parallel using a ThreadPoolExecutor.
    Returns the enriched dataframe containing 'image_url' and 'preview_url'.
    """
    if df_recs.empty:
        return df_recs
        
    df = df_recs.copy()
    # Convert dataframe rows into artist/track tuples
    items = list(zip(df['artists'], df['track_name']))
    
    # Use high performance parallel threads to query Apple simultaneously!
    enriched_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(items)) as executor:
        futures = [executor.submit(_query_itunes_single, artist, track) for artist, track in items]
        for f in concurrent.futures.as_completed(futures):
            pass # wait for all to finish in background
            
        # Gather exact ordered results
        results = [f.result() for f in futures]
        
    # Map vectors to new columns
    df['image_url'] = [r['image_url'] for r in results]
    df['preview_url'] = [r['preview_url'] for r in results]
    
    return df

def search_global_itunes(query):
    """Queries Apple catalog globally for search terms and formats choices."""
    if not query:
        return None, None
        
    params = {
        "term": query,
        "media": "music",
        "entity": "song",
        "limit": 5
    }
    
    try:
        resp = requests.get(ITUNES_SEARCH_URL, params=params, timeout=4.0)
        if resp.status_code != 200:
            return None, f"iTunes returned status code {resp.status_code}"
            
        results = resp.json().get("results", [])
        if not results:
            return None, None
            
        options = []
        for t in results:
            img_100 = t.get("artworkUrl100", "")
            img_600 = img_100.replace("100x100bb", "600x600bb") if img_100 else None
            opt = {
                'display': f"{t.get('trackName')} | {t.get('artistName')} ({t.get('collectionName', 'Single')})",
                'id': t.get('trackId'),
                'name': t.get('trackName'),
                'artist': t.get('artistName'),
                'image': img_600,
                'preview': t.get('previewUrl')
            }
            options.append(opt)
        return options, None
    except Exception as e:
        return None, str(e)

if __name__ == '__main__':
    # Quick test benchmark
    import time
    test_df = pd.DataFrame({
        'artists': ['Beatles', 'Billie Eilish', 'Coldplay'],
        'track_name': ['Yesterday', 'Bad Guy', 'Yellow']
    })
    s = time.time()
    res = enrich_tracks_with_itunes(test_df)
    print(f"Concurrently enriched 3 tracks in {(time.time() - s):.3f} seconds!")
    print(res[['track_name', 'image_url', 'preview_url']])
