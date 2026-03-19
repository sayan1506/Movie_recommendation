import streamlit as st
import requests
import os

# Default to localhost if BACKEND_URL not set in env
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

st.title("🎬 Movie Recommendation System")
st.markdown("Find similar movies based on what you already like!")

# Fetch available movies from backend
@st.cache_data(ttl=3600)
def fetch_movies():
    response = requests.get(f"{BACKEND_URL}/movies", timeout=10)
    response.raise_for_status()
    return response.json().get("movies", [])

def get_movies():
    try:
        movies = fetch_movies()
        if not movies:
            fetch_movies.clear()
        return movies
    except Exception as e:
        fetch_movies.clear()
        st.error(f"Error connecting to backend: {e}")
        return []

movies = get_movies()

if not movies:
    st.warning("Backend is warming up or not running. Please wait a moment and click the button below.")
    if st.button("🔄 Retry Connection"):
        st.rerun()
else:
    col1, col2 = st.columns([3, 1])
    
    with col1:
        selected_movie = st.selectbox("Select a movie you like:", movies)
        
    with col2:
        num_recs = st.slider("Number of recommendations:", min_value=1, max_value=20, value=5)
        
    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Finding perfect matches for you..."):
            try:
                # Call backend API
                response = requests.get(f"{BACKEND_URL}/recommend", params={"title": selected_movie, "n": num_recs}, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    recommendations = data.get("recommendations", [])
                    
                    if not recommendations:
                        st.info("No recommendations found.")
                    else:
                        st.success("Here are your recommendations!")
                        
                        # Display as styled cards
                        for i, rec in enumerate(recommendations, 1):
                            st.markdown(f"""
                            ### {i}. {rec['title']}
                            **Genres**: {rec['genres'] if rec['genres'] else 'N/A'}  
                            **Rating**: ⭐ {rec['vote_average']} | **Popularity**: 🔥 {rec['popularity']:.2f}
                            """)
                            st.divider()
                else:
                    st.error(f"Could not get recommendations. Backend returned: {response.text}")
            except requests.exceptions.Timeout:
                st.error("Request to backend timed out. The TF-IDF model might still be initializing.")
            except Exception as e:
                st.error(f"Error connecting to backend: {e}")
