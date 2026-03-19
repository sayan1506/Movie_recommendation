from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from recommender import recommender
from contextlib import asynccontextmanager
import os

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model on startup
    print("Initializing Movie Recommender API...")
    if not os.path.exists('data/movies_metadata.csv'):
        print("WARNING: data/movies_metadata.csv not found! Recommender won't work.")
    else:
        recommender.load_data()
    yield
    # Clean up (if needed)
    pass

app = FastAPI(title="Movie Recommender API", lifespan=lifespan)

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    if recommender.df is None:
        return {"status": "Error", "message": "Model not loaded. Please check data/movies_metadata.csv"}
    return {"status": "OK", "message": "Movie Recommender API is running!", "total_movies": len(recommender.df)}

@app.get("/movies")
def get_movies():
    titles = recommender.get_all_titles()
    return {"movies": titles}

@app.get("/search")
def search_movies(query: str = Query(..., min_length=1)):
    titles = recommender.search_titles(query)
    return {"movies": titles}

@app.get("/recommend")
def recommend_movie(title: str, n: int = Query(10, ge=1, le=50)):
    recs = recommender.recommend(title, n)
    if not recs:
        raise HTTPException(status_code=404, detail=f"Movie '{title}' not found or no recommendations available.")
    return {"recommendations": recs}
