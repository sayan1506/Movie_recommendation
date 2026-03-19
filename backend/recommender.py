import pandas as pd
import numpy as np
import ast
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

class MovieRecommender:
    def __init__(self, data_path='data/movies_metadata.csv'):
        self.data_path = data_path
        self.df = None
        self.indices = None
        self.tfidf_matrix = None
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
    def preprocess_text(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        words = [self.lemmatizer.lemmatize(word) for word in words if word not in self.stop_words]
        return ' '.join(words)

    def load_data(self):
        print("Loading and preprocessing data...")
        if not os.path.exists(self.data_path):
            print(f"File not found: {self.data_path}")
            return
            
        df = pd.read_csv(self.data_path, low_memory=False)
        
        df['belongs_to_collection'] = df['belongs_to_collection'].fillna('No Collection')
        df['homepage'] = df['homepage'].fillna('No HomePage')
        df = df.drop_duplicates()
        
        df_new = df[['title', 'overview', 'genres', 'vote_average', 'popularity', 'tagline']].copy()
        df_new = df_new.dropna(subset=['title'])
        df_new['overview'] = df_new['overview'].fillna('')
        
        # Ensure numerical columns are correctly typed
        df_new['popularity'] = pd.to_numeric(df_new['popularity'], errors='coerce').fillna(0.0)
        df_new['vote_average'] = pd.to_numeric(df_new['vote_average'], errors='coerce').fillna(0.0)
        
        # Parse genres
        def parse_genres(x):
            try:
                return ' '.join([i["name"] for i in ast.literal_eval(x)])
            except:
                return ''
                
        df_new['genres'] = df_new['genres'].apply(parse_genres)
        df_new['tagline'] = df_new['tagline'].fillna('')
        
        df_new['tags'] = df_new['overview'] + ' ' + df_new['genres'] + ' ' + df_new['tagline']
        print("Preprocessing tags... (this might take a minute)")
        df_new['tags'] = df_new['tags'].apply(self.preprocess_text)
        
        # Reset index to make sure they are sequential
        df_new = df_new.reset_index(drop=True)
        self.df = df_new
        
        # Create mapping of titles to index
        self.indices = pd.Series(df_new.index, index=df_new['title']).drop_duplicates()
        
        print("Building TF-IDF matrix...")
        tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1,2), stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(df_new['tags'])
        print("Recommender model ready!")

    def recommend(self, title, n=10):
        if self.df is None or self.tfidf_matrix is None:
            return []
            
        if title not in self.indices:
            return []

        idx = self.indices[title]
        # Handle duplicate titles by taking the first occurrence
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]

        sim_score = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        
        # Get top n+1 elements (includes the movie itself at index 0)
        similar_idx = sim_score.argsort()[::-1][1:n+1]
        
        recommendations = self.df.iloc[similar_idx][['title', 'genres', 'vote_average', 'popularity']]
        # Convert to list of dicts and handle NaN/Infinity if any
        recommendations = recommendations.fillna(0)
        return recommendations.to_dict(orient='records')
        
    def get_all_titles(self):
        if self.df is None:
            return []
        # Return sorted list of valid string titles
        titles = self.df['title'].dropna().astype(str).unique().tolist()
        return sorted(titles)
        
    def search_titles(self, query):
        if self.df is None:
            return []
        query = query.lower()
        matches = self.df[self.df['title'].str.lower().str.contains(query, na=False)]
        return matches['title'].unique().tolist()[:20]  # Return top 20 matches

# Singleton instance
recommender = MovieRecommender()
