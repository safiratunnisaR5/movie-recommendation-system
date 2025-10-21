import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
import pickle
import warnings
warnings.filterwarnings('ignore')

class MovieRecommender:
    def __init__(self, ratings_path='data/ratings.csv', movies_path='data/movies.csv'):
        """
        Initialize the recommender system with data paths
        """
        self.ratings = pd.read_csv(ratings_path)
        self.movies = pd.read_csv(movies_path)
        self.user_similarity_df = None
        self.user_movie_matrix = None
        
    def prepare_data(self):
        """
        Prepare data for modeling
        """
        # Split data
        self.train, self.test = train_test_split(self.ratings, test_size=0.2, random_state=42)
        
        # Create user-movie matrix
        self.user_movie_matrix = self.train.pivot_table(
            index='userId', 
            columns='movieId', 
            values='rating'
        ).fillna(0)
        
    def train_model(self):
        """
        Train the collaborative filtering model
        """
        if self.user_movie_matrix is None:
            self.prepare_data()
            
        # Convert to sparse matrix
        user_movie_sparse = csr_matrix(self.user_movie_matrix.values)
        
        # Calculate user similarity
        user_similarity = cosine_similarity(user_movie_sparse)
        self.user_similarity_df = pd.DataFrame(
            user_similarity,
            index=self.user_movie_matrix.index,
            columns=self.user_movie_matrix.index
        )
        
        # Save model
        self.save_model()
    
    def save_model(self, path='models/user_similarity.pkl'):
        """
        Save trained model to file
        """
        with open(path, 'wb') as f:
            pickle.dump(self.user_similarity_df, f)
    
    def load_model(self, path='models/user_similarity.pkl'):
        """
        Load trained model from file
        """
        with open(path, 'rb') as f:
            self.user_similarity_df = pickle.load(f)
    
    def recommend_movies(self, user_id, n_recommendations=5, min_similar_users=5):
        """
        Recommend movies for a given user
        """
        if self.user_similarity_df is None:
            self.load_model()
            
        # Cold start handling
        if user_id not in self.user_similarity_df.index:
            return self.get_popular_movies(n_recommendations)
        
        # Find similar users
        similar_users = self.user_similarity_df[user_id].sort_values(ascending=False)[1:min_similar_users+1]
        similar_user_ids = similar_users.index
        
        # Get ratings from similar users
        similar_user_ratings = self.user_movie_matrix.loc[similar_user_ids]
        
        # Calculate weighted average
        weighted_ratings = similar_user_ratings.mul(similar_users.values, axis=0)
        mean_ratings = weighted_ratings.sum(axis=0) / similar_users.sum()
        
        # Filter unseen movies
        user_seen_movies = self.user_movie_matrix.loc[user_id]
        unseen_movies = user_seen_movies[user_seen_movies == 0].index
        
        # Get top recommendations
        recommendations = mean_ratings[unseen_movies].sort_values(ascending=False).head(n_recommendations)
        recommendations = pd.DataFrame(recommendations).reset_index()
        recommendations.columns = ['movieId', 'predicted_rating']
        recommendations = recommendations.merge(self.movies, on='movieId')
        
        return recommendations[['title', 'genres', 'predicted_rating']]
    
    def get_popular_movies(self, n=5):
        """
        Get popular movies as fallback
        """
        popular_movies = self.movies.merge(
            self.ratings.groupby('movieId')['rating'].count().reset_index(),
            on='movieId'
        ).sort_values('rating', ascending=False).head(n)
        
        return popular_movies[['title', 'genres']]
    
    def evaluate(self, test_users=100, k=5):
        """
        Evaluate model performance
        """
        if self.test is None:
            self.prepare_data()
            
        user_sample = self.test['userId'].drop_duplicates().sample(
            min(test_users, len(self.test['userId'].unique()))
        )
        hits = 0
        total = 0
        
        for user in user_sample:
            liked = set(self.test[(self.test['userId']==user) & (self.test['rating']>=4)]['movieId'])
            if not liked:
                continue
                
            try:
                recs = self.recommend_movies(user, k)
                recommended_movies = set(recs['movieId'])
                hits += len(liked & recommended_movies)
                total += min(k, len(liked))
            except:
                continue
        
        return hits / total if total > 0 else 0


if __name__ == "__main__":
    # Example usage
    recommender = MovieRecommender()
    recommender.prepare_data()
    recommender.train_model()
    
    print("Recommendations for user 1:")
    print(recommender.recommend_movies(1))
    
    print(f"\\nModel Precision@5: {recommender.evaluate():.2f}")