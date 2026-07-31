"""
Collaborative Filtering Recommendation Engine
Cosine Similarity + SVD
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse.linalg import svds


def load_data():
    # MovieLens-style synthetic dataset
    np.random.seed(42)
    n_users  = 50
    n_movies = 20

    movies = [
        "Inception", "The Dark Knight", "Interstellar", "The Matrix",
        "Avengers", "Iron Man", "Joker", "Parasite", "Tenet",
        "Dunkirk", "1917", "Oppenheimer", "Dune", "Avatar",
        "Titanic", "The Godfather", "Pulp Fiction", "Forrest Gump",
        "The Shawshank Redemption", "Gladiator"
    ]

    data = []
    for user_id in range(1, n_users + 1):
        n_rated = np.random.randint(5, 15)
        rated_movies = np.random.choice(movies, n_rated, replace=False)
        for movie in rated_movies:
            rating = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.10, 0.20, 0.35, 0.30])
            data.append({"user_id": user_id, "movie": movie, "rating": rating})

    return pd.DataFrame(data), movies


def build_matrix(df):
    matrix = df.pivot_table(index="user_id", columns="movie", values="rating", fill_value=0)
    return matrix


def get_recommendations(user_id, top_n=5):
    df, movies = load_data()
    matrix     = build_matrix(df)

    if user_id not in matrix.index:
        return [], f"User ID {user_id} not found. Try 1–50."

    # SVD
    U, sigma, Vt = svds(matrix.values.astype(float), k=10)
    sigma_diag    = np.diag(sigma)
    predicted     = np.dot(np.dot(U, sigma_diag), Vt)
    predicted_df  = pd.DataFrame(predicted, index=matrix.index, columns=matrix.columns)

    # Get movies the user hasn't rated
    user_ratings   = matrix.loc[user_id]
    unrated_movies = user_ratings[user_ratings == 0].index.tolist()

    user_preds = predicted_df.loc[user_id, unrated_movies]
    top_movies = user_preds.sort_values(ascending=False).head(top_n)

    recommendations = [
        {"movie": movie, "score": round(float(score), 2)}
        for movie, score in top_movies.items()
    ]

    # Also compute cosine similarity for display
    sim_matrix = cosine_similarity(matrix.values)
    sim_df     = pd.DataFrame(sim_matrix, index=matrix.index, columns=matrix.index)
    similar_users = sim_df[user_id].sort_values(ascending=False).iloc[1:4].index.tolist()

    return recommendations, similar_users
