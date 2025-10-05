import os
import zipfile
import urllib.request
import pandas as pd
from surprise import Dataset, Reader, SVD, KNNBasic, accuracy
from surprise.model_selection import train_test_split

def download_movielens_small(dest_path='ml-latest-small.zip'):
    url = 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip'
    if not os.path.exists(dest_path):
        print("Downloading MovieLens small dataset...")
        urllib.request.urlretrieve(url, dest_path)
    else:
        print("Dataset already downloaded.")
    # unzip
    with zipfile.ZipFile(dest_path, 'r') as z:
        z.extractall('.')  # extracts to folder ml-latest-small

def load_ratings(ratings_path='ml-latest-small/ratings.csv'):
    # ratings.csv has columns: userId, movieId, rating, timestamp
    df = pd.read_csv(ratings_path)
    return df

def build_surprise_dataset(ratings_df):
    # Surprise needs at least user, item, rating columns
    reader = Reader(rating_scale=(0.5, 5.0))  # in this dataset, ratings are from 0.5 to 5.0
    data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)
    return data

def train_and_evaluate(data):
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)
    # You can try different algorithms: SVD, KNNBasic, etc.
    algo = SVD(n_factors=50, reg_all=0.02, random_state=42)
    algo.fit(trainset)
    predictions = algo.test(testset)
    rmse = accuracy.rmse(predictions)
    return algo, trainset, gitutestset, predictions

def get_top_n_recommendations(algo, user_id, all_movie_ids, n=10):
    """
    For a given user, predict ratings for all_movie_ids and return top-n
    that the user hasn't rated yet.
    """
    preds = []
    for movie_id in all_movie_ids:
        # predict returns a Prediction object with .est as predicted rating
        p = algo.predict(user_id, movie_id)
        preds.append(p)
    # sort by estimated rating in descending order
    preds = sorted(preds, key=lambda x: x.est, reverse=True)
    # return top-n
    top_n = preds[:n]
    return top_n

if __name__ == '__main__':
    # Step 1: download and load
    download_movielens_small()
    ratings = load_ratings()

    # Step 2: build Surprise dataset
    data = build_surprise_dataset(ratings)

    # Step 3-4: train and evaluate
    algo, trainset, testset, predictions = train_and_evaluate(data)

    # Step 5: get all unique movie IDs
    all_movies = ratings['movieId'].unique()
    print(f"Total distinct movies: {len(all_movies)}")

    # Suppose we want recommendations for user with userId = 1
    user_to_recommend = 1
    top_preds = get_top_n_recommendations(algo, user_to_recommend, all_movies, n=10)

    print(f"\nTop recommendations for user {user_to_recommend}:")
    for p in top_preds:
        print(f"MovieId {p.iid}, predicted rating = {p.est:.2f}")
