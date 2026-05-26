import numpy as np
import pickle

features = pickle.load(open("features.pkl", "rb"))
image_paths = pickle.load(open("image_paths.pkl", "rb"))


def recommend(query_features, top_k=5):

    # SAFE CHECK
    if features is None or len(features) == 0:
        return ["static/default.jpg"]

    # COSINE SIMILARITY (FIXED)
    norm_features = np.linalg.norm(features, axis=1, keepdims=True)
    norm_query = np.linalg.norm(query_features)

    similarity = np.dot(features, query_features) / (norm_features.flatten() * norm_query + 1e-10)

    indices = np.argsort(similarity)[::-1][:top_k]

    results = []

    for i in indices:
        if i < len(image_paths):
            results.append(image_paths[i])

    # GUARANTEE OUTPUT (IMPORTANT FIX)
    if len(results) == 0:
        results = image_paths[:top_k]

    return results