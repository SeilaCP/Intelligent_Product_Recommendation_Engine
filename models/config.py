POPULARITY = {"ranking_types": ("play_count", "unique_listeners")}
IMPLICIT_ALS = {"factors": (32, 64, 128), "regularization": (0.01, 0.1)}
CONTENT_KNN = {"metric": ("cosine", "euclidean"), "k": (10, 20, 50)}
LIGHTFM = {
    "components": (32, 64, 128),
    "loss": ("warp", "bpr"),
    "epochs": 30,
}
