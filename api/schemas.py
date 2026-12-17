from pydantic import BaseModel


class RecommendationRequest(BaseModel):
    user_id: str
    top_n: int = 10
    model: str = "popularity"


class RecommendationResponse(BaseModel):
    user_id: str
    tracks: list[str]
    model: str
