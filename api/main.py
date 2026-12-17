from fastapi import FastAPI

from api.schemas import RecommendationRequest, RecommendationResponse


app = FastAPI(title="Hybrid Music Recommendation API")


@app.post("/recommendations", response_model=RecommendationResponse)
def recommendations(request: RecommendationRequest) -> RecommendationResponse:
    return RecommendationResponse(user_id=request.user_id, tracks=[], model=request.model)
