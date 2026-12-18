from fastapi import FastAPI
from inference import predict_match
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET"],
    allow_headers=["*"]
)

@app.get("/predict")
def predict(home_team: str, away_team: str):
    probabilities = predict_match(
        home_team, away_team, 2026, "Premier League", 1
    )

    return {
        "home_win": str(f"{float(probabilities[2] * 100):.3f}%"),
        "draw": str(f"{float(probabilities[1] * 100):.3f}%"),
        "away_win": str(f"{float(probabilities[0] * 100):.3f}%")
    }