import xgboost as xgb
import pandas as pd
import json

model = xgb.Booster()
model.load_model("model.json") #load model

with open("team_stats.json", "r") as f:
    team_stats = json.load(f) #converts json to python dict

def predict_match(home_team, away_team, season, division, tier):

    home_stats = team_stats[home_team]
    away_stats = team_stats[away_team]

    features = {
        'Season': season,
        'HomeTeam': home_team,
        'AwayTeam': away_team,
        'Division': division,
        'Tier': tier,
        'HomeElo': home_stats['elo'],
        'AwayElo': away_stats['elo'],
        'EloDifference': home_stats['elo'] - away_stats['elo'],
        'HomeLast5APPG': home_stats['ppg'],
        'AwayLast5APPG': away_stats['ppg'],
        'HomeLast5Scored': home_stats['goals_scored'],
        'AwayLast5Scored': away_stats['goals_scored'],
        'HomeLast5Conceded': home_stats['goals_conceded'],
        'AwayLast5Conceded': away_stats['goals_conceded']
    }
    new_match = pd.DataFrame([features])
    for col in new_match:
        if pd.api.types.is_string_dtype(new_match[col]):
            new_match[col] = new_match[col].astype('category')
    match = xgb.DMatrix(new_match, enable_categorical=True)

    predictions = model.predict(match)

    return predictions[0] # returns first element in a 2d array 



