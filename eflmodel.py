import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import xgboost as xgb
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from collections import deque
import json 


data = pd.read_csv("League_Results.csv")
league_data = data.iloc[143329:] # taking data from when the modern efl system was created (1992 and beyond)


for col in league_data:
    if pd.api.types.is_string_dtype(league_data[col]) and col != "Season":
        league_data[col] = league_data[col].astype('category')

league_data['Result'] = league_data['Result'].cat.codes
league_data['Season'] = league_data['Season'].str[:4].astype(int)

elo_dict = {}
for element in league_data['HomeTeam']: 
    elo_dict[element] = 1500
for element in league_data['AwayTeam']:
    elo_dict[element] = 1500
form_dict = {}
scored_dict = {}
conceded_dict = {}
for team in elo_dict:
    form_dict[team] = deque(maxlen=5)
    scored_dict[team] = deque(maxlen=5)
    conceded_dict[team] = deque(maxlen=5)


league_data['HomeElo'] = 0.0
league_data['AwayElo'] = 0.0
league_data['EloDifference'] = 0.0
league_data['HomeLast5APPG'] = 0.0
league_data['AwayLast5APPG'] = 0.0
league_data['HomeLast5Scored'] = 0.0
league_data['AwayLast5Scored'] = 0.0
league_data['HomeLast5Conceded'] = 0.0
league_data['AwayLast5Conceded'] = 0.0
#league_data['HomeLast5GoalsScored'] = 0.0
#league_data['AwayLast5GoalsScored'] = 0.0
#league_data['HomeLast5GoalsConceded'] = 0.0
#league_data['AwayLast5GoalsConceded'] = 0.0


def expected_score(home_elo, away_elo):
    x = away_elo - home_elo
    x = x/400
    denom = 1+10**x
    return 1/denom

for index, row in league_data.iterrows():
    home_team = row['HomeTeam']
    away_team = row['AwayTeam']
    result = row['Result']
    league_data.at[index, 'HomeElo'] = elo_dict[home_team] #using this cause .iterrows returns a copy of the row 
    league_data.at[index, 'AwayElo'] = elo_dict[away_team]
    league_data.at[index, 'EloDifference'] = elo_dict[home_team] - elo_dict[away_team]
    league_data.at[index, 'HomeLast5Scored'] = np.sum(form_dict[home_team])
    league_data.at[index, 'AwayLast5Scored'] = np.sum(form_dict[away_team])
    league_data.at[index, 'HomeLast5Conceded'] = np.sum(form_dict[home_team])
    league_data.at[index, 'AwayLast5Conceded'] = np.sum(form_dict[away_team])

    home_actual = result / 2
    away_actual = 1 - home_actual
    home_expected = expected_score(elo_dict[home_team], elo_dict[away_team])
    away_expected = 1 - home_expected

    new_elo_home = elo_dict[home_team] + 20* (home_actual - home_expected)
    new_elo_away = elo_dict[away_team] + 20* (away_actual - away_expected)
    elo_dict[home_team] = new_elo_home
    elo_dict[away_team] = new_elo_away

    if result == 2:
        form_dict[home_team].append(3)
        form_dict[away_team].append(0)
    elif result == 0:
        form_dict[home_team].append(0)
        form_dict[away_team].append(3)
    else:
        form_dict[home_team].append(1)
        form_dict[away_team].append(1)
    scored_dict[home_team].append(row['hGoal'])
    scored_dict[away_team].append(row['aGoal'])
    conceded_dict[home_team].append(row['aGoal'])
    conceded_dict[away_team].append(row['hGoal'])

# print(league_data.head(1000))

X = league_data.drop(columns=['Result', 'Expunged', 'Date', 'hGoal', 'aGoal', 'Score'])
y = league_data.Result

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=0, shuffle=False)
xgb_train = xgb.DMatrix(X_train, y_train, enable_categorical=True)
xgb_test = xgb.DMatrix(X_test, y_test, enable_categorical=True)


params = {
    'objective': 'multi:softprob', # the model outputs a probability classification output
    'num_class': 3, # how many possible outcomes
    'eval_metric': 'mlogloss', # multiclass logarithmic loss
    'max_depth': 3,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'seed': 42
}

n = 100

model = xgb.train(
    params=params,
    dtrain=xgb_train,
    num_boost_round=n
)

xgb_test = xgb.DMatrix(
    X_test,
    label=y_test,
    enable_categorical=True
)

predictions = model.predict(xgb_test)

print(predictions)


y_pred = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2%}")

# mapping: away win:0, draw: 1, home win:2

# baseline = np.mean(y_test == 2)

# print(f"Baseline accuracy: {baseline:.2%}")

# print("Away wins predicted:", np.mean(y_pred == 0))
# print("Draws predicted:", np.mean(y_pred == 1))
# print("Home wins predicted:", np.mean(y_pred == 2))

# print("Actual away wins:", np.mean(y_test == 0))
# print("Actual draws:", np.mean(y_test == 1))
# print("Actual home wins:", np.mean(y_test == 2))

# xgb.plot_importance(model, importance_type='gain')
# plt.show()

# print("Average predicted probabilities:")
# print(np.mean(predictions, axis=0))

model.save_model("model.json")

team_stats = {}

for team in elo_dict:
    team_stats[team] = {
        'elo': elo_dict[team],
        'ppg': float(np.mean(form_dict[team])),
        'goals_scored': float(np.mean(scored_dict[team])),
        'goals_conceded': float(np.mean(conceded_dict[team]))
    }

with open('team_stats.json', 'w') as f:
    json.dump(team_stats, f, indent=4)



