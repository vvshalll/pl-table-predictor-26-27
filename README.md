# Premier League 2026/27 Table Predictor

Predicts the final Premier League table from the standings on 20 December 2026.

## Method
- Linear regression on two features: points per game so far and last season's points.
- Target: points per game over the rest of the season.
- Trained on seasons from 2001/02 to 2025/26.
- 100,000 simulations give title, top 4 and relegation probabilities.

## Results
Backtest mean error (each season predicted from earlier seasons only): 5.9 points,
against 7.0 for projecting the current pace.

See `predicted_table_2026_27.csv`.

## Man United: unlucky or bad?
Both. After 15 games: 11 points against 19.4 expected, 19 goals from 26.8 expected,
and 32 conceded against 29.6 expected. Source: https://xg.football/competitions/england-premier-league/xg

## Run it
    pip install -r requirements.txt
    git clone https://github.com/datasets/football-datasets
    python pl_predict.py football-datasets/datasets/premier-league
    streamlit run app.py

## Limitations
- Ignores xG, injuries, transfers and fixture difficulty.
- Promoted clubs are given an assumed 35 points for last season.
- Current standings are typed into the script by hand.
- Simulated team results are independent of each other.

## Data
Past results: https://github.com/datasets/football-datasets
