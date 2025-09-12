🏎️ LapLogic – F1 Race Outcome Prediction

A machine learning system that predicts Formula 1 race outcomes and tyre degradation impact by combining lap times, pit stops, weather, and track characteristics. Trained on multi-season data using Pandas, scikit-learn, and XGBoost, achieving 91% accuracy and robust performance across events.

🚀 Features

Data Integration: Merges laps, results, weather, pit stop loss, and track degradation

Safety Car & Rain Flags: Models race disruptions explicitly

Pipeline: Scikit-learn pipeline with feature scaling and XGBoost classifier

Evaluation: Classification report (precision, recall, F1, accuracy) + GroupKFold CV

Performance: 91% accuracy on holdout, 81.4%±2% accuracy in grouped CV

🧠 Tech Stack

Python 3.11

Pandas / NumPy (data processing)

scikit-learn (pipeline, metrics, cross-validation)

XGBoost (core model)

FastF1 (race data API)

Joblib (model persistence)

📁 Data Sources

Lap & Timing Data: FastF1 API

Weather & Pit Stops: Processed from session telemetry

Track Degradation: Custom dataset of degradation ratings

🛠 How to Run

Clone the repo

git clone https://github.com/Githubspruchir/LapLogic
cd LapLogic


Install requirements

pip install -r requirements.txt


Run predictions

set PYTHONPATH=. && python src/predict.py --season 2023 --event "Monaco GP"


Evaluate model performance

set PYTHONPATH=. && python -c "from sklearn.metrics import classification_report; import joblib, pandas as pd; m=sorted(Path('models').glob('clf_*.joblib'))[-1]; b=joblib.load(m); f=sorted(Path('data/processed').glob('train_frame_*.csv'))[-1]; df=pd.read_csv(f); X=df[b['features']].fillna(0); y=df[b['original_target_col']]; print(classification_report(y, b['model'].predict(X)))"

📊 Results

Holdout Evaluation

Accuracy: 91%

Macro F1: 0.91

Cross-Validation (GroupKFold by Season & Event)

Accuracy: 81.4% ± 2.0%

Macro F1: 0.813 ± 0.021

🔮 Future Work

Add lap time regression models

Expand dataset with older seasons

Deploy via API for real-time race strategy
