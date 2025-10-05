# 🏎️ **LapLogic – F1 Race Strategy Intelligence**

**LapLogic** is an advanced Formula 1 race outcome and strategy prediction system that merges historical FastF1 telemetry, weather, tyre degradation, and driver behavior into a unified AI-driven framework.  
It predicts finishing probabilities, optimal tyre strategies, and race disruptions using machine learning and contextual retrieval (RAG).

---

## 🚀 **Key Features**

### 🧩 1. Unified Data Integration
- Combines **laps**, **results**, **weather**, **pit loss**, **tyre degradation**, **overtake difficulty**, and **DRS zones**
- Automatically fetches and caches race data via **FastF1**

### 🌧️ 2. Safety Car & Rain Simulation
- Models **multiple safety car events** with start + duration inputs  
- Incorporates **rain intensity classes (1–4)** mapped to mm/hr thresholds  
- Dynamically predicts **tyre crossover points** (slick ↔ inter ↔ wet) based on precipitation and track water depth

### ⚙️ 3. Retrieval-Augmented Generation (RAG)
- Retrieves **similar past races** by embedding stint structures, weather, and SC density  
- Informs the strategy planner with **historically comparable race profiles**

### 🧠 4. Core ML Engine
- Optimized **LightGBM** model trained on seasons 2018–2024  
- Feature scaling, imbalance correction, and per-driver rolling form features  
- **91 %+ holdout accuracy**, stable cross-season generalization

### 🕹️ 5. Monte Carlo Simulator
- Simulates hundreds of stochastic race evolutions  
- Incorporates SC/rain randomness, compound degradation curves, and pit-window flexibility  
- Outputs **expected finish probabilities** and **risk-adjusted strategy ranking**

### 🔍 6. Modular Architecture
- Reproducible model I/O (`src/model_utils.py`)  
- Historical embeddings + vector DB for retrieval (`src/embed_races.py`, `src/retrieval.py`)  
- Extensible temporal module hooks (future GRU/LSTM/TFT support)

---

## 🧱 **Tech Stack**

| Component | Technology |
|------------|-------------|
| Language | Python 3.11 |
| Data | Pandas / NumPy |
| ML Pipeline | scikit-learn + LightGBM |
| Retrieval | FAISS / Nearest Neighbors + NumPy embeddings |
| Simulation | Custom Monte Carlo engine |
| API Data | FastF1 |
| Persistence | Joblib + JSON metrics |
| Visualization | (Optional) Streamlit Dashboard |

---

---

## 📊 **Performance**

| Metric | Holdout | Cross-Validation (Grouped by Season/Event) |
|---------|----------|--------------------------------------------|
| **Accuracy** | 91 %  | 82 % ± 1.8 % |
| **Macro F1** | 0.91  | 0.816 ± 0.019  |

---


---

## 🧠 **Data Sources**

- **FastF1 API:** Lap, telemetry, results, weather  
- **Custom CSVs:**
  - `Driver-OverallRTG-EXP-RAC-AWA-PAC.csv`
  - `Track-Difficulty-PitStopLossseconds-Degradation.csv`
  - `TrackGrandPrix-DifficultyofOvertakingRankEasytoHard-NumberofDRSZones.csv`

---

## 🔮 **Future Work**
- GRU/LSTM temporal sequence model for lap-level evolution  
- Real-time dashboard with live race updates  
- Strategy auto-recommendation via reinforcement simulation  
- MLflow + CI/CD metrics tracking  

---

## ⚡ **Quick Start**


# 1. Train
```bash
scripts/train.bat --years 2018 2019 2020 2021 2022 2023 2024
```
# 2. Build RAG DB
```bash
scripts/rag_build.bat
```
# 3. Predict interactively
```bash
scripts/predict.bat
```
# 4. View metrics
```bash
scripts/eval.bat
```

## 🏁 Example Output
```yaml
[INFO] Using model: clf_20251005.joblib
[INFO] 2024 Monza  Driver 44  Grid P3 → Target P6  Stops=2
[INFO] Rain: laps 20–25, 45–52 (Moderate→Heavy)
[INFO] Safety Cars: laps 15–17, 32–33
[INFO] Total laps: 53   Track degradation: Medium

ACHIEVABLE: YES   (score=0.874)
Strategy suggestion:
  Lap  1–18  Medium
  Lap 19–25  Inter
  Lap 26–33  Hard
  Lap 34–52  Medium
```




