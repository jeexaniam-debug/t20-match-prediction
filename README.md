# 🏏 Cricket Analytics & Machine Learning Pipeline
### IPL & Rajasthan Royals (RR) Performance Optimization & Predictive Modeling

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.7%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Project Overview

This project delivers an end-to-end Data Science and Machine Learning solution for modern T20 cricket analytics, featuring an in-depth empirical case study on the **Rajasthan Royals (RR)** franchise across recent Indian Premier League (IPL 2022–2026) seasons and international T20 matches.

Built upon **200,999 ball-by-ball deliveries**, **883 matches**, and **141 tournament competitions**, the pipeline addresses three core challenges in sports analytics:
1. **Franchise Strategy Optimization**: Diagnosing match-phase strengths, toss biases, batting efficiency, and bowling discipline for Rajasthan Royals.
2. **Pre-Match Outcome Forecasting**: Classifying match winners based on venue dynamics, toss decisions, and team head-to-head records.
3. **In-Game Predictive Intelligence**: Estimating dynamic 1st innings final totals and real-time 2nd innings chase win probabilities ball-by-ball.

---

## 📂 Repository & Project Structure

```text
RR/
│
├── Project.ipynb                     # Fully executed Jupyter Notebook with visual plots & analysis
├── final_code.py                     # Modular, reproducible end-to-end Python pipeline
├── README.md                         # Project documentation and technical manual
│
├── outputs/                          # High-resolution generated charts and evaluation curves
│   ├── rr_season_performance.png     # RR win percentage across IPL 2022-2026
│   ├── rr_toss_impact.png            # Win % when winning/losing toss & batting/fielding first
│   ├── rr_top_batsmen.png            # Top run scorers, strike rates & boundary rates
│   ├── rr_top_bowlers.png            # Top wicket-takers, economies & dot-ball percentages
│   ├── rr_phase_performance.png      # Powerplay vs Middle vs Death overs breakdown
│   ├── match_winner_model_comparison.png # Classifier benchmark (Accuracy & ROC-AUC)
│   ├── score_prediction_actual_vs_pred.png # Regressor evaluation (Actual vs Predicted fit)
│   └── feature_importance.png        # Top feature drivers of 1st innings total score
│
└── data/ (in project root)
    ├── ball_by_ball.csv              # Delivery-level records (200,999 rows)
    ├── matches.csv                   # Match metadata, toss, venue, results (883 rows)
    ├── competitions.csv              # Tournament competition mapping (IPL & T20Is)
    ├── teams.csv                     # Team names & unique IDs
    └── playing_eleven.csv            # Player lineup and role records
```

---

## 🔍 Key Insights & Franchise Analytics (Rajasthan Royals)

### 1. Toss Impact & Match Strategy
- **Chasing Dominance**: Rajasthan Royals achieved a **55.2% – 60.0% win rate when fielding first (chasing)** compared to only **35.7% – 37.5% when batting first (defending)**.
- **Actionable Takeaway**: Prioritize bowling first upon winning the toss unless surface degradation is extreme.

### 2. Match Phase Breakdown (RPO = Runs Per Over)
| Match Phase | Overs | RR Batting Run Rate | RR Bowling Economy | Net Differential | Strategic Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Powerplay** | 1–6 | **9.28 RPO** | **8.12 RPO** | **+1.16 RPO** | 🟢 Elite Advantage |
| **Middle Overs** | 7–15 | **8.22 RPO** | **8.41 RPO** | **-0.19 RPO** | 🟡 Consolidation Needed |
| **Death Overs** | 16–20 | **9.98 RPO** | **9.94 RPO** | **+0.04 RPO** | 🟠 Tight Margins |

### 3. Top Batsmen (Min. 100 Balls Faced)
- **Yashasvi Jaiswal**: 2,304 runs | Strike Rate: 149.80 | Average: 36.57 | Boundary%: **73.44%**
- **Sanju Samson**: 1,636 runs | Strike Rate: 144.40 | Average: 34.81 | Boundary%: 66.87%
- **Jos Buttler**: 1,614 runs | Strike Rate: 139.14 | Average: 40.35 | Boundary%: 66.29%
- **Vaibhav Sooryavanshi**: 1,028 runs | Strike Rate: **217.34** | Average: 44.70 | Boundary%: **87.55%**

### 4. Top Bowling Arsenal (Min. 120 Balls Bowled)
- **Yuzvendra Chahal**: 70 wickets | Economy: 8.15 | Strike Rate: 15.96
- **Trent Boult**: 47 wickets | Economy: 7.84 | Dot Ball%: **42.41%**
- **Sandeep Sharma**: 46 wickets | Economy: 8.79 | Strike Rate: 19.48
- **Jofra Archer**: 41 wickets | Economy: 8.83 | Dot Ball%: **38.30%**

---

## 🤖 Machine Learning Models & Benchmarks

### 1. Match Winner Prediction (Classification)
- **Goal**: Predict match victor prior to first ball based on venue historical tendencies, toss winner, toss decision, stage, and team matchup.
- **Preprocessing**: `ColumnTransformer` applying `OneHotEncoder` for categorical factors and `StandardScaler` for continuous metrics.

| Classifier | Test Accuracy | ROC-AUC Score | Primary Strength |
| :--- | :---: | :---: | :--- |
| **Gradient Boosting** | **64.50%** | **0.6649** | Captures non-linear toss-venue interactions |
| **Random Forest** | 62.13% | **0.6690** | Robust against categorical feature variance |
| **Logistic Regression** | 60.36% | 0.6470 | Baseline interpretable probabilistic model |

---

### 2. Dynamic 1st Innings Score Forecasting (Regression)
- **Goal**: Real-time forecast of 1st innings total at any over between overs 5 and 18.
- **Engineered Features**: Cumulative score, wickets lost, Current Run Rate (CRR), runs scored in last 5 overs, wickets lost in last 5 overs, and venue country.

| Regressor Model | $R^2$ Score | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | **0.6857** | **15.52 runs** | **21.55 runs** |
| **Random Forest Regressor** | 0.6791 | 15.51 runs | 21.77 runs |
| **Ridge Regression** | 0.6696 | 15.95 runs | 22.09 runs |

*Feature Importance shows that Current Run Rate (CRR), Cumulative Score, and Wickets Lost account for over 78% of the predictive weight.*

---

### 3. Real-Time Chase Win Probability Simulator (Chase Engine)
- **Goal**: Probability calculator for 2nd innings chasing team conditioned on:
  $$\text{Input State} = [\text{Runs Remaining}, \text{Balls Remaining}, \text{Wickets Lost}, \text{CRR}, \text{RRR}]$$
- **Model**: Regularized Calibrated Logistic Engine achieving **79.98% accuracy** on ball-by-ball game states.

#### Live Simulation Demonstration:
*Scenario: Target = 180 runs*
1. **At 10.0 overs (82/2)**: Needs 99 off 60 balls | CRR = 8.20, RRR = 9.90 $\rightarrow$ **Chasing Win Prob: 59.3%**
2. **At 15.0 overs (135/3)**: Needs 46 off 30 balls | CRR = 9.00, RRR = 9.20 $\rightarrow$ **Chasing Win Prob: 79.9%**
3. **At 18.0 overs (155/6)**: Needs 26 off 12 balls | CRR = 8.61, RRR = 13.00 $\rightarrow$ **Chasing Win Prob: 42.5%**

---

## 🛠️ Installation & Quickstart

### Prerequisites
- Python 3.10, 3.11, 3.12, 3.13, or 3.14
- Conda or virtual environment (recommended)

### 1. Clone / Navigate to Directory
```bash
cd c:\Users\jeexa\Downloads\RR
```

### 2. Install Required Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter nbclient
```

### 3. Run the Standalone Script
Execute the full analytical and ML pipeline from terminal:
```bash
python final_code.py
```

### 4. Interactive Jupyter Notebook
Open the notebook in JupyterLab, VS Code, or Jupyter Notebook:
```bash
jupyter notebook Project.ipynb
```

---

## 📊 Deliverables Checklist

- [x] **Complete Data Ingestion**: Clean ingestion of `ball_by_ball.csv`, `matches.csv`, and reference tables.
- [x] **Vectorized Extras Calculation**: Accurate scoring logic matching official scorecard totals.
- [x] **Rajasthan Royals Deep-Dive**: Season analysis, toss impact, player efficiency, and phase breakdown.
- [x] **3 Machine Learning Models**: Winner Classifier, Score Regressor, and Chase Probability Simulator.
- [x] **8 Publication-Ready Plots**: Saved automatically to `outputs/`.
- [x] **Executed Jupyter Notebook**: Fully run and documented in `Project.ipynb`.
- [x] **Modular Python Script**: Standalone execution in `final_code.py`.
