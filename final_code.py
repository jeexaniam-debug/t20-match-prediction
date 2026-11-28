"""
Cricket Analytics & Machine Learning Project: IPL & Rajasthan Royals (RR) Performance Optimization & Predictive Modeling
===========================================================================================================================
Author: Data Science & Analytics Team
Dataset: ball_by_ball.csv, matches.csv, competitions.csv, teams.csv, playing_eleven.csv

This standalone script performs:
1. Data loading and feature engineering (calculates exact delivery runs and match phases).
2. Deep-dive franchise analytics for Rajasthan Royals (RR) across IPL 2022-2026:
   - Season-by-season win percentage
   - Toss impact (chasing vs defending)
   - Top batsmen (Strike Rate, Average, Boundary %)
   - Top bowlers (Wickets, Economy, Strike Rate, Dot-Ball %)
   - Phase-wise comparison (Powerplay, Middle, Death)
3. Machine Learning Model 1: Match Winner Classification (Logistic Regression, Random Forest, Gradient Boosting).
4. Machine Learning Model 2: In-Game Final Score Regression (Ridge, Random Forest, Gradient Boosting).
5. Machine Learning Model 3: Real-Time Chase Win Probability Simulator.
6. Saves high-resolution publication charts to the 'outputs/' directory.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    mean_absolute_error,
    r2_score,
    mean_squared_error,
    classification_report,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

# Visualisation styling
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.sans-serif': 'Arial', 'font.size': 11})


def load_and_preprocess_data(output_dir="outputs"):
    """Load relational CSV files and engineer ball-by-ball runs and phase labels."""
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 80)
    print("1. LOADING AND PREPROCESSING DATASETS")
    print("=" * 80)

    bbb = pd.read_csv("ball_by_ball.csv")
    matches = pd.read_csv("matches.csv")
    competitions = pd.read_csv("competitions.csv")
    teams = pd.read_csv("teams.csv")
    playing_eleven = pd.read_csv("playing_eleven.csv")

    print(f"• Loaded {len(bbb):,} deliveries across {len(matches):,} matches.")
    print(f"• Competitions: {len(competitions):,} | Teams: {len(teams):,} | Playing XI: {len(playing_eleven):,}")

    # Vectorized true total runs per ball calculation (batsman runs + extras)
    is_wide_or_nb = bbb['extras_type'].isin(['wide', 'Overstep'])
    is_bye_or_lb = bbb['extras_type'].isin(['byes', 'legbyes', 'other'])
    is_penalty = bbb['extras_type'] == 'Penalty'

    extra_runs = np.where(
        is_wide_or_nb,
        1 + np.where(bbb['extras_2_runs'] > 0, bbb['extras_2_runs'], 0),
        np.where(
            is_bye_or_lb,
            np.where(bbb['extras_2_runs'] > 0, bbb['extras_2_runs'], 1),
            np.where(is_penalty, 5, 0),
        ),
    )
    bbb['total_ball_runs'] = bbb['runs'] + extra_runs

    # Phase categorization
    def get_phase(over):
        if over <= 6:
            return 'Powerplay (1-6)'
        elif over <= 15:
            return 'Middle Overs (7-15)'
        else:
            return 'Death Overs (16-20)'

    bbb['phase'] = bbb['overid'].apply(get_phase)
    print("✅ Total runs and match phases engineered successfully.\n")
    return bbb, matches, competitions, teams, playing_eleven


def analyze_rajasthan_royals(bbb, matches, competitions, output_dir="outputs"):
    """Conduct thorough analytics and visualizations for Rajasthan Royals (RR, Team ID: 3)."""
    print("=" * 80)
    print("2. RAJASTHAN ROYALS (RR) FRANCHISE ANALYTICS (IPL 2022–2026)")
    print("=" * 80)

    rr_id = 3
    rr_matches = matches[
        (matches['home_team_id'] == rr_id) | (matches['away_team_id'] == rr_id)
    ].copy()
    rr_matches = rr_matches[rr_matches['win_team_id'].notna()].copy()
    rr_matches['rr_won'] = (rr_matches['win_team_id'] == rr_id).astype(int)
    rr_matches = rr_matches.merge(
        competitions[['comp_id', 'comp_name', 'season']], on='comp_id', how='left'
    )

    # 1. Season-by-Season Performance
    season_summary = rr_matches.groupby('season').agg(
        matches=('match_id', 'count'),
        wins=('rr_won', 'sum')
    ).reset_index()
    season_summary['losses'] = season_summary['matches'] - season_summary['wins']
    season_summary['win_pct'] = (season_summary['wins'] / season_summary['matches']) * 100

    print("\n--- RR Season-Wise Performance (IPL 2022–2026) ---")
    print(season_summary.to_string(index=False))

    plt.figure(figsize=(9, 5))
    ax = sns.barplot(
        data=season_summary, x='season', y='win_pct', palette='coolwarm', hue='season', legend=False
    )
    plt.title('Rajasthan Royals (RR) Win Percentage by IPL Season (2022–2026)', fontsize=13, fontweight='bold', pad=12)
    plt.ylabel('Win Percentage (%)', fontsize=11)
    plt.xlabel('Season', fontsize=11)
    plt.ylim(0, 100)
    for p in ax.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax.annotate(f'{h:.1f}%', (p.get_x() + p.get_width() / 2., h),
                        ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 4), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rr_season_performance.png'), dpi=300)
    plt.close()

    # 2. Toss Decision Impact
    rr_toss = rr_matches.copy()
    rr_toss['toss_result'] = np.where(rr_toss['toss_win_team_id'] == rr_id, 'RR Won Toss', 'RR Lost Toss')
    rr_toss_summary = rr_toss.groupby(['toss_result', 'toss_opted']).agg(
        matches=('match_id', 'count'),
        wins=('rr_won', 'sum')
    ).reset_index()
    rr_toss_summary['win_pct'] = (rr_toss_summary['wins'] / rr_toss_summary['matches']) * 100

    print("\n--- RR Toss Impact & Strategy ---")
    print(rr_toss_summary.to_string(index=False))

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=rr_toss_summary, x='toss_result', y='win_pct', hue='toss_opted', palette='Set2')
    plt.title('RR Win %: Impact of Toss Decision (Chasing vs Defending)', fontsize=13, fontweight='bold', pad=12)
    plt.ylabel('Win %', fontsize=11)
    plt.xlabel('Toss Result', fontsize=11)
    plt.ylim(0, 100)
    for p in ax.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax.annotate(f'{h:.1f}%', (p.get_x() + p.get_width() / 2., h),
                        ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rr_toss_impact.png'), dpi=300)
    plt.close()

    # 3. Batsmen Analysis
    rr_bat = bbb[bbb['batting_team_id'] == rr_id]
    rr_batsmen = rr_bat.groupby('striker_name').agg(
        runs=('runs', 'sum'),
        balls=('match_id', 'count'),
        fours=('is_four', 'sum'),
        sixes=('is_six', 'sum'),
        dismissals=('is_wicket', 'sum')
    ).reset_index()
    rr_batsmen = rr_batsmen[rr_batsmen['balls'] >= 100].copy()
    rr_batsmen['strike_rate'] = (rr_batsmen['runs'] / rr_batsmen['balls']) * 100
    rr_batsmen['average'] = np.where(rr_batsmen['dismissals'] > 0, rr_batsmen['runs'] / rr_batsmen['dismissals'], rr_batsmen['runs'])
    rr_batsmen['boundary_pct'] = ((rr_batsmen['fours']*4 + rr_batsmen['sixes']*6) / rr_batsmen['runs']) * 100
    rr_batsmen = rr_batsmen.sort_values(by='runs', ascending=False)

    print("\n--- Top RR Run-Scorers (Min 100 Balls) ---")
    print(rr_batsmen.head(8)[['striker_name', 'runs', 'balls', 'strike_rate', 'average', 'boundary_pct']].to_string(index=False))

    plt.figure(figsize=(10, 5))
    top_bat = rr_batsmen.head(8)
    ax = sns.barplot(data=top_bat, x='striker_name', y='runs', palette='rocket', hue='striker_name', legend=False)
    plt.title('Top Run Scorers for Rajasthan Royals', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Player', fontsize=11)
    plt.ylabel('Total Runs', fontsize=11)
    plt.xticks(rotation=25, ha='right')
    for p in ax.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax.annotate(f'{int(h)}', (p.get_x() + p.get_width() / 2., h),
                        ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rr_top_batsmen.png'), dpi=300)
    plt.close()

    # 4. Bowlers Analysis
    rr_bowl = bbb[bbb['bowling_team_id'] == rr_id]
    rr_bowlers = rr_bowl.groupby('bowler_name').agg(
        total_runs_conceded=('total_ball_runs', 'sum'),
        wickets=('is_wicket', 'sum'),
        balls=('match_id', 'count'),
        dots=('runs', lambda x: ((x == 0) & (rr_bowl.loc[x.index, 'total_ball_runs'] == 0)).sum())
    ).reset_index()
    rr_bowlers = rr_bowlers[rr_bowlers['balls'] >= 120].copy()
    rr_bowlers['overs'] = rr_bowlers['balls'] / 6
    rr_bowlers['economy'] = rr_bowlers['total_runs_conceded'] / rr_bowlers['overs']
    rr_bowlers['strike_rate'] = np.where(rr_bowlers['wickets'] > 0, rr_bowlers['balls'] / rr_bowlers['wickets'], np.nan)
    rr_bowlers['dot_pct'] = (rr_bowlers['dots'] / rr_bowlers['balls']) * 100
    rr_bowlers = rr_bowlers.sort_values(by='wickets', ascending=False)

    print("\n--- Top RR Bowlers (Min 120 Balls) ---")
    print(rr_bowlers.head(8)[['bowler_name', 'wickets', 'economy', 'strike_rate', 'dot_pct']].to_string(index=False))

    plt.figure(figsize=(10, 5))
    top_bowl = rr_bowlers.head(8)
    ax = sns.barplot(data=top_bowl, x='bowler_name', y='wickets', palette='mako', hue='bowler_name', legend=False)
    plt.title('Top Wicket Takers for Rajasthan Royals', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Player', fontsize=11)
    plt.ylabel('Wickets', fontsize=11)
    plt.xticks(rotation=25, ha='right')
    for p in ax.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax.annotate(f'{int(h)}', (p.get_x() + p.get_width() / 2., h),
                        ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rr_top_bowlers.png'), dpi=300)
    plt.close()

    # 5. Phase-by-Phase Dynamics
    rr_phase_bat = rr_bat.groupby('phase').agg(
        runs=('total_ball_runs', 'sum'),
        balls=('match_id', 'count')
    ).reset_index()
    rr_phase_bat['run_rate'] = (rr_phase_bat['runs'] / rr_phase_bat['balls']) * 6

    rr_phase_bowl = rr_bowl.groupby('phase').agg(
        runs_conceded=('total_ball_runs', 'sum'),
        balls=('match_id', 'count')
    ).reset_index()
    rr_phase_bowl['economy'] = (rr_phase_bowl['runs_conceded'] / rr_phase_bowl['balls']) * 6

    phase_df = rr_phase_bat[['phase', 'run_rate']].merge(rr_phase_bowl[['phase', 'economy']], on='phase')
    phase_df['net_diff'] = phase_df['run_rate'] - phase_df['economy']

    print("\n--- RR Phase Breakdown (Batting Run Rate vs Bowling Economy) ---")
    print(phase_df.to_string(index=False))

    plt.figure(figsize=(8, 5))
    phase_melt = phase_df.melt(id_vars='phase', value_vars=['run_rate', 'economy'], var_name='Metric', value_name='Rate')
    phase_melt['Metric'] = phase_melt['Metric'].replace({'run_rate': 'Batting Run Rate', 'economy': 'Bowling Economy'})
    ax = sns.barplot(data=phase_melt, x='phase', y='Rate', hue='Metric', palette='viridis')
    plt.title('RR Phase Breakdown: Batting Run Rate vs Bowling Economy', fontsize=12, fontweight='bold', pad=12)
    plt.ylabel('Runs Per Over (RPO)', fontsize=11)
    plt.xlabel('Match Phase', fontsize=11)
    for p in ax.patches:
        h = p.get_height()
        if not np.isnan(h) and h > 0:
            ax.annotate(f'{h:.2f}', (p.get_x() + p.get_width() / 2., h),
                        ha='center', va='bottom', fontsize=10, fontweight='bold', xytext=(0, 3), textcoords='offset points')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'rr_phase_performance.png'), dpi=300)
    plt.close()

    print("✅ RR franchise analysis completed and charts saved.\n")


def train_match_winner_classifier(matches, output_dir="outputs"):
    """Train and evaluate Machine Learning models to predict the Match Winner."""
    print("=" * 80)
    print("3. MACHINE LEARNING MODEL 1: MATCH WINNER PREDICTION (CLASSIFICATION)")
    print("=" * 80)

    m_df = matches[
        matches['win_team_id'].notna() & (matches['home_team_id'].notna()) & (matches['away_team_id'].notna())
    ].copy()
    m_df['target_win'] = (m_df['win_team_id'] == m_df['home_team_id']).astype(int)
    m_df['toss_winner_is_home'] = (m_df['toss_win_team_id'] == m_df['home_team_id']).astype(int)
    m_df['toss_opted'] = m_df['toss_opted'].fillna('Fielding')
    m_df['venue_country'] = m_df['venue_country'].fillna('Unknown')
    m_df['stage'] = m_df['stage'].fillna('League')

    # Venue historical toss win conversion rate
    venue_stats = m_df.groupby('venue_id').agg(
        total_matches=('match_id', 'count'),
        toss_win_match_win=('toss_win_team_id', lambda x: (x == m_df.loc[x.index, 'win_team_id']).mean())
    ).reset_index()
    venue_stats.rename(columns={'toss_win_match_win': 'venue_toss_win_rate'}, inplace=True)
    m_df = m_df.merge(venue_stats, on='venue_id', how='left')
    m_df['venue_toss_win_rate'] = m_df['venue_toss_win_rate'].fillna(0.5)

    winner_features = ['home_team', 'away_team', 'venue_country', 'toss_winner_is_home', 'toss_opted', 'stage', 'knock_out', 'venue_toss_win_rate']
    X_winner = m_df[winner_features]
    y_winner = m_df['target_win']

    cat_cols = ['home_team', 'away_team', 'venue_country', 'toss_opted', 'stage']
    num_cols = ['toss_winner_is_home', 'knock_out', 'venue_toss_win_rate']

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
            ('num', StandardScaler(), num_cols)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_winner, y_winner, test_size=0.2, random_state=42, stratify=y_winner
    )

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=42)
    }

    results = {}
    best_clf_name = None
    best_acc = 0

    for name, clf in models.items():
        pipe = Pipeline([('prep', preprocessor), ('model', clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        results[name] = {'pipeline': pipe, 'accuracy': acc, 'roc_auc': auc, 'y_pred': y_pred}
        if acc > best_acc:
            best_acc = acc
            best_clf_name = name
        print(f"🔥 {name:20s} | Test Accuracy: {acc*100:.2f}% | ROC-AUC: {auc:.4f}")

    print(f"\n✅ Best Classifier: {best_clf_name} (Accuracy: {best_acc*100:.2f}%)")
    print("\nDetailed Classification Report for Best Model:")
    print(classification_report(y_test, results[best_clf_name]['y_pred']))

    # Plot Comparison
    res_df = pd.DataFrame([
        {'Model': k, 'Accuracy (%)': v['accuracy']*100, 'ROC-AUC': v['roc_auc']}
        for k, v in results.items()
    ])

    fig, ax1 = plt.subplots(figsize=(8.5, 4.5))
    ax2 = ax1.twinx()
    x = np.arange(len(res_df))
    w = 0.35
    ax1.bar(x - w/2, res_df['Accuracy (%)'], width=w, color='#1f77b4', label='Accuracy (%)')
    ax2.bar(x + w/2, res_df['ROC-AUC'], width=w, color='#ff7f0e', label='ROC-AUC')
    ax1.set_xticks(x)
    ax1.set_xticklabels(res_df['Model'])
    ax1.set_ylabel('Accuracy (%)', color='#1f77b4', fontsize=11)
    ax2.set_ylabel('ROC-AUC Score', color='#ff7f0e', fontsize=11)
    ax1.set_ylim(40, 80)
    ax2.set_ylim(0.4, 0.9)
    plt.title('Match Winner Prediction - Classifier Benchmark Comparison', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'match_winner_model_comparison.png'), dpi=300)
    plt.close()

    return results[best_clf_name]['pipeline']


def train_innings_score_regressor(bbb, matches, output_dir="outputs"):
    """Train dynamic regression model to forecast final 1st innings total at any over."""
    print("=" * 80)
    print("4. MACHINE LEARNING MODEL 2: INNINGS SCORE REGRESSION (OVERS 5–18)")
    print("=" * 80)

    inn1_df = bbb[bbb['innings'] == 1].copy()
    match_totals = inn1_df.groupby('match_id')['total_ball_runs'].sum().reset_index()
    match_totals.rename(columns={'total_ball_runs': 'final_score'}, inplace=True)

    over_stats = inn1_df.groupby(['match_id', 'overid']).agg(
        over_runs=('total_ball_runs', 'sum'),
        over_wickets=('is_wicket', 'sum')
    ).reset_index()

    over_stats['cum_runs'] = over_stats.groupby('match_id')['over_runs'].cumsum()
    over_stats['cum_wickets'] = over_stats.groupby('match_id')['over_wickets'].cumsum()
    over_stats['runs_last_5_overs'] = over_stats.groupby('match_id')['over_runs'].rolling(5, min_periods=1).sum().reset_index(level=0, drop=True)
    over_stats['wickets_last_5_overs'] = over_stats.groupby('match_id')['over_wickets'].rolling(5, min_periods=1).sum().reset_index(level=0, drop=True)

    score_df = over_stats[(over_stats['overid'] >= 5) & (over_stats['overid'] <= 18)].copy()
    score_df = score_df.merge(match_totals, on='match_id', how='inner')
    score_df = score_df.merge(matches[['match_id', 'venue_country']], on='match_id', how='left')
    score_df['venue_country'] = score_df['venue_country'].fillna('Unknown')
    score_df['crr'] = score_df['cum_runs'] / score_df['overid']

    reg_features = ['overid', 'cum_runs', 'cum_wickets', 'crr', 'runs_last_5_overs', 'wickets_last_5_overs', 'venue_country']
    score_df = score_df.dropna(subset=reg_features + ['final_score'])

    X_reg = score_df[reg_features]
    y_reg = score_df['final_score']

    cat_cols_r = ['venue_country']
    num_cols_r = ['overid', 'cum_runs', 'cum_wickets', 'crr', 'runs_last_5_overs', 'wickets_last_5_overs']

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols_r),
            ('num', StandardScaler(), num_cols_r)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    models = {
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=120, max_depth=10, random_state=42),
        'Gradient Boosting Regressor': GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42)
    }

    results = {}
    best_reg_name = None
    best_r2 = -float('inf')

    for name, reg in models.items():
        pipe = Pipeline([('prep', preprocessor), ('model', reg)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        results[name] = {'pipeline': pipe, 'MAE': mae, 'RMSE': rmse, 'R2': r2, 'y_pred': y_pred}
        if r2 > best_r2:
            best_r2 = r2
            best_reg_name = name
        print(f"🎯 {name:28s} | MAE: {mae:.2f} runs | RMSE: {rmse:.2f} | R² Score: {r2:.4f}")

    print(f"\n✅ Best Regressor: {best_reg_name} (R² = {best_r2:.4f}, MAE = {results[best_reg_name]['MAE']:.2f} runs)")

    # Actual vs Predicted Plot
    plt.figure(figsize=(8, 5.5))
    best_preds = results[best_reg_name]['y_pred']
    plt.scatter(y_test, best_preds, alpha=0.35, color='#2b5c8f', edgecolors='none', s=25)
    min_v = min(y_test.min(), best_preds.min())
    max_v = max(y_test.max(), best_preds.max())
    plt.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='Perfect Fit Line (y=x)')
    plt.title(f'Actual vs Predicted 1st Innings Scores ({best_reg_name})\n$R^2$ = {best_r2:.3f}, MAE = {results[best_reg_name]["MAE"]:.2f} runs',
              fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Actual Final Score (Runs)', fontsize=11)
    plt.ylabel('Predicted Final Score (Runs)', fontsize=11)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'score_prediction_actual_vs_pred.png'), dpi=300)
    plt.close()

    # Feature Importance Plot
    rf_reg = results['Random Forest Regressor']['pipeline'].named_steps['model']
    rf_prep = results['Random Forest Regressor']['pipeline'].named_steps['prep']
    feature_names = rf_prep.get_feature_names_out()
    importances = rf_reg.feature_importances_
    top_idx = np.argsort(importances)[::-1][:8]

    plt.figure(figsize=(9, 4.5))
    clean_names = [feature_names[i].replace('num__', '').replace('cat__venue_country_', 'Venue: ') for i in top_idx]
    sns.barplot(x=importances[top_idx], y=clean_names, palette='Blues_r', hue=clean_names, legend=False)
    plt.title('Top 8 Drivers of Final 1st Innings Score (Feature Importance)', fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Relative Importance Weight', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300)
    plt.close()

    return results[best_reg_name]['pipeline'], match_totals


def train_chase_win_simulator(bbb, matches, match_totals):
    """Train real-time chase win probability engine and run dynamic simulations."""
    print("=" * 80)
    print("5. MACHINE LEARNING MODEL 3: REAL-TIME CHASE WIN PROBABILITY SIMULATOR")
    print("=" * 80)

    inn2_df = bbb[bbb['innings'] == 2].copy()
    inn2_df = inn2_df.merge(
        match_totals.rename(columns={'final_score': 'target_to_chase'}), on='match_id', how='inner'
    )
    inn2_df['target_runs'] = inn2_df['target_to_chase'] + 1

    inn2_df['cum_runs'] = inn2_df.groupby('match_id')['total_ball_runs'].cumsum()
    inn2_df['cum_wickets'] = inn2_df.groupby('match_id')['is_wicket'].cumsum()
    inn2_df['balls_remaining'] = 120 - inn2_df['innings_ball_num']
    inn2_df['runs_remaining'] = inn2_df['target_runs'] - inn2_df['cum_runs']
    inn2_df['crr'] = inn2_df['cum_runs'] / (inn2_df['innings_ball_num'] / 6)
    inn2_df['rrr'] = np.where(
        inn2_df['balls_remaining'] > 0, (inn2_df['runs_remaining'] / inn2_df['balls_remaining']) * 6, 99
    )

    inn2_df = inn2_df.merge(matches[['match_id', 'win_team_id']], on='match_id', how='inner')
    inn2_df['chasing_team_won'] = (inn2_df['win_team_id'] == inn2_df['batting_team_id']).astype(int)

    chase_features = ['runs_remaining', 'balls_remaining', 'cum_wickets', 'crr', 'rrr']
    chase_clean = inn2_df[chase_features + ['chasing_team_won']].dropna()
    chase_clean = chase_clean[(chase_clean['balls_remaining'] >= 0) & (chase_clean['runs_remaining'] >= -10)]

    X_chase = chase_clean[chase_features]
    y_chase = chase_clean['chasing_team_won']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_chase)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_scaled, y_chase)
    print(f"✅ Chase Win Probability Engine Trained (Accuracy: {clf.score(X_scaled, y_chase)*100:.2f}%)\n")

    def simulate(target, current_runs, overs_completed, wickets_lost):
        balls_completed = overs_completed * 6
        balls_rem = 120 - balls_completed
        runs_rem = (target + 1) - current_runs
        crr = current_runs / overs_completed if overs_completed > 0 else 0
        rrr = (runs_rem / balls_rem) * 6 if balls_rem > 0 else 99

        features = np.array([[runs_rem, balls_rem, wickets_lost, crr, rrr]])
        features_scaled = scaler.transform(features)
        prob = clf.predict_proba(features_scaled)[0][1]

        return {
            'Target': target,
            'Current Score': f"{current_runs}/{wickets_lost} ({overs_completed} ov)",
            'Runs Needed': max(0, runs_rem),
            'Balls Remaining': max(0, balls_rem),
            'CRR': round(crr, 2),
            'RRR': round(rrr, 2),
            'Chasing Win Prob': f"{prob*100:.1f}%",
            'Defending Win Prob': f"{(1 - prob)*100:.1f}%"
        }

    # Simulations
    print("🎯 Simulation Scenario 1: RR Chasing 180 at Over 10 (82/2)")
    print(pd.Series(simulate(180, 82, 10, 2)).to_string())

    print("\n🎯 Simulation Scenario 2: RR Chasing 180 at Over 15 (135/3)")
    print(pd.Series(simulate(180, 135, 15, 3)).to_string())

    print("\n🎯 Simulation Scenario 3: RR Chasing 180 at Over 18 (155/6)")
    print(pd.Series(simulate(180, 155, 18, 6)).to_string())


def main():
    """Main execution orchestrator."""
    print("=" * 80)
    print("🏏 CRICKET ANALYTICS & MACHINE LEARNING PIPELINE")
    print("=" * 80)

    bbb, matches, competitions, teams, playing_eleven = load_and_preprocess_data()
    analyze_rajasthan_royals(bbb, matches, competitions)
    winner_model = train_match_winner_classifier(matches)
    score_model, match_totals = train_innings_score_regressor(bbb, matches)
    train_chase_win_simulator(bbb, matches, match_totals)

    print("\n" + "=" * 80)
    print("🎉 ALL MODELS, ANALYSES, AND VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
