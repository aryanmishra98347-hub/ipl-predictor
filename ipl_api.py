"""
IPL Match Prediction API
========================
Run this file first:  python ipl_api.py
Then open:            ipl_predictor.html  in your browser

Make sure these files are in the SAME folder:
  - ipl_api.py
  - ipl_predictor.html
  - ipl_best_model.pkl
  - le_team.pkl
  - le_venue.pkl
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# ── Load model & encoders ──────────────────────────────────────────
print("\n[...] Loading model and encoders...")
try:
    model    = joblib.load('ipl_best_model.pkl')
    le_team  = joblib.load('le_team.pkl')
    le_venue = joblib.load('le_venue.pkl')
    print("[OK] Model loaded:", type(model).__name__)
    print("[OK] Teams known:", list(le_team.classes_))
    print("[OK] Venues known:", list(le_venue.classes_))
except FileNotFoundError as e:
    print(f"[ERROR] {e}")
    print("Make sure ipl_best_model.pkl, le_team.pkl, le_venue.pkl are in the same folder.")
    exit()

# ── Routes ─────────────────────────────────────────────────────────

@app.route('/teams', methods=['GET'])
def get_teams():
    """Return all known team names"""
    return jsonify(list(le_team.classes_))

@app.route('/venues', methods=['GET'])
def get_venues():
    """Return all known venue names"""
    return jsonify(list(le_venue.classes_))

@app.route('/predict', methods=['POST'])
def predict():
    """
    Expects JSON body:
    {
        "team1":         "Mumbai Indians",
        "team2":         "Chennai Super Kings",
        "venue":         "Wankhede Stadium",
        "toss_winner":   "Mumbai Indians",
        "toss_decision": "bat",
        "h2h":           0.55,
        "team1_form":    0.6,
        "team2_form":    0.4
    }
    """
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON body provided'}), 400

    required = ['team1','team2','venue','toss_winner','toss_decision','h2h','team1_form','team2_form']
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        t1  = le_team.transform([data['team1']])[0]
        t2  = le_team.transform([data['team2']])[0]
        tw  = le_team.transform([data['toss_winner']])[0]
        ven = le_venue.transform([data['venue']])[0]
    except ValueError as e:
        return jsonify({'error': str(e), 'known_teams': list(le_team.classes_), 'known_venues': list(le_venue.classes_)}), 400

    bat_first = 1 if data['toss_decision'].lower() == 'bat' else 0

    features = [[t1, t2, ven, tw, bat_first,
                 float(data['h2h']),
                 float(data['team1_form']),
                 float(data['team2_form'])]]

    winner_enc = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]
    winner     = le_team.inverse_transform([winner_enc])[0]
    confidence = round(float(max(proba)) * 100, 1)

    # Build per-team probabilities
    team_probs = {}
    for i, cls in enumerate(model.classes_):
        team_name = le_team.inverse_transform([cls])[0]
        team_probs[team_name] = round(float(proba[i]) * 100, 1)

    return jsonify({
        'winner':     winner,
        'confidence': confidence,
        'team_probs': team_probs,
        'model_used': type(model).__name__,
        'inputs': {
            'team1': data['team1'], 'team2': data['team2'],
            'venue': data['venue'], 'toss_winner': data['toss_winner'],
            'toss_decision': data['toss_decision']
        }
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': type(model).__name__})

# ── Run ────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*50)
    print("  IPL PREDICTION API — RUNNING")
    print("="*50)
    print("  API URL : http://localhost:5000")
    print("  Open    : ipl_predictor.html in your browser")
    print("="*50 + "\n")
   
port = int(os.environ.get("PORT", 5000))
app.run(host="0.0.0.0", port=port)
