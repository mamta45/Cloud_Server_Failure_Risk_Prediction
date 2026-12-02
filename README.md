# Server Failure Risk Predictor (Streamlit)

Predicts whether a server has **Low, Medium or High** failure risk from its monitoring metrics.

## Run it
1. Install Python 3.9+.
2. In this folder run:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Your browser opens at http://localhost:8501

## Files
| File | Purpose |
|------|---------|
| `app.py` | Streamlit frontend (Predict, Data Explorer, Model Performance) |
| `train_model.py` | Trains 4 models like the notebook, saves the best one |
| `model.joblib`, `metrics.json` | Saved model and its results (re-created automatically if missing) |
| `Failure_Prediction.csv` | Dataset |

To retrain manually: `python train_model.py`
