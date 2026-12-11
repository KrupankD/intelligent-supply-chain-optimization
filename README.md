# Supply Chain Intelligence

Daily sales forecasting and inventory replenishment decision support using Python, scikit-learn, XGBoost and Streamlit.

## Run locally (Python 3.11 recommended)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe demo.py
.venv\Scripts\python.exe train.py --data data/demo.csv
.venv\Scripts\python.exe -m streamlit run app.py
```

Demo data is synthetic. For real benchmark data, download train.csv from https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data and place it in data/. Run `python train.py --data data/train.csv` using the virtual environment interpreter. Do not commit the dataset without checking its terms.

## Method
Calendar and shifted lag/rolling features; last 30 days held out chronologically; one-day rolling evaluation against a seasonal naive baseline; best ML model by MAE refitted on all data. Future forecasts recursively use predicted values. Inventory policy uses user-entered stock, lead time, inbound and backorders. Safety stock is a heuristic based on recent sales variability, not a proven service guarantee. No actual inventory or supplier data is supplied. Sales may underestimate demand during stockouts. The baseline can outperform ML; metrics are displayed rather than hidden. Multi-day backtesting is future work.

## Deploy
Push source to GitHub, then select app.py in Streamlit Community Cloud. With no local model artifact, the app generates synthetic data and trains a demo model on first launch. Real-data deployment requires a permitted data source or trusted model artifact. Never load untrusted joblib files.

## Files
- demo.py: reproducible synthetic data
- core.py: validation, features, forecasting, replenishment
- train.py: model training and evaluation
- app.py: interactive dashboard
- requirements.txt: dependencies

## Future work
SQL persistence, multi-horizon backtesting, forecast uncertainty, actual inventory integration and cost-based optimization.

[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://krupank-supply-chain-optimization.streamlit.app/)
