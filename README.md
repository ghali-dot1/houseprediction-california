# California Housing Pipeline

This repo packages a lightweight ETL + model training pipeline plus a Streamlit dashboard for quick simulations.  
Use the helper scripts below to keep the workflow to two commands.

## 1. Bootstrap (install deps + quick training)

```bash
bash bootstrap.sh
```

Steps performed:
- Detects a Python 3 interpreter and (re)uses `.venv`.
- Installs/updates deps the first time (set `FORCE_DEPS=1` to force re-install).
- Verifies `data/processed_housing.csv` exists.
- Runs `python main.py --fast` (smaller sample, skips permutation-importance) to refresh the artifacts in `artifacts/`.

## 2. Launch the dashboard

```bash
bash run_dashboard.sh
```

- Reuses `.venv` and existing artifacts.
- Runs a fast retrain automatically only if no `model-*.joblib` exists (set `REFRESH=1` to force).
- Starts Streamlit on `http://localhost:8501` (`STREAMLIT_ADDRESS` / `STREAMLIT_PORT` env vars override, e.g. to expose `0.0.0.0:8502`). Extra CLI flags are forwarded to `streamlit run ...`.

## Tips

- Want the most accurate training run? Execute `FAST_BOOTSTRAP=0 bash bootstrap.sh` (or simply `./STARTLONG`) to trigger the full configuration; otherwise `bootstrap.sh` uses the faster variant.
- Need reproducible experiments? Pass `--seed 42` (or any int) to `python main.py`; leave it out to shuffle randomness every run.
- Launching the dashboard but want a full retrain first? `FAST_REFRESH=0 bash run_dashboard.sh` forces the slow configuration before Streamlit starts (default is fast for quicker refreshes).
- Need a “from scratch” long run? `./STARTLONG` wipes `artifacts/` then executes the full training pipeline; share the resulting `artifacts/` folder so new users instantly have a trained model, predictions, and metrics.
- Hosting for others? Keep the `data/` and `artifacts/` folders in place (commit or distribute them) so anyone who clones the repo can run `bash run_dashboard.sh` and immediately inspect the dashboard without retraining.
- To access the dashboard from another machine on your LAN: `STREAMLIT_ADDRESS=0.0.0.0 bash run_dashboard.sh` and open `http://<your_ip>:8501`.
- Datasets live in `data/`; make sure `processed_housing.csv` is present before training.
