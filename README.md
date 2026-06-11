# Manufacturing Operations Intelligence Dashboard

A portfolio-ready analytics project for monitoring production-line health, equipment failure risk, and maintenance priorities in a manufacturing environment.

The dashboard uses the public **AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository. The pipeline downloads the dataset from the web, prepares production metrics, trains a machine-failure classifier, and serves a clear Streamlit dashboard for operations and recruiter review.

## What This Project Shows

- End-to-end data workflow: web download, cleaning, feature engineering, modeling, and dashboarding.
- Manufacturing domain thinking: product type, machine load, tool wear, temperature stress, failure modes, and maintenance queueing.
- Practical business storytelling: KPI cards, risk segmentation, failure-mode analysis, and prioritized machine actions.
- Clean documentation and reproducible setup for hiring managers.

## Project Structure

```text
manufacturing-ops-dashboard/
  app.py                         # Streamlit dashboard
  requirements.txt               # Python dependencies
  src/
    data_pipeline.py             # Download, clean, feature engineering
    modeling.py                  # Train/evaluate classifier
    settings.py                  # Paths and constants
  scripts/
    build_dataset.py             # One-command data build
  docs/
    PROJECT_BRIEF.md             # Business case and portfolio framing
    DATA_DICTIONARY.md           # Field definitions
  data/
    raw/.gitkeep
    processed/.gitkeep
    models/.gitkeep
```

## Quick Start

```bash
cd manufacturing-ops-dashboard
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/build_dataset.py
streamlit run app.py
```

Then open the Streamlit URL shown in the terminal.

## Data Source

- Source: UCI Machine Learning Repository, AI4I 2020 Predictive Maintenance Dataset
- Web URL used by the pipeline: `https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip`
- Records: 10,000 machine observations
- Use case: predictive maintenance for industrial production equipment

If the web download is unavailable, the pipeline creates a small synthetic fallback dataset so the dashboard still opens for demo purposes. The app clearly labels whether it is using downloaded web data or fallback demo data.

The model layer uses a Random Forest classifier when `scikit-learn` is installed. If a reviewer runs the project in a minimal Python environment, it falls back to a documented risk-score baseline so the dashboard remains usable.

## Dashboard Pages

- **Executive Overview**: production health KPIs, failure rate, risk mix, maintenance queue.
- **Failure Analysis**: failure modes by product type and machine stress profile.
- **Machine Explorer**: searchable table for equipment-level investigation.
- **Model Card**: classification metrics, confusion matrix, and feature importance.

## Portfolio Talking Points

Use this project to explain how you:

- Converted raw web data into decision-ready production metrics.
- Designed features that map to real manufacturing behavior, such as temperature gap, mechanical power, and tool-wear pressure.
- Built a dashboard for both executives and plant engineers.
- Evaluated a machine-learning model and documented its limits responsibly.

## Commands

Rebuild the dataset and model:

```bash
python scripts/build_dataset.py
```

Run the dashboard:

```bash
streamlit run app.py
```

Run tests:

```bash
pytest
```
