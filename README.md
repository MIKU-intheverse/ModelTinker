# ModelTinker

A small web app I use to poke at machine learning models. Pick a dataset (or upload your own CSV), pick a model, change a setting and see what happens.

I wanted something where I could look at the data first and then try ideas quickly, without writing the same scikit-learn boilerplate every time.

**Live demo:** add-your-link-here

## Screenshots

![Dataset preview](screenshots/preview.png)
![Results and decision regions](screenshots/results.png)
![Comparing two runs](screenshots/compare.png)

## What it does

- Classification, regression and clustering
- Dataset preview: column stats, missing values, class balance and the first 50 rows
- Decision region plots for any two features
- Grid and random search
- A run history you can download as CSV
- Pin a result and compare it with your next run
- Export a run as a Python script (run it from the project folder)

## Running it

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

Then open http://127.0.0.1:8000.

## Using your own data

The CSV needs a header row, 10 to 5000 complete rows and at least two numeric feature columns. For classification and regression, put the target in the last column. Text feature columns are ignored, and rows with missing values are dropped. Files up to about 1 MB work.

## How it's laid out

```
modeltinker/
  api.py           routes and request validation
  datasets.py      loading and previewing data
  models.py        model list, settings, tuning grids
  experiments.py   training and scoring
  export.py        writes a run out as a Python script
static/            the front end (plain HTML, CSS and JavaScript)
run.py             starts the server
```

To add a model, add one entry to `MODELS` in `models.py`. The settings panel builds itself from it.

## Things to know

- It's meant to run on your own machine. It has no rate limits or timeouts, so don't expose it publicly as it is.
- California Housing downloads the first time you pick it.
- Tuning uses a small fixed grid for each model and ignores the sliders.
