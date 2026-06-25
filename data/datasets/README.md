# Datasets

CSV files dropped here are queryable by the pandas agent (`agents/pandas_agent.py`).

Each file should be a plain, flat CSV — the agent reads the header and a
sample of rows to build a schema summary for the LLM, so keep column names
short and self-explanatory.

`foods.csv` is a small example dataset (per-food CO2 emissions and basic
nutrition facts) included so the pandas agent has something to query out of
the box. Add your own `.csv` files alongside it; if there's more than one,
the planner's router is told a one-line summary of each so it can route
dataset questions appropriately, and `PandasAgent.answer()` defaults to the
first file found unless a `dataset_name` is given explicitly.
