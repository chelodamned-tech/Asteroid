# Asteroid

This repository now hosts two independent Python applications:

- a classic "Asteroids" arcade clone powered by `pygame`
- a new **Quality Analysis Toolkit** that provides Minitab-like statistical insight for manufacturing and service datasets


## Quality Analysis Toolkit

### Key capabilities
- import CSV or Excel datasets, with optional filtering on categorical columns and date ranges
- choose the measurement column, subgrouping mode, and specification limits to drive the analysis
- automatically build a run chart with control-rule highlighting, a companion moving-range/subgroup-range chart, and a histogram with overlaid normal distribution and spec markers
- collapse multiple readings per day into daily averages on the run chart so trends stay readable while retaining full-resolution stats beneath
- run Shapiro-Wilk (or D'Agostino when large) normality tests, with optional log, Box-Cox, Yeo-Johnson, or auto-selected transformations
- compute descriptive statistics (mean, standard deviation, quartiles, shape metrics) and basic capability indices (Cp, Cpk, Pp, Ppk, estimated PPM)
- surface contextual suggestions for data collection improvements and follow-up analysis ideas
- record new measurements manually from the lab floor, append them to the source dataset, and regenerate the analysis in real time
- export a one-page PDF report summarising charts, statistics, capability, and recommendations for easy sharing
- manage studies with the new `File` menu, saving and reopening `.qtk` sessions without rebuilding your selections
- switch to the Pareto Analysis module to profile categorical drivers and export focused Pareto reports

### Getting started

1. **Install dependencies**
   ```bash
   # using uv (recommended)
   uv sync

   # or using pip
   pip install -e .
   ```
2. **Launch the GUI**
   ```bash
   # from the repo root
   python -m quality_app.app
   # or use the installed entry point
   quality-app
   ```
3. **Analyze your dataset**
   - open a CSV/XLSX file, choose the measurement column, and (optionally) the time/index column
   - define subgroup mode, specification limits, and any categorical filter or date range
   - inspect the run chart, range chart, histogram, capability table, and the auto-generated recommendations
   - optionally capture fresh test results in the Manual Data Entry panel; each save appends to the file and updates the charts instantly

### Tips for effective studies
- ensure at least 30 data points before drawing capability conclusions; the app will flag short samples
- provide both LSL and USL whenever possible for richer capability metrics
- leverage transformations when normality assumptions fail, or export the filtered dataset for alternative charts (e.g., control charts, regression)
- collect potential stratification variables (e.g., machine, operator, supplier) to unlock deeper insight via the built-in filters
- use the PDF export to circulate snapshot-ready reports after each production run or audit review

## Existing Asteroids game

The original `asteroids` package remains untouched. Refer to `asteroids/README.md` for gameplay details or continue development independently from the new analytics tooling.
