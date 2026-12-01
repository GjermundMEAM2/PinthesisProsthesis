# Component-driven material screening for desktop-printed prosthetic sockets

Python code used in the project thesis *Exploring component-driven material screening
for desktop-printed prosthetic sockets* (NTNU, Department of Mechanical and Industrial
Engineering, December 2026) by Gjermund Bjørnstad and Alexander Brackenbury.

Raw data are not included, as the results are not yet published.

## Scripts

| Script | Purpose |
|---|---|
| `pdt_points_extraction.py` | Finds the pre-deposition temperature (PDT) points in thermal data exported from TCView: detects the temperature peaks with `scipy.signal.find_peaks` and takes the median of the 5 points before each peak. Exports the points as CSV. |
| `pdt_identifier.py` | Finds the lowest PDT in a prosthetic socket: a moving window (100 points) is swept over the PDT points, and the lowest mean of the bottom 20 % of points in the window is reported (mean ± SD). |
| `pdt_tensile_sample.py` | Finds the PDT of a tensile sample: the window is placed over the gauge section, and the lowest PDT point is reported. |
| `thermal_history_fit.py` | Fits a Chebyshev polynomial (degree 15) to the PDT points of each socket and plots the normalised thermal history of all materials. |
| `tensile_analysis.py` | Reads the MTS tensile test files, calculates stress, UTS and apparent modulus, and produces the raw data plot, box plots and LaTeX tables. Equations are given in Section 4.3.6 of the thesis. |

## Requirements

Python [3.12], with `numpy`, `pandas`, `scipy`, `matplotlib`, `plotly`, `dash` and `openpyxl`:

    pip install numpy pandas scipy matplotlib plotly dash openpyxl

## Usage

- **PDT scripts:** run the script, select the TCView Excel file in the dialog, and the
  interactive plot opens in the browser.
- **Tensile analysis:** set `ROOT` at the top of `tensile_analysis.py` to the folder with
  the test data, organised as `Tensile Tests/<no> <material> <MAX|MIN>/<test run>/*.txt`.
  Font sizes, stress area and outlier tests can be changed at the top of the script.

## Use of AI

The code was written with assistance from Claude (Anthropic), see Section 4.4 of the thesis.