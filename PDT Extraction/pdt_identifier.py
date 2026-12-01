import shutil
import tempfile
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from threading import Timer
from tkinter import filedialog

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html

REQUIRED = ["time_s", "temp_C", "layer_number", "layer_time_s"]
BASE_COLOR = "#636efa"
SEL_COLOR = "orange"
DEFAULT_WIDTH = 50
HOVER = ("t = %{customdata[0]:.1f} s"
         "<br>Layer %{customdata[1]:g}"
         "<br>Layer time = %{customdata[2]:.1f} s"
         "<br>T = %{y:.2f} °C<extra></extra>")


# ---------- file selection / loading ----------
def select_csv_file(title):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title=title,
        filetypes=[("CSV files", "*.csv"), ("Text files", "*.txt *.tsv"), ("All files", "*.*")],
    )
    root.destroy()
    return path


def copy_to_temp(path, retries=5, delay=1.0):
    tmp_dir = Path(tempfile.mkdtemp())
    dst = tmp_dir / Path(path).name
    for attempt in range(1, retries + 1):
        try:
            shutil.copyfile(path, dst)
            return dst
        except PermissionError:
            if attempt == retries:
                raise
            time.sleep(delay)


def load_points(path):
    """Read the exported pre-spike CSV (time_s, temp_C, layer_number, layer_time_s)."""
    local_path = copy_to_temp(path)
    try:
        try:
            df = pd.read_csv(local_path, sep=None, engine="python", dtype=str,
                             encoding="utf-8-sig")
        except Exception:
            df = pd.read_csv(local_path, dtype=str, encoding="utf-8-sig")
    finally:
        shutil.rmtree(local_path.parent, ignore_errors=True)

    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing column(s) {missing}. Found: {list(df.columns)}")

    out = df[REQUIRED].apply(
        lambda c: pd.to_numeric(c.str.strip().str.replace(",", ".", regex=False),
                                errors="coerce"))
    return out.dropna(subset=["time_s", "temp_C"]).reset_index(drop=True)


# ---------- filtering ----------
def select_lowest(temps, pct, count):
    """Indices of the lowest values: `count` points, or `pct` percent of all points."""
    n_total = temps.size
    if count is not None:
        n = int(count)
    elif pct is not None:
        n = int(np.ceil(pct / 100.0 * n_total))
    else:
        n = n_total
    n = max(0, min(n, n_total))
    return np.argsort(temps, kind="stable")[:n]


def empty_figure(text, title=""):
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, xref="paper", yref="paper",
                       x=0.5, y=0.5, font=dict(size=16, color="#888"))
    fig.update_layout(title=title, template="plotly_white")
    return fig


# ---------- app ----------
def build_app(df, title):
    def points(xmode):
        """Points that have an x-value in this mode, sorted along the x-axis."""
        sub = df.dropna(subset=[xmode]).sort_values([xmode, "time_s"], kind="stable")
        return (sub[xmode].to_numpy(dtype=float),
                sub["temp_C"].to_numpy(dtype=float),
                sub[["time_s", "layer_number", "layer_time_s"]].to_numpy(dtype=float))

    def clamp_window(n, start, width):
        width = int(min(max(width or DEFAULT_WIDTH, 2), max(n, 1)))
        start = int(min(max(start or 0, 0), max(n - width, 0)))
        return start, width

    n0 = points("time_s")[0].size
    w0 = min(DEFAULT_WIDTH, max(n0, 1))

    app = Dash(__name__)
    app.layout = html.Div(style={"fontFamily": "sans-serif", "padding": "10px"}, children=[
        html.Div(style={"display": "flex", "gap": "10px"}, children=[
            dcc.Graph(id="main", style={"width": "60%", "height": "62vh"}),
            dcc.Graph(id="zoom", style={"width": "40%", "height": "62vh"}),
        ]),

        html.Div(id="stats", style={"margin": "10px 0 20px"}),

        html.Div([
            html.Label("X-axis: "),
            dcc.RadioItems(id="xmode",
                           options=[{"label": " Time (s)", "value": "time_s"},
                                    {"label": " Layer number", "value": "layer_number"}],
                           value="time_s", inline=True, inputStyle={"marginLeft": "15px"},
                           style={"display": "inline-block"}),
        ]),

        html.Div(style={"marginTop": "20px"}, children=[
            html.Div("Window", style={"fontWeight": "bold", "marginBottom": "6px"}),
            html.Label("Width (number of points): "),
            dcc.Input(id="width", type="number", min=2, step=1, value=w0),
            html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px",
                            "marginTop": "14px"}, children=[
                html.Span("Position: "),
                html.Button("◀", id="prev"),
                html.Div(dcc.Slider(id="start", min=0, max=max(n0 - w0, 0), step=1, value=0,
                                    updatemode="drag",
                                    tooltip={"placement": "bottom", "always_visible": True}),
                         style={"flex": "1"}),
                html.Button("▶", id="next"),
            ]),
        ]),

        html.Div(style={"marginTop": "26px"}, children=[
            html.Div("Keep only the lowest temp_C values within the window "
                     "(use ONE of the two boxes):", style={"marginBottom": "6px"}),
            html.Label("Percentage of points (%): "),
            dcc.Input(id="pct", type="number", min=0, max=100, step="any", placeholder="e.g. 20"),
            html.Label("   or   number of points: ", style={"marginLeft": "10px"}),
            dcc.Input(id="count", type="number", min=0, step=1, placeholder="e.g. 10"),
        ]),
    ])

    # only one of the two filter boxes can be used at a time
    @app.callback(Output("pct", "disabled"), Output("count", "disabled"),
                  Input("pct", "value"), Input("count", "value"))
    def lock_inputs(pct, count):
        return count is not None, pct is not None

    # move the window with the arrow buttons, keep it inside the data
    @app.callback(Output("start", "max"), Output("start", "value"),
                  Input("prev", "n_clicks"), Input("next", "n_clicks"),
                  Input("width", "value"), Input("xmode", "value"),
                  State("start", "value"))
    def move_window(_p, _n, width, xmode, start):
        n = points(xmode)[0].size
        start = start or 0
        if ctx.triggered_id == "prev":
            start -= 1
        elif ctx.triggered_id == "next":
            start += 1
        start, width = clamp_window(n, start, width)
        return max(n - width, 0), start

    @app.callback(Output("main", "figure"), Output("zoom", "figure"), Output("stats", "children"),
                  Input("xmode", "value"), Input("start", "value"), Input("width", "value"),
                  Input("pct", "value"), Input("count", "value"))
    def update(xmode, start, width, pct, count):
        x, y, cd = points(xmode)
        x_label = "Time (s)" if xmode == "time_s" else "Layer number"
        if x.size == 0:
            msg = "No points with a layer number"
            return empty_figure(msg, title), empty_figure(msg), ""

        if pct is not None:
            pct = min(max(pct, 0), 100)
        start, width = clamp_window(x.size, start, width)
        end = start + width

        win_y = y[start:end]
        sel_local = select_lowest(win_y, pct, count)
        sel = start + sel_local
        unsel_local = np.setdiff1d(np.arange(width), sel_local)

        n_sel = sel_local.size
        mean = float(win_y[sel_local].mean()) if n_sel else float("nan")
        sd = float(win_y[sel_local].std(ddof=1)) if n_sel >= 2 else float("nan")

        # ---------- main plot ----------
        main = go.Figure()
        main.add_trace(go.Scattergl(
            x=x, y=y, customdata=cd, mode="markers", name="Points",
            marker=dict(color=BASE_COLOR, size=7), hovertemplate=HOVER))
        main.add_trace(go.Scattergl(
            x=x[sel], y=y[sel], customdata=cd[sel], mode="markers", name="Selected in window",
            marker=dict(color=SEL_COLOR, size=9), hovertemplate=HOVER))
        pad = max((x.max() - x.min()) * 0.002, 1e-9)
        main.add_vrect(x0=x[start] - pad, x1=x[end - 1] + pad, fillcolor=SEL_COLOR,
                       opacity=0.12, line_width=0, layer="below")
        main.update_layout(
            title=title, template="plotly_white",
            xaxis_title=x_label, yaxis_title="Temperature (°C)",
            legend=dict(orientation="h", x=1, xanchor="right", y=1.08),
            uirevision=xmode,            # keep zoom while the window moves
        )

        # ---------- break-out plot ----------
        zoom = go.Figure()
        zoom.add_trace(go.Scatter(
            x=x[start:end][unsel_local], y=win_y[unsel_local], customdata=cd[start:end][unsel_local],
            mode="markers", name="Not selected",
            marker=dict(color="#b0b0b0", size=8), hovertemplate=HOVER))
        zoom.add_trace(go.Scatter(
            x=x[sel], y=y[sel], customdata=cd[sel], mode="markers", name="Selected",
            marker=dict(color=SEL_COLOR, size=10), hovertemplate=HOVER))
        if n_sel:
            zoom.add_hline(y=mean, line_dash="dash", line_color=SEL_COLOR)
        if not np.isnan(sd):
            zoom.add_hrect(y0=mean - sd, y1=mean + sd, fillcolor=SEL_COLOR,
                           opacity=0.12, line_width=0)
        zoom.update_layout(
            title=f"Window: points {start + 1}–{end} of {x.size}", template="plotly_white",
            xaxis_title=x_label, yaxis_title="Temperature (°C)",
            legend=dict(orientation="h", x=1, xanchor="right", y=1.08),
            uirevision=f"{xmode}|{start}|{width}|{pct}|{count}",   # autoscale on every change
        )

        # ---------- statistics ----------
        if n_sel:
            sd_text = f"{sd:.2f} °C" if not np.isnan(sd) else "– (needs at least 2 points)"
            headline = f"Average: {mean:.2f} °C     |     Standard deviation: {sd_text}"
        else:
            headline = "Average: –     |     Standard deviation: –"
        if xmode == "time_s":
            span = f"{x[start]:.1f}–{x[end - 1]:.1f} s"
        else:
            span = f"layers {x[start]:g}–{x[end - 1]:g}"
        stats_children = [
            html.Div(headline, style={"fontSize": "22px", "fontWeight": "bold"}),
            html.Div(f"{n_sel} of {width} points in the window selected (lowest first); "
                     f"window spans {span}.", style={"color": "#555", "marginTop": "2px"}),
        ]
        return main, zoom, stats_children

    return app


if __name__ == "__main__":
    csv_path = select_csv_file("Select exported pre-spike CSV file")
    if not csv_path:
        raise SystemExit("No file selected.")

    df = load_points(csv_path)
    print(f"Loaded {len(df)} points from: {csv_path}")

    app = build_app(df, Path(csv_path).name)
    Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8053")).start()
    app.run(debug=False, port=8053)
