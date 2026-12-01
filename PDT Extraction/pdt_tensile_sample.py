
import shutil
import tempfile
import time
import tkinter as tk
import webbrowser
from functools import lru_cache
from pathlib import Path
from threading import Timer
from tkinter import filedialog

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, Patch, State, ctx, dash_table, dcc, html
from scipy.signal import find_peaks

SAMPLE_INTERVAL_S = 1.0    # <-- seconds between consecutive temperature readings
DEFAULT_WIDTH = 300        # window width in points
DEFAULT_DISTANCE = 5       # minimum spacing between dips (points)
LINE_COLOR = "#636efa"
DIP_COLOR = "red"          # dips in the main plot
SEL_COLOR = "orange"       # dips in the break-out plot / window band
UNSEL_COLOR = "#b0b0b0"


# ---------- file selection / loading ----------
def select_excel_file(title):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title=title,
        filetypes=[("Excel files", "*.xlsx *.xlsm *.xls"), ("All files", "*.*")],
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


def load_temperature(path, sheet=0):
    """Excel: third column, first cell is text."""
    local_path = copy_to_temp(path)
    try:
        df = pd.read_excel(local_path, sheet_name=sheet, usecols=[2], header=None)
    finally:
        shutil.rmtree(local_path.parent, ignore_errors=True)
    values = pd.to_numeric(df.iloc[1:, 0], errors="coerce").dropna()
    return values.to_numpy(dtype=np.float64)


# ---------- filtering ----------
def select_lowest(values, pct, count):
    """Indices of the lowest values: `count` points, or `pct` percent of all of them."""
    n_total = values.size
    if count is not None:
        n = int(count)
    elif pct is not None:
        n = int(np.ceil(pct / 100.0 * n_total))
    else:
        n = n_total
    n = max(0, min(n, n_total))
    return np.argsort(values, kind="stable")[:n]


# ---------- app ----------
def build_app(temps, dt, title):
    n = temps.size
    t = np.arange(n) * dt

    @lru_cache(maxsize=16)
    def detect(distance):
        """Every dip (local minimum) in the whole recording."""
        idx, _ = find_peaks(-temps, distance=distance)
        return idx

    def clamp_window(start, width):
        width = int(min(max(width or DEFAULT_WIDTH, 2), n))
        start = int(min(max(start or 0, 0), max(n - width, 0)))
        return start, width

    w0 = min(DEFAULT_WIDTH, n)

    # ----- main figure: built once, callbacks only patch the window band and the dip markers -----
    main_fig = go.Figure()
    main_fig.add_trace(go.Scattergl(
        x=t, y=temps, mode="lines", name="Temperature", line=dict(color=LINE_COLOR),
        hovertemplate="t = %{x:.1f} s<br>T = %{y:.2f} °C<extra></extra>"))
    main_fig.add_trace(go.Scattergl(
        x=[], y=[], mode="markers", name="Dips in window",
        marker=dict(color=DIP_COLOR, size=8),
        hovertemplate="t = %{x:.1f} s<br>T = %{y:.2f} °C<extra></extra>"))
    main_fig.add_vrect(x0=t[0], x1=t[w0 - 1], fillcolor=SEL_COLOR,
                       opacity=0.15, line_width=0, layer="below")
    main_fig.update_layout(
        title=title, template="plotly_white", uirevision="keep",
        xaxis=dict(title="Time (s)", rangeslider=dict(visible=True)),
        yaxis_title="Temperature (°C)",
        legend=dict(orientation="h", x=1, xanchor="right", y=1.08),
    )

    app = Dash(__name__)
    app.layout = html.Div(style={"fontFamily": "sans-serif", "padding": "10px"}, children=[
        html.Div(style={"display": "flex", "gap": "10px"}, children=[
            dcc.Graph(id="main", figure=main_fig, style={"width": "60%", "height": "66vh"}),
            dcc.Graph(id="zoom", style={"width": "40%", "height": "66vh"}),
        ]),

        html.Div(id="stats", style={"margin": "10px 0 16px"}),

        html.Div(style={"marginTop": "10px"}, children=[
            html.Div("Window", style={"fontWeight": "bold", "marginBottom": "6px"}),
            html.Label("Width (number of points): "),
            dcc.Input(id="width", type="number", min=2, step=1, value=w0),
            html.Label("      Arrow step (points): ", style={"marginLeft": "10px"}),
            dcc.Input(id="step", type="number", min=1, step=1, value=10),
            html.Div(style={"display": "flex", "alignItems": "center", "gap": "10px",
                            "marginTop": "14px"}, children=[
                html.Span("Position: "),
                html.Button("◀", id="prev"),
                html.Div(dcc.Slider(id="start", min=0, max=max(n - w0, 0), step=1, value=0,
                                    updatemode="drag",
                                    tooltip={"placement": "bottom", "always_visible": True}),
                         style={"flex": "1"}),
                html.Button("▶", id="next"),
            ]),
        ]),

        html.Div(style={"marginTop": "24px"}, children=[
            html.Div("Dip detection", style={"fontWeight": "bold", "marginBottom": "6px"}),
            html.Label("Minimum spacing between dips (points): "),
            dcc.Input(id="distance", type="number", min=1, step=1, value=DEFAULT_DISTANCE),
        ]),

        html.Div(style={"marginTop": "24px"}, children=[
            dcc.Checklist(id="avg-toggle",
                          options=[{"label": " Show average and standard deviation "
                                             "of the lowest dips in the window",
                                    "value": "on"}],
                          value=["on"], style={"fontWeight": "bold"}),
            html.Div(id="avg-controls", style={"marginTop": "10px"}, children=[
                html.Div("Keep only the lowest dips (use ONE of the two boxes):",
                         style={"marginBottom": "6px"}),
                html.Label("Percentage of dips (%): "),
                dcc.Input(id="pct", type="number", min=0, max=100, step="any",
                          placeholder="e.g. 20"),
                html.Label("   or   number of dips: ", style={"marginLeft": "10px"}),
                dcc.Input(id="count", type="number", min=0, step=1, placeholder="e.g. 5"),
            ]),
        ]),
        
        html.Button("Export selected points to CSV", id="export", style={"marginTop": "24px"}),
        dcc.Download(id="download"),

        html.Div("Dips in the window", style={"fontWeight": "bold", "margin": "24px 0 6px"}),
        dash_table.DataTable(
            id="table",
            columns=[{"name": "Time (s)", "id": "t"},
                     {"name": "Temperature (°C)", "id": "T"},
                     {"name": "In average", "id": "sel"}],
            sort_action="native", page_size=10,
            style_cell={"fontFamily": "sans-serif", "padding": "4px 12px", "textAlign": "right"},
            style_header={"fontWeight": "bold"},
            style_table={"overflowX": "auto", "maxWidth": "500px"}),
    ])

    # show/hide the average controls
    @app.callback(Output("avg-controls", "style"), Input("avg-toggle", "value"))
    def toggle_avg_controls(value):
        return {"marginTop": "10px"} if value else {"display": "none"}

    # only one of the two filter boxes can be used at a time
    @app.callback(Output("pct", "disabled"), Output("count", "disabled"),
                  Input("pct", "value"), Input("count", "value"))
    def lock_inputs(pct, count):
        return count is not None, pct is not None

        # export: the selected dips of the current window as CSV
    @app.callback(Output("download", "data"), Input("export", "n_clicks"),
                  State("start", "value"), State("width", "value"), State("distance", "value"),
                  State("avg-toggle", "value"), State("pct", "value"), State("count", "value"),
                  prevent_initial_call=True)
    
    def export(_, start, width, distance, avg_toggle, pct, count):
        start, width = clamp_window(start, width)
        end = start + width
        distance = int(distance) if distance and distance >= 1 else DEFAULT_DISTANCE
        if pct is not None:
            pct = min(max(pct, 0), 100)

        idx_all = detect(distance)
        idx = idx_all[(idx_all >= start) & (idx_all < end)]          # dips in the window
        if avg_toggle:                                               # keep the lowest ones
            idx = idx[select_lowest(temps[idx], pct, count)]
        idx = np.sort(idx)                                           # chronological order

        df = pd.DataFrame({
            "time_s": t[idx],
            "temp_C": temps[idx],
            "layer_number": np.nan,    # empty, so the file also loads in scripts 2, 3 and 4
            "layer_time_s": np.nan,
        })
        return dcc.send_data_frame(df.to_csv, "selected_dips.csv", index=False)

    # move the window with the arrow buttons, keep it inside the data
    @app.callback(Output("start", "max"), Output("start", "value"),
                  Input("prev", "n_clicks"), Input("next", "n_clicks"),
                  Input("width", "value"), Input("step", "value"),
                  State("start", "value"))
    def move_window(_p, _n, width, step, start):
        step = int(step or 10)
        start = start or 0
        if ctx.triggered_id == "prev":
            start -= step
        elif ctx.triggered_id == "next":
            start += step
        start, width = clamp_window(start, width)
        return max(n - width, 0), start

    @app.callback(Output("main", "figure"), Output("zoom", "figure"),
                  Output("stats", "children"), Output("table", "data"),
                  Input("start", "value"), Input("width", "value"),
                  Input("distance", "value"), Input("avg-toggle", "value"),
                  Input("pct", "value"), Input("count", "value"))
    def update(start, width, distance, avg_toggle, pct, count):
        start, width = clamp_window(start, width)
        end = start + width
        distance = int(distance) if distance and distance >= 1 else DEFAULT_DISTANCE
        avg_on = bool(avg_toggle)
        if pct is not None:
            pct = min(max(pct, 0), 100)

        idx_all = detect(distance)
        idx = idx_all[(idx_all >= start) & (idx_all < end)]
        dip_t, dip_T = t[idx], temps[idx]

        # which dips go into the average (the lowest ones)
        sel = select_lowest(dip_T, pct, count) if avg_on else np.arange(idx.size)
        unsel = np.setdiff1d(np.arange(idx.size), sel)
        n_sel = sel.size
        mean = float(dip_T[sel].mean()) if n_sel else float("nan")
        sd = float(dip_T[sel].std(ddof=1)) if n_sel >= 2 else float("nan")

        # ---- main plot: only move the window band and the dip markers ----
        patch = Patch()
        patch["data"][1]["x"] = dip_t.tolist()
        patch["data"][1]["y"] = dip_T.tolist()
        patch["layout"]["shapes"][0]["x0"] = float(t[start])
        patch["layout"]["shapes"][0]["x1"] = float(t[end - 1])

        # ---- break-out plot (dips only, no temperature line) ----
        zoom = go.Figure()
        if idx.size:
            if avg_on and unsel.size:
                zoom.add_trace(go.Scatter(
                    x=dip_t[unsel], y=dip_T[unsel], mode="markers", name="Not selected",
                    marker=dict(color=UNSEL_COLOR, size=9),
                    hovertemplate="t = %{x:.1f} s<br>T = %{y:.2f} °C<extra></extra>"))
            zoom.add_trace(go.Scatter(
                x=dip_t[sel], y=dip_T[sel],
                mode="markers+text" if sel.size <= 25 else "markers",
                text=[f"{v:.1f}" for v in dip_T[sel]], textposition="bottom center",
                name="Selected" if avg_on else "Dips",
                marker=dict(color=SEL_COLOR, size=10),
                hovertemplate="t = %{x:.1f} s<br>T = %{y:.2f} °C<extra></extra>"))
            j = int(np.argmin(dip_T))
            zoom.add_trace(go.Scatter(
                x=[dip_t[j]], y=[dip_T[j]], mode="markers", showlegend=False,
                marker=dict(color=SEL_COLOR, size=18, symbol="star",
                            line=dict(color="black", width=2)),
                hovertemplate="Lowest dip<br>t = %{x:.1f} s<br>T = %{y:.2f} °C<extra></extra>"))
            if avg_on and n_sel:
                zoom.add_hline(y=mean, line_dash="dash", line_color=SEL_COLOR)
            if avg_on and not np.isnan(sd):
                zoom.add_hrect(y0=mean - sd, y1=mean + sd, fillcolor=SEL_COLOR,
                               opacity=0.12, line_width=0)
        else:
            zoom.add_annotation(text="No dips in the window", showarrow=False,
                                xref="paper", yref="paper", x=0.5, y=0.5,
                                font=dict(size=16, color="#888"))
        zoom.update_layout(
            title=f"Window: {t[start]:.1f}–{t[end - 1]:.1f} s ({width} points)",
            template="plotly_white", xaxis_title="Time (s)", yaxis_title="Temperature (°C)",
            xaxis_range=[t[start], t[end - 1]],
            legend=dict(orientation="h", x=1, xanchor="right", y=1.08),
            uirevision=f"{start}|{width}|{distance}|{avg_on}|{pct}|{count}",
        )

        # ---- statistics ----
        stats = []
        if avg_on:
            if n_sel:
                sd_text = f"{sd:.2f} °C" if not np.isnan(sd) else "– (needs at least 2 dips)"
                headline = f"Average: {mean:.2f} °C     |     Standard deviation: {sd_text}"
            else:
                headline = "Average: –     |     Standard deviation: –"
            stats.append(html.Div(headline, style={"fontSize": "22px", "fontWeight": "bold"}))
            sub = f"{n_sel} of {idx.size} dips in the window selected (lowest first)."
        else:
            sub = f"{idx.size} dip(s) in the window."
        if idx.size:
            j = int(np.argmin(dip_T))
            sub += f" Lowest dip: {dip_T[j]:.2f} °C at t = {dip_t[j]:.1f} s."
        sub += (f" ({idx_all.size} dips in the whole recording, "
                f"spacing ≥ {distance} points.)")
        stats.append(html.Div(sub, style={"color": "#555", "marginTop": "2px"}))

        marked = np.zeros(idx.size, dtype=bool)
        if avg_on:
            marked[sel] = True
        table = [{"t": round(float(a), 2), "T": round(float(b), 2), "sel": "✓" if m else ""}
                 for a, b, m in zip(dip_t, dip_T, marked)]
        return patch, zoom, stats, table

    return app


if __name__ == "__main__":
    temp_path = select_excel_file("Select TEMPERATURE Excel file")
    if not temp_path:
        raise SystemExit("No file selected.")

    temps = load_temperature(temp_path)
    print(f"Loaded {temps.size} temperature values from: {temp_path}")

    app = build_app(temps, SAMPLE_INTERVAL_S, Path(temp_path).name)
    Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8054")).start()
    app.run(debug=False, port=8054)
