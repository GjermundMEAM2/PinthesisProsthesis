import base64
import io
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
from dash import Dash, Input, Output, Patch, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from scipy.signal import find_peaks

SAMPLE_INTERVAL_S = 1.0   # <-- seconds between consecutive temperature readings
LOOKBACK = 5              # points used to estimate the local "normal" level
LAYER_COLOR = "orange"
MAX_TOP_TICKS = 15        # max number of layer-number labels on the top axis
IGNORE = object()         # sentinel: relayout event that doesn't touch the x-range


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


def parse_layer_upload(contents):
    """Uploaded layer CSV: column 1 = layer number, column 3 = layer time (s). First row is text."""
    _, b64 = contents.split(",", 1)
    text = base64.b64decode(b64).decode("utf-8-sig", errors="replace")
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python",
                         header=None, usecols=[0, 2], dtype=str)
    except Exception:
        df = pd.read_csv(io.StringIO(text), header=None, usecols=[0, 2], dtype=str)

    df = df.iloc[1:].apply(
        lambda c: pd.to_numeric(c.str.strip().str.replace(",", ".", regex=False),
                                errors="coerce")
    ).dropna()
    if df.empty:
        raise ValueError("no valid rows found (expected layer number in column 1, "
                         "layer time in column 3)")
    return df.iloc[:, 0].to_numpy(dtype=np.float64), df.iloc[:, 1].to_numpy(dtype=np.float64)


def get_layers(data):
    """(layer numbers, layer times) from the store; empty arrays if no layer file."""
    if not data:
        return np.array([]), np.array([])
    return np.array(data["nums"], dtype=float), np.array(data["times"], dtype=float)


# ---------- pre-spike detection ----------
def find_pre_spike_points(temps, peak_min, min_temp, drop_tol, lookback=LOOKBACK):
    """Indices of the 'normal' points just before each large upward spike."""
    peaks, _ = find_peaks(temps, height=peak_min)
    selected = []
    for p in peaks:
        i = p
        while i > 0 and temps[i - 1] < temps[i]:   # walk back to the start of the rise
            i -= 1
        if i < 1:
            continue
        baseline = np.median(temps[max(0, i - lookback):i])
        j = i
        while j > 0 and temps[j] < baseline - drop_tol:   # skip abnormal dip
            j -= 1
        if temps[j] >= min_temp:
            selected.append(j)
    return np.unique(selected).astype(int)


# ---------- data alignment ----------
def trim_temperature(temps, dt, n_remove):
    """Remove the last n_remove temperature points. Returns (temps, time axis, n_removed)."""
    n_remove = max(0, min(int(n_remove or 0), temps.size - 2))   # always keep >= 2 points
    kept = temps[:temps.size - n_remove]
    return kept, np.arange(kept.size) * dt, n_remove


def layer_positions(layer_times, t_end):
    """Time (s) at which each layer ENDS, counted back from t_end.

    The last layer ends exactly at t_end (the last temperature point). The start
    of the layer data is free: it lands wherever the summed layer times put it.
    """
    if layer_times.size == 0:
        return np.array([])
    cum = np.cumsum(layer_times)
    return t_end - cum[-1] + cum


def top_ticks(x_range, positions, layer_nums, t_full):
    """Layer-number labels (at their time positions) for the visible x-range."""
    if positions.size == 0:
        return [], []
    a, b = x_range if x_range is not None else t_full
    visible = np.flatnonzero((positions >= a) & (positions <= b))
    if visible.size == 0:
        return [], []
    step = int(np.ceil(visible.size / MAX_TOP_TICKS))
    sel = visible[::step]
    return positions[sel].tolist(), [f"{layer_nums[i]:g}" for i in sel]


def parse_x_range(relayout):
    """Extract the bottom x-range from a relayout event (None = reset to full)."""
    if not relayout:
        return IGNORE
    if "xaxis.range[0]" in relayout and "xaxis.range[1]" in relayout:
        return [float(relayout["xaxis.range[0]"]), float(relayout["xaxis.range[1]"])]
    if "xaxis.range" in relayout:
        r = relayout["xaxis.range"]
        return [float(r[0]), float(r[1])]
    if relayout.get("xaxis.autorange"):
        return None
    return IGNORE


# ---------- app ----------
def build_app(all_temps, dt, title):
    lo, hi = int(np.floor(all_temps.min())), int(np.ceil(all_temps.max()))
    tip = {"placement": "bottom", "always_visible": True}
    no_layers = (np.array([]), np.array([]))

    def compute(n_remove, layers):
        temps, t, n = trim_temperature(all_temps, dt, n_remove)
        _, times = layers
        pos = layer_positions(times, t[-1])
        full = (min(t[0], pos[0]) if pos.size else t[0], t[-1])   # visible span at autorange
        return temps, t, n, pos, full

    def info_text(n, temps, pos, times):
        txt = f"Removed {n} temperature point(s); {temps.size} remain."
        if pos.size:
            txt += (f" Layer data spans {pos[0] - times[0]:.0f} s to {pos[-1]:.0f} s "
                    f"(last layer ends at the last temperature point).")
        return txt

    # ----- initial figure (callbacks only patch parts of it, so zoom is never reset) -----
    temps0, t0, n0, _, _ = compute(0, no_layers)
    idx0 = find_pre_spike_points(temps0, 150, lo, 10)

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=t0, y=temps0, mode="lines", name="Temperature",
        hovertemplate="t = %{x:.1f} s<br>T = %{y:.2f} °C<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[], y=[], customdata=[], mode="lines", name="Layer time",
        line=dict(color=LAYER_COLOR), xaxis="x2", yaxis="y2", visible=False,
        hovertemplate="Layer %{customdata:g}<br>ends at t = %{x:.1f} s"
                      "<br>layer time = %{y:.1f} s<extra></extra>"))
    fig.add_trace(go.Scattergl(
        x=t0[idx0], y=temps0[idx0], mode="markers",
        name=f"Pre-spike points ({idx0.size})",
        marker=dict(color="red", size=9),
        hovertemplate="t = %{x:.1f} s<br>T = %{y:.2f} °C<extra></extra>"))
    fig.update_layout(
        title=dict(text=title, y=0.97, yanchor="top"),
        template="plotly_white", uirevision="keep",
        margin=dict(t=130),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.2,
                    itemclick=False, itemdoubleclick=False),
        xaxis=dict(title="Time (s)", rangeslider=dict(visible=True)),
        yaxis=dict(title="Temperature (°C)"),
        xaxis2=dict(title="Layer number", overlaying="x", side="top", matches="x",
                    showgrid=False, color=LAYER_COLOR, visible=False,
                    tickmode="array", tickvals=[], ticktext=[]),
        yaxis2=dict(title="Layer time (s)", overlaying="y", side="right",
                    showgrid=False, color=LAYER_COLOR, visible=False),
    )

    def slider(id_, min_, max_, value):
        return dcc.Slider(id=id_, min=min_, max=max_, step=1,
                          value=int(np.clip(value, min_, max_)), tooltip=tip)

    app = Dash(__name__)
    app.layout = html.Div(style={"fontFamily": "sans-serif", "padding": "10px"}, children=[
        dcc.Store(id="layers", data=None),
        dcc.Store(id="xrange", data=None),

        # optional layer file
        html.Div(style={"display": "flex", "alignItems": "center", "gap": "15px",
                        "marginBottom": "8px"}, children=[
            dcc.Upload(
                id="layer-upload", multiple=False, accept=".csv,.txt,.tsv",
                children=html.Div("Click to add layer file (optional): CSV with layer number / layer time"),
                style={"border": "1px dashed #888", "borderRadius": "6px",
                       "padding": "12px 20px", "cursor": "pointer"}),
            html.Button("Remove layer file", id="layer-clear"),
            html.Div(id="layer-msg", style={"color": "#555"}),
        ]),

        dcc.Graph(id="graph", figure=fig, style={"height": "68vh"}),

        dcc.Checklist(
            id="show",
            options=[
                {"label": " Temperature line (blue)", "value": "temp"},
                {"label": " Layer time line (orange)", "value": "layer"},
            ],
            value=["temp", "layer"],
            inline=True,
            style={"margin": "8px 0"},
        ),

        html.Label("Peak min temp (°C)"),
        slider("peak", lo, hi, 150),
        html.Label("Min temp overall for selected points (°C)"),
        slider("mint", lo, hi, lo),
        html.Label("Drop tolerance: how far below normal counts as a dip (°C)"),
        slider("tol", 1, 50, 10),

        html.Div(style={"marginTop": "25px"}, children=[
            html.Label("Remove this many points from the end of the temperature data: "),
            dcc.Input(id="trim", type="number", min=0, step=1, value=0, debounce=True),
            html.Div(info_text(n0, temps0, np.array([]), np.array([])), id="layer-info",
                     style={"marginTop": "6px", "color": "#555"}),
        ]),

        html.Div(style={"marginTop": "25px"}, children=[
            html.Div([
                html.Label("Temperature axis (left), °C:  min "),
                dcc.Input(id="y1min", type="number", placeholder="auto", debounce=True),
                html.Label("  max "),
                dcc.Input(id="y1max", type="number", placeholder="auto", debounce=True),
            ]),
            html.Div(style={"marginTop": "6px"}, children=[
                html.Label("Layer time axis (right), s:  min "),
                dcc.Input(id="y2min", type="number", placeholder="auto", debounce=True),
                html.Label("  max "),
                dcc.Input(id="y2max", type="number", placeholder="auto", debounce=True),
            ]),
        ]),

        html.Button("Export points to CSV", id="export", style={"marginTop": "20px"}),
        dcc.Download(id="download"),
    ])

    # --- add / remove the optional layer file ---
    @app.callback(Output("layers", "data"), Output("layer-msg", "children"),
                  Input("layer-upload", "contents"), Input("layer-clear", "n_clicks"),
                  State("layer-upload", "filename"),
                  prevent_initial_call=True)
    def manage_layers(contents, _, filename):
        if ctx.triggered_id == "layer-clear":
            return None, "Layer file removed."
        if not contents:
            raise PreventUpdate
        try:
            nums, times = parse_layer_upload(contents)
        except Exception as e:
            return no_update, f"{filename}: {e}"
        return ({"nums": nums.tolist(), "times": times.tolist(), "name": filename},
                f"Loaded {filename}: {nums.size} layer points.")

    @app.callback(Output("layer-upload", "contents"), Input("layer-clear", "n_clicks"),
                  prevent_initial_call=True)
    def reset_upload(_):
        return None   # lets the same file be added again after removing it

    # --- sliders -> red points only ---
    @app.callback(Output("graph", "figure", allow_duplicate=True),
                  Input("peak", "value"), Input("mint", "value"), Input("tol", "value"),
                  State("trim", "value"),
                  prevent_initial_call=True)
    def update_points(peak_min, min_temp, tol, n_remove):
        temps, t, _ = trim_temperature(all_temps, dt, n_remove)
        idx = find_pre_spike_points(temps, peak_min, min_temp, tol)
        patch = Patch()
        patch["data"][2]["x"] = t[idx].tolist()
        patch["data"][2]["y"] = temps[idx].tolist()
        patch["data"][2]["name"] = f"Pre-spike points ({idx.size})"
        return patch

    # --- trim box or layer file changed -> temperature, layer line, red points, top axis ---
    @app.callback(Output("graph", "figure", allow_duplicate=True),
                  Output("layer-info", "children"),
                  Input("trim", "value"), Input("layers", "data"),
                  State("peak", "value"), State("mint", "value"), State("tol", "value"),
                  State("xrange", "data"), State("show", "value"),
                  prevent_initial_call=True)
    def refresh(n_remove, layer_data, peak_min, min_temp, tol, xr, show):
        nums, times = get_layers(layer_data)
        temps, t, n, pos, full = compute(n_remove, (nums, times))
        idx = find_pre_spike_points(temps, peak_min, min_temp, tol)
        tv, tt = top_ticks(xr, pos, nums, full)
        layer_visible = bool(nums.size) and "layer" in (show or [])

        patch = Patch()
        patch["data"][0]["x"] = t.tolist()
        patch["data"][0]["y"] = temps.tolist()
        patch["data"][1]["x"] = pos.tolist()
        patch["data"][1]["y"] = times.tolist()
        patch["data"][1]["customdata"] = nums.tolist()
        patch["data"][1]["visible"] = layer_visible
        patch["data"][2]["x"] = t[idx].tolist()
        patch["data"][2]["y"] = temps[idx].tolist()
        patch["data"][2]["name"] = f"Pre-spike points ({idx.size})"
        patch["layout"]["xaxis2"]["tickvals"] = tv
        patch["layout"]["xaxis2"]["ticktext"] = tt
        patch["layout"]["xaxis2"]["visible"] = layer_visible
        patch["layout"]["yaxis2"]["visible"] = layer_visible
        return patch, info_text(n, temps, pos, times)

    # --- zoom / pan / range slider -> refresh layer-number labels for the visible range ---
    @app.callback(Output("xrange", "data"),
                  Output("graph", "figure", allow_duplicate=True),
                  Input("graph", "relayoutData"),
                  State("trim", "value"), State("layers", "data"),
                  prevent_initial_call=True)
    def sync_top_axis(relayout, n_remove, layer_data):
        xr = parse_x_range(relayout)
        if xr is IGNORE:
            return no_update, no_update
        nums, times = get_layers(layer_data)
        _, _, _, pos, full = compute(n_remove, (nums, times))
        tv, tt = top_ticks(xr, pos, nums, full)
        patch = Patch()
        patch["layout"]["xaxis2"]["tickvals"] = tv
        patch["layout"]["xaxis2"]["ticktext"] = tt
        return xr, patch

    # --- checkboxes -> show/hide lines (and the orange line's axes) ---
    @app.callback(Output("graph", "figure", allow_duplicate=True),
                  Input("show", "value"), State("layers", "data"),
                  prevent_initial_call=True)
    def toggle_lines(show, layer_data):
        show = show or []
        nums, _ = get_layers(layer_data)
        layer_visible = bool(nums.size) and "layer" in show
        patch = Patch()
        patch["data"][0]["visible"] = "temp" in show
        patch["data"][1]["visible"] = layer_visible
        patch["layout"]["xaxis2"]["visible"] = layer_visible   # top layer-number axis
        patch["layout"]["yaxis2"]["visible"] = layer_visible   # right layer-time axis
        return patch

    # --- manual y-axis ranges (blank or invalid -> automatic) ---
    @app.callback(Output("graph", "figure", allow_duplicate=True),
                  Input("y1min", "value"), Input("y1max", "value"),
                  Input("y2min", "value"), Input("y2max", "value"),
                  prevent_initial_call=True)
    def set_y_ranges(y1min, y1max, y2min, y2max):
        patch = Patch()
        for axis, lo_, hi_ in (("yaxis", y1min, y1max), ("yaxis2", y2min, y2max)):
            if lo_ is not None and hi_ is not None and lo_ < hi_:
                patch["layout"][axis]["autorange"] = False
                patch["layout"][axis]["range"] = [lo_, hi_]
            else:
                patch["layout"][axis]["autorange"] = True
            # new revision tag so Plotly drops any earlier manual zoom on this axis
            patch["layout"][axis]["uirevision"] = str(time.time())
        return patch

    # --- export: pre-spike points + the layer each point falls in (empty without layer file) ---
    @app.callback(Output("download", "data"), Input("export", "n_clicks"),
                  State("peak", "value"), State("mint", "value"), State("tol", "value"),
                  State("trim", "value"), State("layers", "data"),
                  prevent_initial_call=True)
    def export(_, peak_min, min_temp, tol, n_remove, layer_data):
        nums, times = get_layers(layer_data)
        temps, t, _, pos, _ = compute(n_remove, (nums, times))
        idx = find_pre_spike_points(temps, peak_min, min_temp, tol)
        tp = t[idx]

        layer_no = np.full(idx.size, np.nan)
        layer_t = np.full(idx.size, np.nan)
        if pos.size:
            starts = pos - times                           # time at which each layer starts
            li = np.searchsorted(pos, tp, side="left")     # first layer ending at/after the point
            li_c = np.minimum(li, pos.size - 1)
            inside = (li < pos.size) & (tp >= starts[li_c])
            layer_no[inside] = nums[li_c][inside]
            layer_t[inside] = times[li_c][inside]

        df = pd.DataFrame({
            "time_s": tp,
            "temp_C": temps[idx],
            "layer_number": layer_no,
            "layer_time_s": layer_t,
        })
        return dcc.send_data_frame(df.to_csv, "pre_spike_points.csv", index=False)

    return app


if __name__ == "__main__":
    temp_path = select_excel_file("Select TEMPERATURE Excel file")
    if not temp_path:
        raise SystemExit("No temperature file selected.")

    temps = load_temperature(temp_path)
    print(f"Loaded {temps.size} temperature values from: {temp_path}")

    app = build_app(temps, SAMPLE_INTERVAL_S, Path(temp_path).name)
    Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8050")).start()
    app.run(debug=False)
    