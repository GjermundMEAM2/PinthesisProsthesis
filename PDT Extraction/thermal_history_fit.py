import base64
import io
import webbrowser
from pathlib import Path
from threading import Timer

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, Patch, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from plotly.colors import hex_to_rgb
from scipy import stats

REQUIRED = ["time_s", "temp_C", "layer_number", "layer_time_s"]
MAX_FILES = 10
PALETTE = [("Blue", "#1f77b4"), ("Orange", "#ff7f0e"), ("Green", "#2ca02c"),
           ("Red", "#d62728"), ("Purple", "#9467bd"), ("Brown", "#8c564b"),
           ("Pink", "#e377c2"), ("Gray", "#7f7f7f"), ("Olive", "#bcbd22"),
           ("Cyan", "#17becf"), ("Black", "#000000")]
COLOR_OPTIONS = [{"label": n, "value": h} for n, h in PALETTE]


# ---------- loading ----------
def parse_upload(contents):
    """Decode an uploaded CSV (time_s, temp_C, layer_number, layer_time_s)."""
    _, b64 = contents.split(",", 1)
    text = base64.b64decode(b64).decode("utf-8-sig", errors="replace")
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
    except Exception:
        df = pd.read_csv(io.StringIO(text), dtype=str)

    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing column(s) {missing}")

    out = df[REQUIRED].apply(
        lambda c: pd.to_numeric(c.str.strip().str.replace(",", ".", regex=False),
                                errors="coerce"))
    out = out.dropna(subset=["time_s", "temp_C"]).reset_index(drop=True)
    if out.empty:
        raise ValueError("no valid rows")
    return out


def to_list(col):
    return [None if np.isnan(v) else float(v) for v in col.to_numpy(dtype=float)]


# ---------- filtering ----------
def select_lowest(temps, pct, count):
    """Indices of the lowest temp_C values: `count` points, or `pct` percent of all points."""
    n_total = temps.size
    if count is not None:
        n = int(count)
    elif pct is not None:
        n = int(np.ceil(pct / 100.0 * n_total))
    else:
        n = n_total
    n = max(0, min(n, n_total))
    return np.argsort(temps, kind="stable")[:n]


# ---------- polynomial regression with uncertainty ----------
def poly_fit(x, y, degree, level, kind, k=2.0, window=10.0):
    """Least-squares polynomial fit (stable up to high degrees) with an uncertainty band.

    kind:
      "spread" -> fit +/- k * local SD of the points around the fit (kernel-smoothed)
      "conf"   -> t-based confidence band of the fitted curve
      "off"    -> no band
    window: width of the smoothing kernel, in % of the x-range.
    Returns (xg, yfit, lower, upper, r2) or None.
    """
    p = degree + 1
    if x.size < p + 1 or np.unique(x).size < p:
        return None

    x0, x1 = x.min(), x.max()
    scale = lambda v: 2.0 * (v - x0) / (x1 - x0) - 1.0
    X = np.polynomial.chebyshev.chebvander(scale(x), degree)

    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    keep = S > S.max() * max(X.shape) * np.finfo(float).eps
    rank = int(keep.sum())
    dof = x.size - rank
    if dof < 1:
        return None
    Sk, Vk = S[keep], Vt[keep].T
    beta = Vk @ ((U[:, keep].T @ y) / Sk)

    resid = y - X @ beta
    rss = float(resid @ resid)
    s2 = rss / dof                                   # global residual variance

    xg = np.linspace(x0, x1, 1000)
    Xg = np.polynomial.chebyshev.chebvander(scale(xg), degree)
    yg = Xg @ beta

    lower = upper = None
    if kind == "spread":
        h = max(window / 100.0, 0.005) * (x1 - x0)
        w = np.exp(-0.5 * ((xg[:, None] - x[None, :]) / h) ** 2)   # Gaussian kernel weights
        sw = w.sum(axis=1)
        local = (w @ resid ** 2) * (x.size / dof)    # local mean of squared residuals
        # one pseudo-observation of the global variance keeps gaps between points sensible
        var = (local + s2) / (sw + 1.0)
        half = k * np.sqrt(var)
        lower, upper = yg - half, yg + half
    elif kind == "conf":
        A = (Xg @ Vk) / Sk
        var = s2 * (A ** 2).sum(axis=1)
        half = stats.t.ppf(0.5 + level / 200.0, dof) * np.sqrt(var)
        lower, upper = yg - half, yg + half

    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - rss / tss if tss > 0 else float("nan")
    return xg, yg, lower, upper, r2


def rgba(hex_color, alpha):
    r, g, b = hex_to_rgb(hex_color)
    return f"rgba({r},{g},{b},{alpha})"


def axis_range(lo, hi):
    return [lo, hi] if lo is not None and hi is not None and lo < hi else None


# ---------- one row of per-file controls ----------
def make_row(k, name):
    return html.Div(
        style={"display": "flex", "alignItems": "center", "gap": "14px", "marginBottom": "6px"},
        children=[
            html.Span(f"{k + 1}.", style={"width": "24px"}),
            dcc.Input(id={"type": "name", "index": k}, type="text", value=name,
                      style={"width": "280px"}),
            html.Div(dcc.Dropdown(id={"type": "color", "index": k}, options=COLOR_OPTIONS,
                                  value=PALETTE[k % len(PALETTE)][1], clearable=False),
                     style={"width": "130px"}),
            dcc.Checklist(id={"type": "show", "index": k},
                          options=[{"label": " Points", "value": "pts"},
                                   {"label": " Fit curve", "value": "fit"}],
                          value=["pts", "fit"], inline=True,
                          inputStyle={"marginLeft": "12px"}),
        ])


# ---------- app ----------
def build_app():
    app = Dash(__name__)
    app.layout = html.Div(style={"fontFamily": "sans-serif", "padding": "10px"}, children=[
        dcc.Store(id="datasets", data=[]),

        html.Div(style={"display": "flex", "alignItems": "center", "gap": "15px"}, children=[
            dcc.Upload(
                id="upload", multiple=True, accept=".csv,.txt,.tsv",
                children=html.Div(f"Click to add CSV files (up to {MAX_FILES} in total)"),
                style={"border": "1px dashed #888", "borderRadius": "6px", "padding": "12px 20px",
                       "cursor": "pointer"}),
            html.Button("Clear all files", id="clear"),
            html.Div(id="upload-msg", style={"color": "#b00"}),
        ]),

        dcc.Graph(id="graph", style={"height": "62vh"}),
        html.Div(id="stats", style={"margin": "8px 0 18px"}),

        html.Div("Files", style={"fontWeight": "bold", "marginBottom": "6px"}),
        html.Div(style={"display": "flex", "gap": "14px", "marginBottom": "4px", "color": "#555"},
                 children=[html.Span("", style={"width": "24px"}),
                           html.Span("Legend name (editable)", style={"width": "280px"}),
                           html.Span("Colour", style={"width": "130px"}),
                           html.Span("Show")]),
        html.Div(id="controls", children=[]),

        html.Div(style={"marginTop": "20px"}, children=[
            html.Label("X-axis: "),
            dcc.RadioItems(id="xmode",
                           options=[{"label": " Time (s)", "value": "time_s"},
                                    {"label": " Layer number", "value": "layer_number"}],
                           value="time_s", inline=True,
                           inputStyle={"marginLeft": "15px"},
                           style={"display": "inline-block"}),
        ]),
        #pros
        html.Div(style={"marginTop": "8px"}, children=[
            dcc.Checklist(id="norm",
                          options=[{"label": " Normalize length (scale each file to 0–100 % on the X axis)",
                                    "value": "on"}],
                          value=[], inline=True),
            html.Label("      Start/end taken from: ", style={"marginLeft": "10px"}),
            dcc.RadioItems(id="normref",
                           options=[{"label": " Whole file", "value": "file"},
                                    {"label": " Selected points", "value": "sel"}],
                           value="file", inline=True, inputStyle={"marginLeft": "12px"},
                           style={"display": "inline-block"}),
        ]),

        html.Div(style={"marginTop": "20px"}, children=[
            html.Div("Show only the lowest temp_C values of each file "
                     "(use ONE of the two boxes):", style={"marginBottom": "6px"}),
            html.Label("Percentage of points (%): "),
            dcc.Input(id="pct", type="number", min=0, max=100, step="any", placeholder="e.g. 20"),
            html.Label("   or   number of points: ", style={"marginLeft": "10px"}),
            dcc.Input(id="count", type="number", min=0, step=1, placeholder="e.g. 100"),
        ]),

                html.Div(style={"marginTop": "20px"}, children=[
            html.Div("Polynomial fit", style={"fontWeight": "bold", "marginBottom": "6px"}),
            html.Label("Degree: "),
            dcc.Input(id="degree", type="number", min=1, max=100, step=1, value=2),
            html.Label("   Band: ", style={"marginLeft": "10px"}),
            dcc.RadioItems(id="band",
                           options=[{"label": " Spread of the points (local)", "value": "spread"},
                                    {"label": " Confidence (fitted curve)", "value": "conf"},
                                    {"label": " Off", "value": "off"}],
                           value="spread", inline=True, inputStyle={"marginLeft": "12px"},
                           style={"display": "inline-block"}),
            html.Div(style={"marginTop": "8px"}, children=[
                html.Label("Spread band: ± "),
                dcc.Input(id="kspread", type="number", min=0, step="any", value=2),
                html.Label(" × local SD,   smoothing window (% of x-range): "),
                dcc.Input(id="window", type="number", min=1, max=100, step="any", value=10),
                html.Label("      Confidence level (%): "),
                dcc.Input(id="level", type="number", min=50, max=99.9, step="any", value=95),
            ]),
        ]),

        html.Div(style={"marginTop": "20px"}, children=[
            dcc.Checklist(id="highlight",
                          options=[{"label": " Highlight the lowest point of each file",
                                    "value": "on"}],
                          value=["on"]),
        ]),

        html.Div(style={"marginTop": "20px"}, children=[
            html.Div("Axis ranges (fill in both min and max, leave empty for automatic)",
                     style={"fontWeight": "bold", "marginBottom": "6px"}),
            html.Label("X axis: min "),
            dcc.Input(id="xmin", type="number", placeholder="auto", debounce=True),
            html.Label("  max "),
            dcc.Input(id="xmax", type="number", placeholder="auto", debounce=True),
            html.Label("      Y axis: min ", style={"marginLeft": "20px"}),
            dcc.Input(id="ymin", type="number", placeholder="auto", debounce=True),
            html.Label("  max "),
            dcc.Input(id="ymax", type="number", placeholder="auto", debounce=True),
        ]),
    ])

    # --- add / clear files ---
    @app.callback(Output("datasets", "data"),
                  Output("controls", "children"),
                  Output("upload-msg", "children"),
                  Input("upload", "contents"), Input("clear", "n_clicks"),
                  State("upload", "filename"), State("datasets", "data"),
                  prevent_initial_call=True)
    def manage_files(contents, _, filenames, datasets):
        if ctx.triggered_id == "clear":
            return [], [], "All files cleared."
        if not contents:
            raise PreventUpdate

        datasets = list(datasets or [])
        rows = Patch()
        msgs, added = [], 0
        for c, fn in zip(contents, filenames):
            if len(datasets) >= MAX_FILES:
                msgs.append(f"Limit of {MAX_FILES} files reached, skipped: {fn}")
                continue
            try:
                df = parse_upload(c)
            except Exception as e:
                msgs.append(f"{fn}: {e}")
                continue
            k = len(datasets)
            name = Path(fn).stem
            datasets.append({"name": name, **{col: to_list(df[col]) for col in REQUIRED}})
            rows.append(make_row(k, name))
            added += 1
        return datasets, (rows if added else no_update), " | ".join(msgs)

    @app.callback(Output("upload", "contents"), Input("clear", "n_clicks"),
                  prevent_initial_call=True)
    def reset_upload(_):
        return None   # lets the same file be added again after clearing

    # --- only one of the two filter boxes can be used at a time ---
    @app.callback(Output("pct", "disabled"), Output("count", "disabled"),
                  Input("pct", "value"), Input("count", "value"))
    def lock_inputs(pct, count):
        return count is not None, pct is not None

    # --- figure ---
    #pros
    @app.callback(Output("graph", "figure"), Output("stats", "children"),
                  Input("datasets", "data"),
                  Input({"type": "name", "index": ALL}, "value"),
                  Input({"type": "color", "index": ALL}, "value"),
                  Input({"type": "show", "index": ALL}, "value"),
                  Input("xmode", "value"), Input("norm", "value"), Input("normref", "value"),
                  Input("pct", "value"), Input("count", "value"),
                  Input("degree", "value"), Input("band", "value"), Input("level", "value"),
                  Input("kspread", "value"), Input("window", "value"),
                  Input("highlight", "value"),
                  Input("xmin", "value"), Input("xmax", "value"),
                  Input("ymin", "value"), Input("ymax", "value"))
    def update(datasets, names, colors, shows, xmode, norm, normref, pct, count, degree,
               band, level, kspread, window, highlight, xmin, xmax, ymin, ymax):
        datasets = datasets or []
        degree = int(min(max(degree or 2, 1), 100))
        level = float(min(max(level or 95, 50), 99.9))
        k = max(float(kspread if kspread is not None else 2), 0.0)
        window = float(min(max(window or 10, 1), 100))
        if pct is not None:
            pct = min(max(pct, 0), 100)
        x_key = "time_s" if xmode == "time_s" else "layer_number"
        #pros
        normalize = "on" in (norm or [])
        x_label = "Time (s)" if xmode == "time_s" else "Layer number"
        if normalize:
            x_label = ("Normalized time (%)" if xmode == "time_s"
                       else "Normalized layer number (%)")

        fig = go.Figure()
        stat_rows = []

        for i, (ds, name, col, show) in enumerate(zip(datasets, names, colors, shows)):
            name = (name or "").strip() or f"File {i + 1}"
            col = col or PALETTE[i % len(PALETTE)][1]
            show = show or []
            group = f"ds{i}"

            temps = np.array(ds["temp_C"], dtype=float)
            x_all = np.array(ds[x_key], dtype=float)
            t_all = np.array(ds["time_s"], dtype=float)
            lay = np.array(ds["layer_number"], dtype=float)
            lt = np.array(ds["layer_time_s"], dtype=float)
            #pros
            sel = select_lowest(temps, pct, count)
            shown = sel[~np.isnan(x_all[sel])]        # selected points that have an x-value
            x_raw = x_all                              # keep original values for the stats line
            if normalize:
                ref = x_all[shown] if normref == "sel" else x_all[~np.isnan(x_all)]
                if ref.size:
                    lo, hi = ref.min(), ref.max()
                    x_all = (x_all - lo) / (hi - lo) * 100.0 if hi > lo else x_all - lo
            xs, ys = x_all[shown], temps[shown]
            cd = np.column_stack([t_all[shown], lay[shown], lt[shown]])

            fit = poly_fit(xs, ys, degree, level, band, k, window) if xs.size else None

            if fit is not None and "fit" in show:
                xg, yg, lower, upper, _ = fit
                if lower is not None:
                    fig.add_trace(go.Scatter(
                        x=np.concatenate([xg, xg[::-1]]),
                        y=np.concatenate([upper, lower[::-1]]),
                        fill="toself", fillcolor=rgba(col, 0.2),
                        line=dict(width=0), mode="lines", hoverinfo="skip",
                        legendgroup=group, showlegend=False))
                fig.add_trace(go.Scatter(
                    x=xg, y=yg, mode="lines", name=f"{name} (fit)",
                    line=dict(color=col, width=2), legendgroup=group,
                    hovertemplate="Fit: %{y:.2f} °C<extra></extra>"))

            if "pts" in show and xs.size:
                fig.add_trace(go.Scattergl(
                    x=xs, y=ys, customdata=cd, mode="markers", name=name,
                    marker=dict(color=col, size=8), legendgroup=group,
                    hovertemplate=("t = %{customdata[0]:.1f} s"
                                   "<br>Layer %{customdata[1]:g}"
                                   "<br>Layer time = %{customdata[2]:.1f} s"
                                   "<br>T = %{y:.2f} °C<extra></extra>")))
                if "on" in (highlight or []):
                    j = int(np.argmin(ys))
                    fig.add_trace(go.Scatter(
                        x=[xs[j]], y=[ys[j]], customdata=cd[[j]], mode="markers",
                        marker=dict(color=col, size=17, symbol="star",
                                    line=dict(color="black", width=2)),
                        legendgroup=group, showlegend=False,
                        hovertemplate=("Lowest point"
                                       "<br>t = %{customdata[0]:.1f} s"
                                       "<br>Layer %{customdata[1]:g}"
                                       "<br>T = %{y:.2f} °C<extra></extra>")))

            # ---- statistics line for this file ----
            parts = [f"{sel.size} of {temps.size} points selected"]
            if sel.size:
                parts.append(f"average {temps[sel].mean():.2f} °C")
            #pros
            if xs.size:
                j = int(np.argmin(ys))
                orig = x_raw[shown][j]
                at = f"t = {orig:.1f} s" if xmode == "time_s" else f"layer {orig:g}"
                if normalize:
                    at += f" ({xs[j]:.1f} %)"
                parts.append(f"lowest {ys[j]:.2f} °C at {at}")
            if fit is not None:
                parts.append(f"R² = {fit[4]:.3f}")
            elif xs.size:
                parts.append(f"no fit: degree {degree} needs at least {degree + 2} "
                             f"points with {degree + 1} distinct x-values")
            if sel.size - shown.size:
                parts.append(f"{sel.size - shown.size} point(s) without layer number not shown")
            stat_rows.append(html.Div([html.B(name, style={"color": col}),
                                       ": " + "  |  ".join(parts)]))

        if not datasets:
            fig.add_annotation(text="Add CSV files to begin", showarrow=False,
                               xref="paper", yref="paper", x=0.5, y=0.5,
                               font=dict(size=18, color="#888"))

        fig.update_layout(
            title="Pre-spike points", template="plotly_white",
            xaxis_title=x_label, yaxis_title="Temperature (°C)",
            legend=dict(itemclick=False, itemdoubleclick=False),
            # view resets whenever the data/filter/axis settings change, but zoom is
            # kept when only names, colours or toggles change
            uirevision=f"{len(datasets)}|{xmode}|{normalize}|{normref}|{pct}|{count}|{degree}|"
                       f"{band}|{level}|{kspread}|{window}|{xmin}|{xmax}|{ymin}|{ymax}",
        )
        xr, yr = axis_range(xmin, xmax), axis_range(ymin, ymax)
        if xr:
            fig.update_xaxes(range=xr)
        if yr:
            fig.update_yaxes(range=yr)
        return fig, stat_rows

    return app


if __name__ == "__main__":
    app = build_app()
    Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8051")).start()
    app.run(debug=False, port=8051)