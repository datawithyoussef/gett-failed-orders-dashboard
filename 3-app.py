"""Gett Failed Orders - a live, filterable view of the analysis.

Data: github.com/datawithyoussef/Gett-Failed-Orders-Analysis
Run locally:  streamlit run app.py
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_RAW = "https://raw.githubusercontent.com/datawithyoussef/Gett-Failed-Orders-Analysis/main"
HERE = Path(__file__).parent

CLIENT = "#38bdf8"
REJECTED = "#f87171"
NO_DRIVER = "#38bdf8"
WITH_DRIVER = "#818cf8"

REASONS = ["Client cancelled", "System rejected"]
DRIVERS = ["No driver", "With driver"]
QUADRANTS = ["NW", "NE", "SW", "SE"]

CHART_CONFIG = {"displayModeBar": False, "displaylogo": False}

st.set_page_config(
    page_title="Gett Failed Orders - Live Explorer",
    page_icon=":bar_chart:",
    layout="wide",
)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def _read_csv(name: str) -> pd.DataFrame:
    """Use a local copy of the file if it sits next to app.py, else fetch it."""
    local = HERE / name
    if local.exists():
        return pd.read_csv(local)
    with urllib.request.urlopen(f"{REPO_RAW}/{name}", timeout=60) as response:
        return pd.read_csv(io.BytesIO(response.read()))


@st.cache_data(show_spinner="Loading the Gett data...")
def load_data() -> tuple[pd.DataFrame, dict]:
    orders = _read_csv("data_orders.csv")

    # The time column holds a wall-clock time with no date attached.
    orders["order_datetime"] = pd.to_datetime(orders["order_datetime"], format="%H:%M:%S")
    orders["hour"] = orders["order_datetime"].dt.hour
    orders["failure_reason"] = orders["order_status_key"].map({4: "Client cancelled", 9: "System rejected"})
    orders["driver_assigned"] = orders["is_driver_assigned_key"].map({1: "With driver", 0: "No driver"})

    # How many drivers each order was offered to, from the dispatch log.
    try:
        offers = _read_csv("data_offers.csv")
        counts = offers.groupby("order_gk").size().rename("offers")
        orders = orders.merge(counts, left_on="order_gk", right_index=True, how="left")
        offer_rows = len(offers)
        dispatched = counts.size
    except Exception:  # the log is a 9 MB download; the page still works without it
        orders["offers"] = pd.NA
        offer_rows = dispatched = 0

    # Pickup quadrants, split at the median pickup point of the whole file.
    # Same convention as the HTML explorer: the upper of the two middle values,
    # so both versions of the page report the same quadrant counts.
    lat_sorted = orders["origin_latitude"].sort_values().to_numpy()
    lon_sorted = orders["origin_longitude"].sort_values().to_numpy()
    mid_lat = float(lat_sorted[len(lat_sorted) // 2])
    mid_lon = float(lon_sorted[len(lon_sorted) // 2])
    north = orders["origin_latitude"] > mid_lat
    east = orders["origin_longitude"] > mid_lon
    orders["quadrant"] = [("N" if n else "S") + ("E" if e else "W") for n, e in zip(north, east)]

    # Same outlier rule as the notebook: 1.5 x IQR inside each driver group,
    # with the bounds fixed from the full file so filtered views stay comparable.
    bounds = {}
    for group in DRIVERS:
        values = orders.loc[
            (orders["driver_assigned"] == group) & orders["cancellations_time_in_seconds"].notna(),
            "cancellations_time_in_seconds",
        ]
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        bounds[group] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    meta = {
        "rows": len(orders),
        "mid_lat": mid_lat,
        "mid_lon": mid_lon,
        "offer_rows": offer_rows,
        "dispatched": dispatched,
        "bounds": bounds,
    }
    return orders, meta


def clean_cancellations(frame: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Client cancellations with a usable timer, outliers removed per driver group."""
    out = frame.dropna(subset=["cancellations_time_in_seconds"])
    out = out[out["cancellations_time_in_seconds"] > 0]
    keep = out.apply(
        lambda r: meta["bounds"][r["driver_assigned"]][0]
        <= r["cancellations_time_in_seconds"]
        <= meta["bounds"][r["driver_assigned"]][1],
        axis=1,
    )
    return out[keep]


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def _style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=10, r=10, t=46, b=64),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", size=12),
        title=dict(font=dict(size=15, color="#f8fafc"), x=0, xanchor="left"),
        legend=dict(orientation="h", yanchor="top", y=-0.32, x=0, title=None),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zeroline=False)
    return fig


def hour_chart(frame: pd.DataFrame) -> go.Figure:
    by_hour = (
        frame.groupby(["hour", "failure_reason"]).size().unstack(fill_value=0).reindex(range(24), fill_value=0)
    )
    fig = go.Figure()
    for reason, color in (("Client cancelled", CLIENT), ("System rejected", REJECTED)):
        if reason in by_hour:
            fig.add_bar(x=by_hour.index, y=by_hour[reason], name=reason, marker_color=color)
    fig.update_layout(barmode="stack", title="Failed orders by hour of day")
    fig.update_xaxes(title="hour of day", dtick=3)
    return _style(fig)


def mix_chart(frame: pd.DataFrame) -> go.Figure:
    by_hour = frame.groupby(["hour", "failure_reason"]).size().unstack(fill_value=0).reindex(range(24))
    total = by_hour.sum(axis=1)
    share = (by_hour.get("System rejected", 0) / total.replace(0, pd.NA) * 100).dropna()
    overall = (frame["failure_reason"] == "System rejected").mean() * 100

    fig = go.Figure()
    fig.add_scatter(x=share.index, y=share.values, mode="lines+markers", name="System-reject share",
                    line=dict(color=REJECTED, width=2), marker=dict(size=5))
    if overall == overall:  # not NaN
        fig.add_hline(y=overall, line_dash="dash", line_color="#facc15")
    fig.update_layout(title=f"Share of failures the system rejected (selection: {overall:.1f}%)")
    fig.update_xaxes(title="hour of day", dtick=3)
    fig.update_yaxes(title="%", range=[0, 100])
    return _style(fig)


def cancel_chart(clean: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for group, color in (("No driver", NO_DRIVER), ("With driver", WITH_DRIVER)):
        part = clean[clean["driver_assigned"] == group]
        if part.empty:
            continue
        medians = part.groupby("hour")["cancellations_time_in_seconds"].median()
        fig.add_scatter(x=medians.index, y=medians.values, mode="lines+markers", name=group,
                        line=dict(color=color, width=2), marker=dict(size=5))
    fig.update_layout(title="Median time to cancel, by driver state")
    fig.update_xaxes(title="hour of day", dtick=3)
    fig.update_yaxes(title="seconds", rangemode="tozero")
    return _style(fig)


def offers_chart(frame: pd.DataFrame) -> go.Figure:
    part = frame.dropna(subset=["offers"]).copy()
    part["offers_capped"] = part["offers"].clip(upper=9)
    fig = go.Figure()
    for reason, color in (("Client cancelled", CLIENT), ("System rejected", REJECTED)):
        counts = part.loc[part["failure_reason"] == reason, "offers_capped"].value_counts().sort_index()
        fig.add_bar(x=counts.index, y=counts.values, name=reason, marker_color=color)
    fig.update_layout(barmode="group", title="Driver offers sent before the order failed")
    fig.update_xaxes(title="offers sent for that order", dtick=1)
    return _style(fig)


def map_chart(frame: pd.DataFrame, meta: dict) -> go.Figure:
    fig = go.Figure()
    for reason, color in (("Client cancelled", CLIENT), ("System rejected", REJECTED)):
        part = frame[frame["failure_reason"] == reason]
        fig.add_scattergl(
            x=part["origin_longitude"], y=part["origin_latitude"], mode="markers", name=reason,
            marker=dict(size=4, color=color, opacity=0.45), hoverinfo="skip",
        )
    fig.add_vline(x=meta["mid_lon"], line_dash="dash", line_color="rgba(255,255,255,.25)")
    fig.add_hline(y=meta["mid_lat"], line_dash="dash", line_color="rgba(255,255,255,.25)")
    fig.update_layout(title="Where the failed pickups are")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1.6)
    return _style(fig, height=400)


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
orders, meta = load_data()

st.title("Why do orders fail? Live explorer")
st.caption(
    f"Gett (UK) failed orders · {meta['rows']:,} failed orders"
    + (f" and the {meta['offer_rows']:,}-row driver dispatch log" if meta["offer_rows"] else "")
    + " · source: github.com/datawithyoussef/Gett-Failed-Orders-Analysis"
)

with st.sidebar:
    st.subheader("Filters")
    reason = st.radio("Failure reason", ["All"] + REASONS, index=0, key="reason")
    driver = st.radio("Driver assigned", ["All"] + DRIVERS, index=0, key="driver")
    quadrant = st.radio("Pickup quadrant", ["All"] + QUADRANTS, index=0, key="quadrant")
    hours = st.slider("Hour of day", 0, 23, (0, 23), format="%02d:00", key="hours")
    st.button(
        "Reset filters",
        on_click=lambda: st.session_state.update(
            reason="All", driver="All", quadrant="All", hours=(0, 23)
        ),
    )
    st.caption("Quadrants split the pickups at the median point of the file. The dataset has no city column.")

filtered = orders[orders["hour"].between(hours[0], hours[1])]
if reason != "All":
    filtered = filtered[filtered["failure_reason"] == reason]
if driver != "All":
    filtered = filtered[filtered["driver_assigned"] == driver]
if quadrant != "All":
    filtered = filtered[filtered["quadrant"] == quadrant]

clean = clean_cancellations(filtered, meta)
total = len(filtered)

if total == 0:
    st.info("No orders match these filters. Widen the hour range or reset the filters.")
    st.stop()

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Failed orders", f"{total:,}", help=f"of {meta['rows']:,} in the file")
c2.metric("Client cancelled", f"{(filtered['failure_reason'] == 'Client cancelled').mean() * 100:.1f}%",
          help=f"{(filtered['failure_reason'] == 'Client cancelled').sum():,} orders")
c3.metric("System rejected", f"{(filtered['failure_reason'] == 'System rejected').mean() * 100:.1f}%",
          help=f"{(filtered['failure_reason'] == 'System rejected').sum():,} orders")
c4.metric("No driver assigned", f"{(filtered['driver_assigned'] == 'No driver').mean() * 100:.1f}%",
          help=f"{(filtered['driver_assigned'] == 'No driver').sum():,} orders")

no_driver_median = clean.loc[clean["driver_assigned"] == "No driver", "cancellations_time_in_seconds"].median()
c5.metric("Median wait to cancel", "-" if pd.isna(no_driver_median) else f"{no_driver_median:.0f} s",
          help="no driver · " + (f"n = {len(clean[clean['driver_assigned'] == 'No driver']):,}"
                                 if not pd.isna(no_driver_median) else "no cancellation timer in this selection"))
no_offer = filtered["offers"].isna().mean() * 100 if meta["offer_rows"] else float("nan")
c6.metric("Never got an offer", "-" if pd.isna(no_offer) else f"{no_offer:.1f}%",
          help="failed orders with no row in the dispatch log")

left, right = st.columns(2)
with left:
    st.plotly_chart(hour_chart(filtered), theme=None, key="c_hour", config=CHART_CONFIG)
    st.plotly_chart(cancel_chart(clean), theme=None, key="c_cancel", config=CHART_CONFIG)
with right:
    st.plotly_chart(mix_chart(filtered), theme=None, key="c_mix", config=CHART_CONFIG)
    if meta["offer_rows"]:
        st.plotly_chart(offers_chart(filtered), theme=None, key="c_offers", config=CHART_CONFIG)
    else:
        st.info("The dispatch log is not available, so the offers chart is hidden.")

map_col, side_col = st.columns([1.05, 1])
with map_col:
    st.plotly_chart(map_chart(filtered, meta), theme=None, key="c_map", config=CHART_CONFIG)
    st.caption(
        f"{total:,} of {meta['rows']:,} failed orders shown"
        + ("" if quadrant == "All" else f" · {quadrant} quadrant only")
    )

with side_col:
    st.markdown("##### The same selection, by pickup quadrant")
    table = (
        filtered.groupby("quadrant")
        .agg(
            Failed_orders=("order_gk", "size"),
            System_reject_pct=("failure_reason", lambda s: (s == "System rejected").mean() * 100),
            No_driver_pct=("driver_assigned", lambda s: (s == "No driver").mean() * 100),
        )
        .reindex([q for q in QUADRANTS if q in set(filtered["quadrant"])])
    )
    table = table.rename(
        columns={
            "Failed_orders": "Orders",
            "System_reject_pct": "Rejected %",
            "No_driver_pct": "No driver %",
        }
    )
    table.index.name = "Quadrant"
    st.dataframe(
        table.style.format({"Orders": "{:,.0f}", "Rejected %": "{:.1f}", "No driver %": "{:.1f}"}),
        width="stretch",
    )
    st.caption("A quadrant is the pickup point's position relative to the median pickup, not a city district.")

st.download_button(
    "Download the filtered rows as CSV",
    filtered.drop(columns=["order_datetime"]).to_csv(index=False).encode("utf-8"),
    file_name="gett_failed_orders_filtered.csv",
    mime="text/csv",
)

st.divider()

st.subheader("What this shows")
st.markdown(
    f"""
- **The bottleneck is matching, not the trip.** {(orders["failure_reason"] == "Client cancelled").mean() * 100:.0f}% of the
  {meta["rows"]:,} failures are customer cancellations and the rest are system rejections, but
  {(orders["driver_assigned"] == "No driver").mean() * 100:.0f}% of them died before a driver was assigned.
- **Customers do not wait in silence.** With no driver matched the median customer cancels after about
  85 seconds; once a driver is on the way they wait far longer.
- **Two problems at two times.** Failures peak at 08:00 and again between 21:00 and midnight, and the
  share of system rejections climbs at night, which is consistent with thinner driver supply.
- **Some orders never got a chance.** Roughly three in ten failed orders never received a single driver offer.
"""
)

with st.expander("What this data can't tell you"):
    st.markdown(
        """
- **Only failed orders are in the file.** There is no row for a completed trip, so the failure rate is an
  estimate built from the overlap with the dispatch log, not a measured number.
- **There are no dates**, only a wall-clock time, so no weekday-versus-weekend comparison and no seasonality.
- **There is no city, borough or zone column.** The only location is the pickup latitude and longitude, and
  those coordinates are anonymised: they sit in one small cluster and do not correspond to real addresses.
  The quadrant filter is therefore a relative split, not a map of a city.
- **Busy hours have more failures, but that is a count, not a rate.** Without total orders per hour we cannot
  say an hour is more likely to fail.
- **No driver-level or pickup-location attributes**, so the recommendations are hypotheses to test, not
  causal claims.
- **ETA exists only for orders that reached a driver** (about a quarter of failures), so its link with
  failures is an association, not evidence that ETA predicts failure.
"""
    )

st.caption(
    "Built from data_orders.csv and data_offers.csv in the Gett-Failed-Orders-Analysis repo. "
    "Cancellation medians use the same 1.5 x IQR outlier rule as the notebook."
)
