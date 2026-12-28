
import os
import requests
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from sklearn.metrics import mean_absolute_error

# PAGE CONFIG
st.set_page_config(
    page_title="AirVision | AQI Intelligence",
    page_icon="🌍",
    layout="wide"
)

px.defaults.color_discrete_sequence = ["#9B8CFF", "#27D6A0", "#F5C451", "#FF647C"]

# AIRVISION 2.0 — VISUAL DESIGN SYSTEM
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {
  --bg: #080D19; --panel: #111A2B; --panel2: #151F34;
  --line: rgba(157,174,207,.14); --text: #F3F6FF; --muted: #9AA8C2;
  --purple: #9B8CFF; --green: #27D6A0; --yellow: #F5C451;
  --orange: #FF9B54; --red: #FF647C;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: radial-gradient(ellipse at 85% 0%, #20204A 0%, transparent 32%), var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: rgba(8,13,25,.82); }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#11172A,#0B1120); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] * { color: var(--text); }
.block-container { max-width: 1500px; padding: 2rem 2.2rem 3rem; }
.hero { position:relative; overflow:hidden; background: linear-gradient(115deg,rgba(38,37,88,.98),rgba(20,36,65,.96) 58%,rgba(18,66,71,.9)); padding: 34px 38px; border:1px solid rgba(155,140,255,.32); border-radius:24px; margin: 4px 0 28px; box-shadow:0 18px 60px rgba(0,0,0,.22); }
.hero:after { content:' '; position:absolute; width:230px; height:230px; right:-70px; top:-100px; border-radius:50%; background:rgba(155,140,255,.13); filter:blur(2px); }
.hero h1 { font-family:'Space Grotesk',sans-serif; color:#fff; font-size:clamp(2rem,4vw,3rem); letter-spacing:-1.5px; margin:0 0 8px; }
.hero p { color:#C2CBE0; font-size:14px; margin:4px 0; }
.hero .eyebrow { color:#B9ADFF; font-weight:800; letter-spacing:2px; font-size:11px; }
.kpi { background:linear-gradient(145deg,#17233A,#10192A); padding:21px 22px; border-radius:18px; border:1px solid var(--line); min-height:132px; box-shadow:0 10px 30px rgba(0,0,0,.13); transition:transform .2s ease,border-color .2s ease; }
.kpi:hover { transform:translateY(-3px); border-color:rgba(155,140,255,.45); }
.kpi-label { color:var(--muted); font-size:11px; font-weight:800; letter-spacing:1.2px; }
.kpi-value { color:#fff; font-family:'Space Grotesk',sans-serif; font-size:30px; font-weight:700; margin-top:12px; }
.section-title { color:#fff; font-family:'Space Grotesk',sans-serif; font-size:22px; font-weight:700; margin-top:20px; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#17233A,#10192A); border:1px solid var(--line); border-radius:16px; padding:14px 16px; }
[data-testid="stMetricLabel"] { color:var(--muted)!important; }
[data-testid="stMetricValue"] { color:#fff!important; }
div[data-testid="stPlotlyChart"] { background:#111A2B; border:1px solid var(--line); border-radius:18px; padding:10px 8px; }
.stTabs [data-baseweb="tab-list"] { gap:8px; background:#10182A; padding:7px; border:1px solid var(--line); border-radius:15px; }
.stTabs [data-baseweb="tab"] { height:42px; padding:0 15px; color:#AAB6CE; border-radius:10px; }
.stTabs [aria-selected="true"] { background:#29264F!important; color:#fff!important; }
.stButton button, .stDownloadButton button { border:1px solid rgba(155,140,255,.42); background:linear-gradient(110deg,#7565E8,#4D65B8); color:white; border-radius:11px; font-weight:700; }
.stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div { background:#111A2B; border:1px solid var(--line); border-radius:11px; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
.stAlert { border-radius:14px; }
hr { border-color:var(--line); }
small, .stCaption { color:var(--muted)!important; }
/* RESPONSIVE MOBILE DASHBOARD */
@media (max-width: 700px) {
  .block-container { padding: 1rem .8rem 2rem; }
  .hero { padding: 24px 20px; border-radius: 18px; margin-bottom: 18px; }
  .hero h1 { font-size: 2rem; line-height: 1.12; }
  .hero p { font-size: 13px; line-height: 1.55; }
  .kpi { min-height: 104px; padding: 14px; border-radius: 15px; }
  .kpi-label { font-size: 9px; letter-spacing: .8px; }
  .kpi-value { font-size: clamp(19px, 5vw, 25px); margin-top: 10px; overflow-wrap: anywhere; }

  [data-testid="stHorizontalBlock"]:has(.kpi) {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    gap: 10px !important;
    align-items: stretch !important;
  }
  [data-testid="stHorizontalBlock"]:has(.kpi) > [data-testid="column"] {
    width: auto !important;
    min-width: 0 !important;
    flex: unset !important;
  }
  .stTabs [data-baseweb="tab-list"] {
    display: flex !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    overflow-y: hidden !important;
    gap: 5px !important;
    scrollbar-width: none;
    -webkit-overflow-scrolling: touch;
  }
  .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
  .stTabs [data-baseweb="tab"] {
    flex: 0 0 auto !important;
    white-space: nowrap !important;
    padding: 0 11px !important;
    font-size: 12px !important;
  }
  [data-testid="stDataFrame"] { max-width: 100%; overflow-x: auto !important; }
  [data-testid="stPlotlyChart"] { max-width: 100%; }
  h1, h2, h3 { overflow-wrap: anywhere; }
}
</style>
""", unsafe_allow_html=True)

# LOAD DATA
def read_new(path):
    new = pd.read_csv(path)
    new.columns = [c.strip().lower().replace(" ", "_") for c in new.columns]
    names = {"area": "City", "city": "City", "date": "Date",
             "aqi": "AQI", "aqi_value": "AQI", "index_value": "AQI"}
    new = new.rename(columns=names)[["City", "Date", "AQI"]]
    text = new["Date"].astype(str)
    iso = text.str.match(r"\d{4}-").all()
    new["Date"] = pd.to_datetime(text, dayfirst=not iso, errors="coerce")
    new["City"] = new["City"].str.strip()
    return new

@st.cache_data
def load_data():
    data = pd.read_csv("cleaned_aqi.csv")
    data["Date"] = pd.to_datetime(data["Date"])
    if os.path.exists("new_aqi.csv"):
        data = pd.concat([data, read_new("new_aqi.csv")], ignore_index=True)
    data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")
    data = data.dropna(subset=["City", "Date", "AQI"])
    data = data.drop_duplicates(subset=["City", "Date"], keep="last")
    return data.sort_values("Date")

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

# AQI CATEGORY
def aqi_category(value):
    if value <= 50:
        return "Good"
    elif value <= 100:
        return "Satisfactory"
    elif value <= 200:
        return "Moderate"
    elif value <= 300:
        return "Poor"
    elif value <= 400:
        return "Very Poor"
    return "Severe"

ADVICE = {
    "Good": "Air is clean. Outdoor activity is fine.",
    "Satisfactory": "Very sensitive people may feel mild discomfort.",
    "Moderate": "People with asthma, lung or heart disease should limit long outdoor exertion.",
    "Poor": "Reduce long or heavy outdoor activity.",
    "Very Poor": "Avoid outdoor exercise. Sensitive people should stay indoors.",
    "Severe": "Stay indoors as much as possible and follow official advisories."
}

# SIDEBAR
st.sidebar.markdown("## 🌍 AIRVISION")
st.sidebar.caption("AIR QUALITY INTELLIGENCE")

cities = sorted(df["City"].unique())

selected_city = st.sidebar.selectbox(
    "📍 Select Indian City",
    cities,
    index=cities.index("Delhi") if "Delhi" in cities else 0
)

st.sidebar.divider()
st.sidebar.markdown("### About this project")
st.sidebar.write(
    "Historical air pollution analysis and "
    "machine-learning-based AQI forecasting."
)
st.sidebar.caption("Data source: Kaggle – Air Quality Data in India")

# SELECTED CITY DATA
city_df = df[df["City"] == selected_city].copy()

avg_aqi = city_df["AQI"].mean()
max_aqi = city_df["AQI"].max()
latest_aqi = city_df.sort_values("Date").iloc[-1]["AQI"]
category = aqi_category(latest_aqi)

# HEADER
st.markdown("""
<div class="hero">
    <p class="eyebrow">AIR QUALITY INTELLIGENCE • INDIA</p>
    <h1>🌍 AirVision 2.0</h1>
    <p>Understand the air. Explore the trends. See what may come next.</p>
    <p>Historical air-quality insights and data-driven AQI forecasting in one place.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    f"### 📍 {selected_city} — Air Quality Overview"
)

# KPI CARDS
c1, c2, c3, c4 = st.columns(4)

cards = [
    ("LATEST AQI", f"{latest_aqi:.1f}"),
    ("AVERAGE AQI", f"{avg_aqi:.1f}"),
    ("MAXIMUM AQI", f"{max_aqi:.1f}"),
    ("AIR QUALITY", category)
]

for col, (label, value) in zip([c1,c2,c3,c4], cards):
    col.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

latest_date = city_df["Date"].max()
st.caption(
    f"Last available record: {latest_date:%d %b %Y} • Historical dataset (not a live reading)."
)

message = f"**{category}:** {ADVICE[category]}"
if latest_aqi <= 100:
    st.success(message)
elif latest_aqi <= 200:
    st.warning(message)
else:
    st.error(message)

# TABS
tab_live, tab1, tab2, tab3, tab4 = st.tabs([
    "🔴 Live AQI",
    "🏙️ City Analysis",
    "🌦️ Seasonal Trends",
    "🔮 AQI Forecast",
    "📁 Historical Data"
])

# COMMON CHART THEME
chart_layout = dict(
    template="plotly_dark",
    paper_bgcolor="#111A2B",
    plot_bgcolor="#111A2B",
    font=dict(color="#D7DFF0", family="DM Sans"),
    margin=dict(l=20,r=20,t=50,b=30)
)

# LIVE AQI (CPCB via data.gov.in)
URL = "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"

@st.cache_data(ttl=900)
def load_live(key):
    rows, offset = [], 0
    while offset < 20000:
        r = requests.get(URL, timeout=20, params={
            "api-key": key, "format": "json", "limit": 1000, "offset": offset})
        r.raise_for_status()
        batch = r.json().get("records", [])
        if not batch:
            break
        rows += batch
        offset += len(batch)
    live = pd.DataFrame(rows)
    col = "avg_value" if "avg_value" in live else "pollutant_avg"
    live["value"] = pd.to_numeric(live[col], errors="coerce")
    return live.dropna(subset=["value"])

with tab_live:
    st.markdown("### 🔴 Live AQI (approximate)")
    try:
        key = st.secrets["DATA_GOV_API_KEY"]
    except Exception:
        key = None
    if not key:
        st.info("Add DATA_GOV_API_KEY in Streamlit secrets to see live data.")
    else:
        try:
            live = load_live(key)
            state = st.selectbox("State", sorted(live["state"].unique()))
            part = live[live["state"] == state]
            town = st.selectbox("City", sorted(part["city"].unique()))
            part = part[part["city"] == town]
            stations = part.groupby("station")["value"].max()
            now = stations.mean()
            st.metric(f"{town} AQI (approx.)", f"{now:.0f}", aqi_category(now),
                      delta_color="off")
            st.dataframe(stations.round(0).rename("AQI").reset_index(),
                         hide_index=True, use_container_width=True)
            st.caption(f"Source: CPCB via data.gov.in. Updated: {part['last_update'].max()}. "
                       "Estimate: highest pollutant value per station, averaged.")
        except Exception:
            st.error("Live data is unavailable right now. Check the API key or try later.")

# TAB 1: CITY COMPARISON
with tab1:
    st.markdown("### City-wise Pollution Comparison")

    city_avg = (
        df.groupby("City")["AQI"]
        .mean()
        .reset_index()
        .sort_values("AQI", ascending=False)
        .head(15)
    )

    fig1 = px.bar(
        city_avg,
        x="City",
        y="AQI",
        color="AQI",
        color_continuous_scale=["#27D6A0", "#F5C451", "#FF9B54", "#FF647C"],
        title="Top 15 Cities by Average AQI"
    )
    fig1.update_layout(**chart_layout)
    fig1.update_xaxes(tickangle=-35)

    st.plotly_chart(fig1, use_container_width=True)

    st.markdown("### Selected City AQI History")

    history_fig = px.line(
        city_df,
        x="Date",
        y="AQI",
        title=f"{selected_city} Historical AQI"
    )
    history_fig.update_traces(line=dict(width=2))
    history_fig.update_layout(**chart_layout)

    st.plotly_chart(history_fig, use_container_width=True)

    st.markdown("### Compare Cities")

    chosen = st.multiselect(
        "Choose up to 4 cities",
        cities,
        default=[selected_city],
        max_selections=4
    )

    if chosen:
        monthly = (
            df[df["City"].isin(chosen)]
            .groupby(["City", pd.Grouper(key="Date", freq="MS")])["AQI"]
            .mean()
            .reset_index()
        )
        compare_fig = px.line(
            monthly,
            x="Date",
            y="AQI",
            color="City",
            title="Monthly Average AQI"
        )
        compare_fig.update_layout(**chart_layout)
        st.plotly_chart(compare_fig, use_container_width=True)

# TAB 2: SEASONAL ANALYSIS
with tab2:
    st.markdown("### Seasonal Pollution Patterns")

    def get_season(month):
        if month in [12,1,2]:
            return "Winter"
        elif month in [3,4,5]:
            return "Summer"
        elif month in [6,7,8,9]:
            return "Monsoon"
        return "Post-Monsoon"

    seasonal_df = city_df.copy()
    seasonal_df["Season"] = seasonal_df["Date"].dt.month.apply(get_season)

    season_order = [
        "Winter", "Summer", "Monsoon", "Post-Monsoon"
    ]

    seasonal_avg = (
        seasonal_df.groupby("Season")["AQI"]
        .mean()
        .reindex(season_order)
        .dropna()
        .reset_index()
    )

    fig2 = px.bar(
        seasonal_avg,
        x="Season",
        y="AQI",
        color="AQI",
        color_continuous_scale=["#27D6A0", "#F5C451", "#FF9B54", "#FF647C"],
        title=f"Seasonal AQI – {selected_city}"
    )
    fig2.update_layout(**chart_layout)

    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(
        seasonal_avg.round(2),
        use_container_width=True,
        hide_index=True
    )

# TAB 3: FORECAST
with tab3:
    st.markdown("### 🔮 7-Day AQI Prediction")

    prophet_data = (
        city_df[["Date","AQI"]]
        .rename(columns={"Date":"ds","AQI":"y"})
        .groupby("ds")["y"]
        .mean()
        .reset_index()
        .sort_values("ds")
    )

    if len(prophet_data) >= 30:

        with st.spinner("Training Prophet forecasting model..."):

            yearly = (
                prophet_data["ds"].max() -
                prophet_data["ds"].min()
            ).days >= 365

            model = Prophet(
                yearly_seasonality=yearly,
                weekly_seasonality=True,
                daily_seasonality=False
            )

            model.fit(prophet_data)

            future = model.make_future_dataframe(periods=7)
            forecast = model.predict(future)

        # AQI cannot be negative
        cols = ["yhat", "yhat_lower", "yhat_upper"]
        forecast[cols] = forecast[cols].clip(lower=0)

        future_rows = forecast.tail(7).copy()

        # NEXT-DAY FORECAST: first date after the latest available dataset date
        next_day = future_rows.iloc[0]
        next_day_aqi = float(next_day["yhat"])
        next_day_category = aqi_category(next_day_aqi)
        next_day_date = pd.Timestamp(next_day["ds"])
        next_day_low = float(next_day["yhat_lower"])
        next_day_high = float(next_day["yhat_upper"])

        st.markdown("### 🤖 Next-Day AI AQI Forecast")
        st.caption(
            f"Prediction for {next_day_date:%A, %d %B %Y} — "
            "the day immediately after the latest date in this dataset."
        )
        f1, f2, f3 = st.columns(3)
        f1.metric("Predicted AQI", f"{next_day_aqi:.0f}")
        f2.metric("Expected category", next_day_category)
        f3.metric("Model range", f"{next_day_low:.0f}–{next_day_high:.0f}")

        st.info(
            "Important: this is a time-series model estimate based on the "
            "historical dataset, not a live measurement. It represents tomorrow "
            "only when the dataset's latest date is today. Forecast reliability "
            "depends on data freshness and quality."
        )

        st.dataframe(
            future_rows[
                ["ds","yhat","yhat_lower","yhat_upper"]
            ].rename(columns={
                "ds":"Date",
                "yhat":"Predicted AQI",
                "yhat_lower":"Lower Range",
                "yhat_upper":"Upper Range"
            }).round(2),
            use_container_width=True,
            hide_index=True
        )

        fig3 = go.Figure()

        recent = prophet_data.tail(90)

        fig3.add_trace(go.Scatter(
            x=recent["ds"],
            y=recent["y"],
            mode="lines",
            name="Historical AQI"
        ))

        fig3.add_trace(go.Scatter(
            x=future_rows["ds"],
            y=future_rows["yhat"],
            mode="lines",
            name="Predicted AQI"
        ))

        fig3.add_trace(go.Scatter(
            x=future_rows["ds"],
            y=future_rows["yhat_upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            name="Upper Range"
        ))

        fig3.add_trace(go.Scatter(
            x=future_rows["ds"],
            y=future_rows["yhat_lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            name="Prediction Range"
        ))

        fig3.update_layout(
            title=f"{selected_city} – Historical & Forecast AQI",
            **chart_layout
        )

        st.plotly_chart(fig3, use_container_width=True)

        # 7-DAY BACKTEST
        st.markdown("### 📊 7-Day Forecast Test (MAE)")

        cutoff = prophet_data["ds"].max() - pd.Timedelta(days=7)
        train = prophet_data[prophet_data["ds"] <= cutoff]
        test = prophet_data[prophet_data["ds"] > cutoff]

        if len(train) >= 30 and len(test) > 0:

            with st.spinner("Testing the model on the last 7 days..."):

                eval_model = Prophet(
                    yearly_seasonality=(
                        (train["ds"].max() - train["ds"].min()).days >= 365
                    ),
                    weekly_seasonality=True,
                    daily_seasonality=False
                )
                eval_model.fit(train)
                predicted = eval_model.predict(test[["ds"]])["yhat"].clip(lower=0)

                mae = mean_absolute_error(test["y"], predicted)
                baseline = mean_absolute_error(
                    test["y"], [train["y"].iloc[-1]] * len(test)
                )

            m1, m2 = st.columns(2)
            m1.metric("Prophet MAE", f"{mae:.2f}")
            m2.metric("Simple baseline MAE", f"{baseline:.2f}")
            st.caption(
                "Lower is better. Baseline repeats the last known AQI. "
                "This tests only one 7-day window."
            )

        else:
            st.warning("Not enough records to test the forecast.")

    else:
        st.warning("Not enough historical records for forecasting.")

# TAB 4: HISTORICAL DATA
with tab4:
    st.markdown("### Historical AQI Records")

    st.write(f"Total records for {selected_city}: {len(city_df)}")

    st.dataframe(
        city_df.sort_values("Date", ascending=False),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download CSV",
        city_df.to_csv(index=False),
        file_name=f"{selected_city}_aqi.csv",
        mime="text/csv"
    )

# FOOTER
st.divider()

st.markdown("""
<div style="text-align:center; color:#C9D5DD; padding:15px;">
    <b>🌍 AIRVISION INTELLIGENCE</b><br>
    Air Pollution Analysis & Forecasting System<br>
    <small>Python • Pandas • Plotly • Prophet • Streamlit</small>
</div>
""", unsafe_allow_html=True)
