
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

# DARK DASHBOARD THEME
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
html, body, .stApp { font-family:'Sora',sans-serif; }
.stApp { background:radial-gradient(ellipse at 75% 0%,#1d2b55 0%,transparent 45%),#0a0e1f; color:#d6e4ee; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#0d1226; border-right:1px solid #252d4a; }
[data-testid="stSidebar"] *, h1, h2, h3, h4, label { color:#d6e4ee !important; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color:#10162c !important; }
.block-container { max-width:1500px; padding:2rem 1.5rem; }
.top { display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; border-bottom:1px solid #252d4a; padding-bottom:12px; margin-bottom:14px; }
.top b { font-size:26px; color:#fff; } .top span { color:#9aa8c2; font-size:13px; }
div[data-testid="stPlotlyChart"], [data-testid="stMetric"], .card { background:#151b33; border:1px solid #2a3356; border-radius:16px; padding:8px; }
.card { padding:14px; margin-bottom:10px; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(120px,1fr)); gap:10px; }
.grid .card small { color:#9aa8c2; } .grid .card div { font-size:24px; font-weight:700; color:#fff; }
.stTabs [data-baseweb="tab-list"] { overflow-x:auto; }
.stTabs [aria-selected="true"] { color:#f5a623 !important; }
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
latest_date = city_df["Date"].max()
st.markdown(f"""<div class="top"><div><b>AirVision</b><br><span>Air quality dashboard for India</span></div>
<span>{selected_city}<br>Last record: {latest_date:%d %b %Y} (historical)</span></div>""", unsafe_allow_html=True)

COLORS = {"Good":"#2ecc71","Satisfactory":"#a3d94f","Moderate":"#ffd43b",
          "Poor":"#ff922b","Very Poor":"#f0466e","Severe":"#b0306a"}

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

try:
    key = st.secrets["DATA_GOV_API_KEY"]
except Exception:
    key = None

# TABS
tab_home, tab_live, tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dashboard",
    "🔴 Live AQI",
    "🏙️ City Analysis",
    "🌦️ Seasonal Trends",
    "🔮 AQI Forecast",
    "📁 Historical Data"
])

# COMMON CHART THEME
chart_layout = dict(
    template="plotly_dark",
    paper_bgcolor="#151b33",
    plot_bgcolor="#151b33",
    font=dict(color="#D7DFF0", family="Sora"),
    margin=dict(l=20,r=20,t=50,b=30)
)

# DASHBOARD
COORDS = {
 "Ahmedabad":(23.02,72.57),"Aizawl":(23.73,92.72),"Amaravati":(16.51,80.52),"Amritsar":(31.63,74.87),
 "Bengaluru":(12.97,77.59),"Bhopal":(23.26,77.41),"Brajrajnagar":(21.82,83.92),"Chandigarh":(30.73,76.78),
 "Chennai":(13.08,80.27),"Coimbatore":(11.02,76.96),"Delhi":(28.61,77.21),"Ernakulam":(9.98,76.28),
 "Gurugram":(28.46,77.03),"Guwahati":(26.14,91.74),"Hyderabad":(17.39,78.49),"Jaipur":(26.91,75.79),
 "Jorapokhar":(23.70,86.41),"Kochi":(9.93,76.27),"Kolkata":(22.57,88.36),"Lucknow":(26.85,80.95),
 "Mumbai":(19.08,72.88),"Patna":(25.59,85.14),"Shillong":(25.58,91.89),"Talcher":(20.95,85.23),
 "Thiruvananthapuram":(8.52,76.94),"Visakhapatnam":(17.69,83.22)}

def plot(fig, height, **extra):
    fig.update_layout(**{**chart_layout, "height": height, **extra})
    st.plotly_chart(fig, use_container_width=True)

with tab_home:
    # latest record of every city, each with its own date
    last = df.sort_values("Date").groupby("City").tail(1).copy()
    last["Category"] = last["AQI"].apply(aqi_category)

    left, right = st.columns([1, 2])
    with left:
        steps = [0, 50, 100, 200, 300, 400, 500]
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=latest_aqi,
            title={"text": category},
            number={"font": {"color": COLORS[category], "size": 54}},
            gauge={"axis": {"range": [0, max(500, latest_aqi)]}, "bar": {"color": "#d6e4ee", "thickness": .2},
                   "steps": [{"range": [a, b], "color": c}
                             for a, b, c in zip(steps, steps[1:], COLORS.values())]}))
        plot(gauge, 300, margin=dict(l=30, r=30, t=60, b=10))
        st.markdown(f'<div class="card"><b>Health advice</b><br>{ADVICE[category]}</div>',
                    unsafe_allow_html=True)
    with right:
        pts = last[last["City"].isin(COORDS)]
        globe = go.Figure(go.Scattergeo(
            lat=[COORDS[c][0] for c in pts["City"]], lon=[COORDS[c][1] for c in pts["City"]],
            text=[f"{c}: {a:.0f} ({d:%d %b %Y})" for c, a, d in zip(pts["City"], pts["AQI"], pts["Date"])],
            hoverinfo="text",
            marker=dict(size=[18 if c == selected_city else 11 for c in pts["City"]],
                        color=[COLORS[k] for k in pts["Category"]], line=dict(width=1, color="#fff"))))
        globe.update_geos(projection_type="orthographic", projection_rotation=dict(lat=22, lon=80),
                          projection_scale=2.2, showcountries=False, showland=True, landcolor="#27325c",
                          showocean=True, oceancolor="#0d1530", bgcolor="#151b33", coastlinecolor="#5b6da8")
        plot(globe, 430, margin=dict(l=0, r=0, t=40, b=0), title="Latest AQI across India (drag to rotate)")

    st.markdown("#### Pollutants (live)")
    if key:
        try:
            now_df = load_live(key)
            now_df = now_df[now_df["city"].str.lower() == selected_city.lower()]
            if now_df.empty:
                st.info(f"No live stations found for {selected_city}.")
            else:
                vals = now_df.groupby("pollutant_id")["value"].mean()
                cards = "".join(f'<div class="card"><small>{p}</small><div>{v:.0f}</div></div>'
                                for p, v in vals.items())
                st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)
                st.caption(f"CPCB via data.gov.in, station average. Updated: {now_df['last_update'].max()}")
        except Exception:
            st.info("Live data is unavailable right now.")
    else:
        st.info("Add DATA_GOV_API_KEY in Streamlit secrets to see pollutant cards.")

    left, right = st.columns([2, 1])
    with left:
        days = st.radio("History", [30, 90, 365], horizontal=True, format_func=lambda d: f"{d} days")
        hist = city_df[city_df["Date"] > latest_date - pd.Timedelta(days=days)]
        area = go.Figure(go.Scatter(x=hist["Date"], y=hist["AQI"], fill="tozeroy",
                                    line=dict(color="#f5a623", width=2)))
        plot(area, 320, title=f"{selected_city} AQI history")
    with right:
        month = city_df[(city_df["Date"].dt.year == latest_date.year) &
                        (city_df["Date"].dt.month == latest_date.month)]
        week = (month["Date"].dt.day + month["Date"].dt.to_period("M").dt.start_time.dt.weekday - 1) // 7
        cal = go.Figure(go.Heatmap(
            x=month["Date"].dt.weekday, y=week, z=month["AQI"], text=month["Date"].dt.day,
            texttemplate="%{text}", xgap=4, ygap=4, zmin=0, zmax=400,
            colorscale=["#2ecc71", "#ffd43b", "#ff922b", "#f0466e"]))
        cal.update_xaxes(tickvals=list(range(7)), ticktext=list("MTWTFSS"), range=[-.5, 6.5])
        cal.update_yaxes(autorange="reversed", visible=False)
        plot(cal, 320, title=f"AQI calendar, {latest_date:%b %Y}")

    ranked = last.sort_values("AQI")
    for col, title, data in zip(st.columns(2), ["5 least polluted", "5 most polluted"],
                                [ranked.head(5), ranked.tail(5).iloc[::-1]]):
        with col:
            bar = go.Figure(go.Bar(x=data["City"], y=data["AQI"],
                                   marker_color=[COLORS[k] for k in data["Category"]]))
            plot(bar, 300, title=f"{title} (latest records)")

    st.markdown("#### All cities")
    st.dataframe(
        ranked.iloc[::-1][["City", "AQI", "Category", "Date"]], hide_index=True, use_container_width=True,
        column_config={"AQI": st.column_config.ProgressColumn("AQI", min_value=0, max_value=500, format="%.0f"),
                       "Date": st.column_config.DateColumn("Last record", format="DD MMM YYYY")})

with tab_live:
    st.markdown("### 🔴 Live AQI (approximate)")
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
