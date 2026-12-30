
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
    page_title="AirVision: India air quality",
    page_icon="🌫️",
    layout="wide"
)

px.defaults.color_discrete_sequence = ["#282A5C", "#E8920C", "#3D7A8C", "#A33B5E"]

# THEME: ice silver, deep indigo, marigold
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Hind:wght@400;500;600&display=swap');
.stApp { background:#EEF1F5; color:#282A5C; font-family:'Hind',sans-serif; }
.stApp p, .stApp label, .stApp button { font-family:'Hind',sans-serif; }
h1,h2,h3,h4 { font-family:'Bricolage Grotesque',sans-serif !important; color:#282A5C !important; letter-spacing:-.01em; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#282A5C; }
[data-testid="stSidebar"] :is(h2,p,label,small) { color:#EEF1F5 !important; }
.block-container { max-width:1200px; padding-top:3rem; }
.stTabs [data-baseweb="tab-list"] { gap:22px; overflow-x:auto; border-bottom:1px solid #C9D0DB; }
.stTabs [aria-selected="true"] p { font-weight:600; color:#282A5C; }
.stTabs [data-baseweb="tab-highlight"] { background:#E8920C; height:3px; }
.hero { border-top:6px solid #282A5C; background:#fff; padding:22px 26px 18px; margin-bottom:18px; }
.hero h1 { font-size:clamp(26px,4vw,40px); margin:0; padding:0; }
.hero .when { color:#5B6080; }
.reading { display:flex; flex-wrap:wrap; align-items:center; gap:8px 36px; margin:6px 0 14px; }
.num { font:800 clamp(72px,12vw,128px)/1 'Bricolage Grotesque',sans-serif; }
.say { flex:1; min-width:220px; font-size:18px; } .say b { display:block; font-size:28px; }
.scale { position:relative; display:flex; height:14px; }
.scale i { display:block; }
.pin { position:absolute; top:-7px; width:4px; height:28px; margin-left:-2px; background:#282A5C; }
.ticks { display:flex; justify-content:space-between; font-size:13px; color:#5B6080; margin-top:8px; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); gap:1px; background:#C9D0DB; }
.grid .card { background:#fff; padding:12px 14px; }
.grid .card div { font:600 28px 'Bricolage Grotesque',sans-serif; }
[data-testid="stMetric"] { background:#fff; border-left:4px solid #E8920C; padding:12px 16px; }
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
st.sidebar.markdown("## AirVision")

cities = sorted(df["City"].unique())

selected_city = st.sidebar.selectbox(
    "Choose your city",
    cities,
    index=cities.index("Delhi") if "Delhi" in cities else 0
)

st.sidebar.divider()
st.sidebar.write("A college project on how India's air changes through the year, and where it may head next.")
st.sidebar.caption("Historical data: Kaggle, Air Quality Data in India. Live data: CPCB via data.gov.in.")

# SELECTED CITY DATA
city_df = df[df["City"] == selected_city].copy()

avg_aqi = city_df["AQI"].mean()
max_aqi = city_df["AQI"].max()
latest_aqi = city_df.sort_values("Date").iloc[-1]["AQI"]
category = aqi_category(latest_aqi)

# HEADER
latest_date = city_df["Date"].max()
COLORS = {"Good":"#3E9B5F","Satisfactory":"#94BE45","Moderate":"#F2C230",
          "Poor":"#E8821E","Very Poor":"#C9415B","Severe":"#7E2B52"}
widths = [10, 10, 20, 20, 20, 20]
bands = "".join(f'<i style="width:{w}%;background:{c}"></i>' for w, c in zip(widths, COLORS.values()))
pin = min(max(latest_aqi / 500 * 100, 0.5), 99.5)
st.markdown(f"""<div class="hero"><h1>The air in {selected_city}</h1>
<div class="when">Last recorded on {latest_date:%d %B %Y}. This is historical data, not a live reading.</div>
<div class="reading"><div class="num">{latest_aqi:.0f}</div>
<div class="say"><b>{category}</b>{ADVICE[category]}</div></div>
<div class="scale">{bands}<span class="pin" style="left:{pin}%"></span></div>
<div class="ticks"><span>0, clean</span><span>500, severe</span></div></div>""", unsafe_allow_html=True)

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

try:
    google_key = st.secrets["GOOGLE_AQI_API_KEY"]
except Exception:
    google_key = None


@st.cache_data(ttl=86400, show_spinner=False)
def geocode_location(place_name):
    """Resolve a typed place name to coordinates using OpenStreetMap Nominatim."""
    response = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": place_name, "format": "jsonv2", "limit": 1},
        headers={"User-Agent": "AirVisionAQICollegeProject/1.0 (location search)"},
        timeout=20
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        return None
    item = results[0]
    return {
        "latitude": float(item["lat"]),
        "longitude": float(item["lon"]),
        "display_name": item.get("display_name", place_name)
    }

@st.cache_data(ttl=1800, show_spinner=False)
def load_google_current(latitude, longitude, api_key):
    """Fetch Google's current hourly air-quality estimate for one coordinate."""
    endpoint = "https://airquality.googleapis.com/v1/currentConditions:lookup"
    response = requests.post(
        endpoint,
        params={"key": api_key},
        json={
            "universalAqi": True,
            "location": {
                "latitude": float(latitude),
                "longitude": float(longitude)
            },
            "extraComputations": [
                "LOCAL_AQI",
                "HEALTH_RECOMMENDATIONS",
                "DOMINANT_POLLUTANT_CONCENTRATION",
                "POLLUTANT_CONCENTRATION"
            ],
            "languageCode": "en"
        },
        headers={"Content-Type": "application/json"},
        timeout=25
    )
    response.raise_for_status()
    return response.json()

# TABS
tab_home, tab_live, tab1, tab2, tab3, tab4 = st.tabs([
    "Overview",
    "Live now",
    "Compare cities",
    "Seasons",
    "Forecast",
    "Records"
])

# COMMON CHART THEME
chart_layout = dict(
    template="plotly_white",
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
    font=dict(color="#282A5C", family="Hind"),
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

    with st.container():
        pts = last[last["City"].isin(COORDS)]
        globe = go.Figure(go.Scattergeo(
            lat=[COORDS[c][0] for c in pts["City"]], lon=[COORDS[c][1] for c in pts["City"]],
            text=[f"{c}: {a:.0f} ({d:%d %b %Y})" for c, a, d in zip(pts["City"], pts["AQI"], pts["Date"])],
            hoverinfo="text",
            marker=dict(size=[18 if c == selected_city else 11 for c in pts["City"]],
                        color=[COLORS[k] for k in pts["Category"]], line=dict(width=1, color="#282A5C"))))
        globe.update_geos(projection_type="orthographic", projection_rotation=dict(lat=22, lon=80),
                          projection_scale=2.2, showcountries=False, showland=True, landcolor="#D5DBE5",
                          showocean=True, oceancolor="#F4F6F9", bgcolor="#ffffff", coastlinecolor="#8A93AD")
        plot(globe, 430, margin=dict(l=0, r=0, t=40, b=0), title="Latest recorded AQI by city (drag to rotate)")

    st.markdown("#### What is in the air right now")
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
                                    line=dict(color="#E8920C", width=2)))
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
    st.markdown("### Live AQI — search any location")
    st.caption(
        "Search a city, town, area or landmark. AirVision finds its coordinates "
        "and requests Google's current hourly air-quality estimate."
    )

    default_place = selected_city + ", India"
    place_query = st.text_input(
        "Search location",
        value=st.session_state.get("aqi_place_query", default_place),
        placeholder="e.g. Chhapra, Bihar, India"
    )
    search_col, refresh_col = st.columns([3, 1])
    with search_col:
        search_location = st.button("Get live AQI", type="primary", key="search_google_location")
    with refresh_col:
        refresh_location = st.button("Refresh", key="refresh_google_location")

    if search_location:
        st.session_state["aqi_place_query"] = place_query
        st.session_state.pop("aqi_location_result", None)
        st.session_state.pop("aqi_location_error", None)
        if place_query.strip():
            try:
                with st.spinner("Finding location..."):
                    found = geocode_location(place_query.strip())
                if found:
                    st.session_state["aqi_location_result"] = found
                else:
                    st.session_state["aqi_location_error"] = "Location not found. Try adding the district, state and country."
            except requests.RequestException as exc:
                st.session_state["aqi_location_error"] = f"Location search failed: {exc}"
        else:
            st.session_state["aqi_location_error"] = "Enter a location first."

    if refresh_location:
        load_google_current.clear()
        if "aqi_location_result" not in st.session_state:
            st.session_state["aqi_place_query"] = default_place
            try:
                found = geocode_location(default_place)
                if found:
                    st.session_state["aqi_location_result"] = found
            except requests.RequestException:
                pass
        st.rerun()

    if st.session_state.get("aqi_location_error"):
        st.warning(st.session_state["aqi_location_error"])

    if not google_key:
        st.info("Add GOOGLE_AQI_API_KEY in Streamlit Cloud → App → Settings → Secrets.")
    else:
        location = st.session_state.get("aqi_location_result")
        if location is None and not st.session_state.get("aqi_place_query"):
            try:
                location = geocode_location(default_place)
                if location:
                    st.session_state["aqi_location_result"] = location
            except requests.RequestException as exc:
                st.warning(f"Could not find the default location: {exc}")
        elif location is None and st.session_state.get("aqi_place_query") == default_place:
            try:
                location = geocode_location(default_place)
                if location:
                    st.session_state["aqi_location_result"] = location
            except requests.RequestException as exc:
                st.warning(f"Could not find the default location: {exc}")

        if location:
            st.caption(f"Selected location: {location['display_name']}")
            try:
                with st.spinner("Fetching current air-quality data from Google..."):
                    google_data = load_google_current(
                        location["latitude"], location["longitude"], google_key
                    )
                indexes = google_data.get("indexes", [])
                pollutants = google_data.get("pollutants", [])
                if indexes:
                    st.markdown("#### Google Air Quality API")
                    metric_cols = st.columns(min(len(indexes), 3))
                    for i, index in enumerate(indexes):
                        with metric_cols[i % len(metric_cols)]:
                            st.metric(
                                index.get("displayName", index.get("code", "AQI")),
                                index.get("aqiDisplay", str(index.get("aqi", "—"))),
                                index.get("category", "")
                            )
                    st.caption(
                        "Google current-conditions estimate · Data timestamp: "
                        + str(google_data.get("dateTime", "not provided"))
                    )
                else:
                    st.info("Google API returned no AQI index for this location.")

                if pollutants:
                    pollutant_rows = []
                    for item in pollutants:
                        concentration = item.get("concentration", {})
                        pollutant_rows.append({
                            "Pollutant": item.get("displayName", item.get("code", "—")),
                            "Concentration": concentration.get("value"),
                            "Unit": concentration.get("units", "")
                        })
                    st.markdown("#### Pollutant concentrations")
                    st.dataframe(pd.DataFrame(pollutant_rows), hide_index=True, use_container_width=True)

                recommendations = google_data.get("healthRecommendations", {})
                if recommendations:
                    st.markdown("#### Health recommendations")
                    for audience, advice in recommendations.items():
                        if advice:
                            st.write(f"**{audience.replace('_', ' ').title()}:** {advice}")
            except requests.HTTPError as exc:
                st.error(
                    f"Google AQI request failed: {exc}. Check that Air Quality API is enabled, "
                    "billing is active, the key is valid, and API restrictions allow this service."
                )
            except requests.RequestException as exc:
                st.error(f"Google AQI service/network error: {exc}")
            except Exception as exc:
                st.error(f"Could not display Google AQI data: {exc}")
        else:
            st.info("Enter a location and press Get live AQI.")

    st.divider()
    st.markdown("### CPCB monitoring-station pollutant data")
    st.caption("This section is separate from Google's location-based AQI estimate.")
    if not key:
        st.info("Add DATA_GOV_API_KEY in Streamlit secrets to see CPCB station pollutant data.")
    else:
        try:
            live = load_live(key)
            state = st.selectbox("State", sorted(live["state"].dropna().unique()))
            part = live[live["state"] == state]
            town = st.selectbox("CPCB monitored city", sorted(part["city"].dropna().unique()))
            part = part[part["city"] == town]
            stations = part.groupby("station")["value"].max()
            st.dataframe(stations.round(1).rename("Pollutant value").reset_index(),
                         hide_index=True, use_container_width=True)
            st.caption(
                f"Source: CPCB via data.gov.in · Last update: {part['last_update'].max()}. "
                "These are station pollutant readings, not a calculated official city AQI."
            )
        except Exception as exc:
            st.warning(f"CPCB station data is unavailable: {exc}")

# TAB 1: CITY COMPARISON
with tab1:
    st.markdown("### Which cities breathe the worst air?")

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
        color_continuous_scale=["#3E9B5F", "#F2C230", "#E8821E", "#C9415B"],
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
    st.markdown("### How the seasons change the air")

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
        color_continuous_scale=["#3E9B5F", "#F2C230", "#E8821E", "#C9415B"],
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
    st.markdown("### The next 7 days")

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

        st.markdown("#### First forecast day")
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
        st.markdown("### How far off is the forecast?")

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
        "Download CSV",
        city_df.to_csv(index=False),
        file_name=f"{selected_city}_aqi.csv",
        mime="text/csv"
    )

# FOOTER
st.divider()
st.caption("AirVision, a college project built with Python, Streamlit, Plotly and Prophet.")
