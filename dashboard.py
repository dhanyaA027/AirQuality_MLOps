import streamlit as st
import pandas as pd
import psycopg2


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PM2.5 Air Quality Dashboard",
    page_icon="🌍",
    layout="wide"
)


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():
    return psycopg2.connect(
        host="localhost",
        port="5432",
        database="air_quality_mlops",
        user="postgres",
        password="dhanya@2005"
    )


# ============================================================
# LOAD MEASUREMENT DATA
# ============================================================

@st.cache_data
def load_measurements():

    conn = get_connection()

    query = """
        SELECT
            location_id,
            sensor_id,
            parameter,
            value,
            timestamp_utc,
            latitude,
            longitude
        FROM pm25_measurements
        ORDER BY timestamp_utc;
    """

    df = pd.read_sql(query, conn)

    conn.close()

    return df


# ============================================================
# LOAD LOCATION SUMMARY
# ============================================================

@st.cache_data
def load_location_summary():

    conn = get_connection()

    query = """
        SELECT
            location_id,
            measurement_count,
            avg_pm25,
            max_pm25,
            min_pm25
        FROM pm25_location_summary
        ORDER BY avg_pm25 DESC;
    """

    df = pd.read_sql(query, conn)

    conn.close()

    return df


# ============================================================
# DASHBOARD TITLE
# ============================================================

st.title("🌍 PM2.5 Air Quality Dashboard")

st.write(
    "Interactive dashboard for analyzing PM2.5 air-quality "
    "measurements stored in PostgreSQL."
)


# ============================================================
# LOAD DATA
# ============================================================

try:

    measurements = load_measurements()
    summary = load_location_summary()

except Exception as error:

    st.error("❌ Unable to connect to PostgreSQL.")

    st.write(
        "Please check that PostgreSQL is running and that "
        "the database password in dashboard.py is correct."
    )

    st.code(str(error))

    st.stop()


# ============================================================
# BASIC DATA CHECK
# ============================================================

if measurements.empty:

    st.warning("No measurement data found in PostgreSQL.")

    st.stop()


# ============================================================
# KEY METRICS
# ============================================================

total_measurements = len(measurements)

average_pm25 = measurements["value"].mean()

maximum_pm25 = measurements["value"].max()

number_of_locations = measurements["location_id"].nunique()


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Total Measurements",
        f"{total_measurements:,}"
    )


with col2:

    st.metric(
        "Average PM2.5",
        f"{average_pm25:.2f}"
    )


with col3:

    st.metric(
        "Maximum PM2.5",
        f"{maximum_pm25:.2f}"
    )


with col4:

    st.metric(
        "Locations",
        f"{number_of_locations:,}"
    )


st.divider()


# ============================================================
# PM2.5 DISTRIBUTION
# ============================================================

st.subheader("📈 PM2.5 Value Distribution")


histogram_data = pd.cut(
    measurements["value"],
    bins=10
).value_counts().sort_index()


histogram_data.index = histogram_data.index.astype(str)


st.bar_chart(histogram_data)


# ============================================================
# TOP LOCATIONS
# ============================================================

st.subheader("📍 Top Locations by Average PM2.5")


top_locations = summary.head(10).copy()


st.dataframe(
    top_locations,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# TOP LOCATIONS CHART
# ============================================================

st.subheader("📊 Average PM2.5 by Location")


chart_data = top_locations[
    ["location_id", "avg_pm25"]
].copy()


chart_data = chart_data.set_index("location_id")


st.bar_chart(chart_data)


# ============================================================
# RECENT MEASUREMENTS
# ============================================================

st.subheader("🔎 Recent PM2.5 Measurements")


recent_data = measurements.sort_values(
    "timestamp_utc",
    ascending=False
).head(20)


st.dataframe(
    recent_data,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# FOOTER
# ============================================================

st.divider()


st.caption(
    "Data Source: OpenAQ | "
    "Processing: Python & Pandas | "
    "Database: PostgreSQL | "
    "Dashboard: Streamlit"
)