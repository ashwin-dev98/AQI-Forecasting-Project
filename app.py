import streamlit as st
import pandas as pd
import joblib
import gzip

from live_aqi import get_live_air_quality


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AQI Forecast Dashboard",
    page_icon="🌫️",
    layout="wide"
)


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    # Load compressed Random Forest model
    with gzip.open(
        "rf_tomorrow_compressed.pkl",
        "rb"
    ) as f:

        rf_tomorrow = joblib.load(f)


    # Load Gradient Boosting model
    gb_day2 = joblib.load(
        "gb_day2.pkl"
    )


    # Load model information
    model_info = joblib.load(
        "model_info.pkl"
    )


    return (
        rf_tomorrow,
        gb_day2,
        model_info
    )


# =========================================================
# LOAD DATASET
# =========================================================

@st.cache_data
def load_data():

    data = pd.read_csv(
        "city_day.csv"
    )

    data["Date"] = pd.to_datetime(
        data["Date"]
    )

    data = data.sort_values(
        ["City", "Date"]
    )

    return data


# =========================================================
# LOAD EVERYTHING
# =========================================================

rf_tomorrow, gb_day2, model_info = (
    load_models()
)

data = load_data()

features = model_info["features"]

cities = model_info["cities"]


# =========================================================
# AQI CATEGORY
# =========================================================

def get_aqi_category(aqi):

    if aqi <= 50:
        return "Good"

    elif aqi <= 100:
        return "Satisfactory"

    elif aqi <= 200:
        return "Moderate"

    elif aqi <= 300:
        return "Poor"

    elif aqi <= 400:
        return "Very Poor"

    else:
        return "Severe"


# =========================================================
# AQI ICON
# =========================================================

def get_aqi_icon(aqi):

    if aqi <= 50:
        return "🟢"

    elif aqi <= 100:
        return "🟡"

    elif aqi <= 200:
        return "🟠"

    elif aqi <= 300:
        return "🔴"

    elif aqi <= 400:
        return "🟣"

    else:
        return "⚫"


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header(
        "🌫️ AQI Forecast"
    )

    st.write(
        "Machine-learning based "
        "air-quality forecasting system."
    )

    st.divider()


    city = st.selectbox(
        "Select City",
        cities
    )


    predict_button = st.button(
        "🔮 Predict AQI",
        use_container_width=True
    )


    st.divider()


    st.caption(
        "Forecast Models"
    )

    st.write(
        "Tomorrow: Random Forest"
    )

    st.write(
        "Day 2: Gradient Boosting"
    )


    st.divider()


    st.caption(
        "Historical Dataset"
    )

    st.write(
        "2015 – 2020"
    )


# =========================================================
# PAGE HEADER
# =========================================================

st.title(
    "🌫️ Air Quality Forecast"
)

st.markdown(
    f"### Forecast for **{city}**"
)

st.write(
    "Current air-quality information combined "
    "with machine-learning forecasts."
)


# =========================================================
# LIVE AIR QUALITY
# =========================================================

st.divider()

st.subheader(
    "🌐 Live Air Quality"
)


try:

    live_data = get_live_air_quality(
        city
    )

    live_available = True

except Exception:

    live_data = None

    live_available = False


# =========================================================
# DISPLAY LIVE DATA
# =========================================================

if live_available:

    st.caption(
        "Source: Open-Meteo / CAMS "
        "atmospheric-composition data"
    )

    st.caption(
        f"Last updated: "
        f"{live_data['time']}"
    )


    # -----------------------------------------------------
    # AQI / PM2.5 / PM10
    # -----------------------------------------------------

    live1, live2, live3 = st.columns(3)


    with live1:

        if live_data["us_aqi"] is not None:

            st.metric(
                "US AQI",
                round(
                    live_data["us_aqi"],
                    1
                )
            )

        else:

            st.metric(
                "US AQI",
                "N/A"
            )


    with live2:

        if live_data["pm2_5"] is not None:

            st.metric(
                "PM2.5",
                f"{live_data['pm2_5']:.1f} μg/m³"
            )

        else:

            st.metric(
                "PM2.5",
                "N/A"
            )


    with live3:

        if live_data["pm10"] is not None:

            st.metric(
                "PM10",
                f"{live_data['pm10']:.1f} μg/m³"
            )

        else:

            st.metric(
                "PM10",
                "N/A"
            )


    # -----------------------------------------------------
    # OTHER POLLUTANTS
    # -----------------------------------------------------

    live4, live5, live6 = st.columns(3)


    with live4:

        if live_data["no2"] is not None:

            st.metric(
                "NO₂",
                f"{live_data['no2']:.1f} μg/m³"
            )

        else:

            st.metric(
                "NO₂",
                "N/A"
            )


    with live5:

        if live_data["so2"] is not None:

            st.metric(
                "SO₂",
                f"{live_data['so2']:.1f} μg/m³"
            )

        else:

            st.metric(
                "SO₂",
                "N/A"
            )


    with live6:

        if live_data["o3"] is not None:

            st.metric(
                "O₃",
                f"{live_data['o3']:.1f} μg/m³"
            )

        else:

            st.metric(
                "O₃",
                "N/A"
            )


    st.caption(
        "The US AQI shown above follows the "
        "US EPA-based AQI calculation provided "
        "by Open-Meteo."
    )


else:

    st.warning(
        "Live air-quality data is currently "
        "unavailable. The historical ML forecast "
        "can still be generated."
    )


# =========================================================
# HISTORICAL DATA FOR SELECTED CITY
# =========================================================

city_data = data[
    data["City"] == city
].copy()


# =========================================================
# AQI LAG FEATURES
# =========================================================

city_data["AQI_Lag1"] = (
    city_data["AQI"].shift(1)
)

city_data["AQI_Lag2"] = (
    city_data["AQI"].shift(2)
)

city_data["AQI_Lag3"] = (
    city_data["AQI"].shift(3)
)


# =========================================================
# ROLLING FEATURES
# =========================================================

city_data["AQI_Rolling3"] = (
    city_data["AQI"]
    .shift(1)
    .rolling(3)
    .mean()
)

city_data["AQI_Rolling7"] = (
    city_data["AQI"]
    .shift(1)
    .rolling(7)
    .mean()
)


# =========================================================
# AQI CHANGE FEATURES
# =========================================================

city_data["AQI_Change1"] = (
    city_data["AQI"] -
    city_data["AQI_Lag1"]
)

city_data["AQI_Change3"] = (
    city_data["AQI"] -
    city_data["AQI_Lag3"]
)


# =========================================================
# DATE FEATURES
# =========================================================

city_data["Month"] = (
    city_data["Date"].dt.month
)

city_data["DayOfWeek"] = (
    city_data["Date"].dt.dayofweek
)


# =========================================================
# REMOVE INVALID ROWS
# =========================================================

city_data = city_data.dropna(
    subset=[
        "AQI",
        "AQI_Lag1",
        "AQI_Lag2",
        "AQI_Lag3",
        "AQI_Rolling3",
        "AQI_Rolling7"
    ]
)


if len(city_data) == 0:

    st.error(
        "Not enough historical data "
        "for this city."
    )

    st.stop()


# =========================================================
# LATEST HISTORICAL RECORD
# =========================================================

latest = city_data.iloc[-1].copy()


current_aqi = round(
    latest["AQI"],
    2
)


# =========================================================
# LATEST HISTORICAL AQI
# =========================================================

st.divider()

st.subheader(
    "📚 Latest Historical AQI"
)


current1, current2, current3 = (
    st.columns(3)
)


with current1:

    st.metric(
        "AQI",
        current_aqi
    )


with current2:

    st.metric(
        "Status",
        f"{get_aqi_icon(current_aqi)} "
        f"{get_aqi_category(current_aqi)}"
    )


with current3:

    st.metric(
        "Latest Dataset Date",
        str(
            latest["Date"].date()
        )
    )


# =========================================================
# ML PREDICTION
# =========================================================

if predict_button:

    # -----------------------------------------------------
    # Required pollutants
    # -----------------------------------------------------

    pollutants = [

        "PM2.5",
        "PM10",
        "NO",
        "NO2",
        "NOx",
        "NH3",
        "CO",
        "SO2",
        "O3",
        "Benzene",
        "Toluene",
        "Xylene"

    ]


    # -----------------------------------------------------
    # Copy latest row
    # -----------------------------------------------------

    model_input = latest.copy()


    # -----------------------------------------------------
    # Handle missing pollutant values
    # -----------------------------------------------------

    for column in pollutants:

        if pd.isna(
            model_input[column]
        ):

            city_median = (
                city_data[column].median()
            )


            if pd.notna(
                city_median
            ):

                model_input[column] = (
                    city_median
                )


            else:

                overall_median = (
                    data[column].median()
                )


                if pd.notna(
                    overall_median
                ):

                    model_input[column] = (
                        overall_median
                    )

                else:

                    model_input[column] = 0


    # -----------------------------------------------------
    # Create model input
    # -----------------------------------------------------

    input_data = pd.DataFrame(
        [
            model_input[
                features
            ].values
        ],
        columns=features
    )


    # -----------------------------------------------------
    # Predictions
    # -----------------------------------------------------

    tomorrow_prediction = round(
        rf_tomorrow.predict(
            input_data
        )[0],
        2
    )


    day2_prediction = round(
        gb_day2.predict(
            input_data
        )[0],
        2
    )


    # =====================================================
    # FORECAST DATES
    # =====================================================

    latest_date = latest["Date"]


    tomorrow_date = (
        latest_date +
        pd.Timedelta(days=1)
    )


    day2_date = (
        latest_date +
        pd.Timedelta(days=2)
    )


    # =====================================================
    # FORECAST DISPLAY
    # =====================================================

    st.divider()

    st.subheader(
        "🤖 Machine Learning Forecast"
    )


    forecast1, forecast2 = (
        st.columns(2)
    )


    # -----------------------------------------------------
    # Tomorrow
    # -----------------------------------------------------

    with forecast1:

        st.markdown(
            f"### 📅 {tomorrow_date.date()}"
        )

        st.metric(
            "Tomorrow AQI",
            tomorrow_prediction
        )

        st.write(
            f"{get_aqi_icon(tomorrow_prediction)} "
            f"**{get_aqi_category(tomorrow_prediction)}**"
        )


        change = (
            tomorrow_prediction -
            current_aqi
        )


        if change > 0:

            st.warning(
                f"↑ Expected increase of "
                f"{abs(change):.2f} AQI points."
            )

        elif change < 0:

            st.success(
                f"↓ Expected decrease of "
                f"{abs(change):.2f} AQI points."
            )

        else:

            st.info(
                "Expected to remain approximately "
                "the same."
            )


    # -----------------------------------------------------
    # Day 2
    # -----------------------------------------------------

    with forecast2:

        st.markdown(
            f"### 📅 {day2_date.date()}"
        )

        st.metric(
            "Day-2 AQI",
            day2_prediction
        )

        st.write(
            f"{get_aqi_icon(day2_prediction)} "
            f"**{get_aqi_category(day2_prediction)}**"
        )


        change = (
            day2_prediction -
            current_aqi
        )


        if change > 0:

            st.warning(
                f"↑ Expected increase of "
                f"{abs(change):.2f} AQI points."
            )

        elif change < 0:

            st.success(
                f"↓ Expected decrease of "
                f"{abs(change):.2f} AQI points."
            )

        else:

            st.info(
                "Expected to remain approximately "
                "the same."
            )


    # =====================================================
    # 3-DAY FORECAST CHART
    # =====================================================

    st.divider()

    st.subheader(
        "📈 3-Day AQI Forecast"
    )


    forecast_chart = pd.DataFrame({

        "Date": [

            latest_date,
            tomorrow_date,
            day2_date

        ],

        "AQI": [

            current_aqi,
            tomorrow_prediction,
            day2_prediction

        ]

    })


    forecast_chart = (
        forecast_chart
        .set_index("Date")
    )


    st.line_chart(
        forecast_chart,
        y="AQI",
        use_container_width=True
    )


    # =====================================================
    # HISTORICAL POLLUTANT TABLE
    # =====================================================

    st.divider()

    st.subheader(
        "🧪 Latest Historical Pollutant Measurements"
    )


    pollutant_display = pd.DataFrame({

        "Pollutant": pollutants,

        "Value": [

            latest[column]
            for column in pollutants

        ]

    })


    pollutant_display["Value"] = (
        pollutant_display["Value"]
        .round(2)
    )


    st.dataframe(
        pollutant_display,
        use_container_width=True,
        hide_index=True
    )


    # =====================================================
    # HISTORICAL AQI
    # =====================================================

    st.divider()

    st.subheader(
        "📉 Recent AQI History"
    )


    history = city_data[
        ["Date", "AQI"]
    ].tail(60).copy()


    history = history.set_index(
        "Date"
    )


    st.line_chart(
        history,
        y="AQI",
        use_container_width=True
    )


else:

    st.info(
        "Select a city and click "
        "**🔮 Predict AQI** to generate "
        "the machine-learning forecast."
    )


# =========================================================
# MODEL PERFORMANCE
# =========================================================

st.divider()

st.subheader(
    "📊 Model Performance"
)


st.write(
    "Performance measured on the held-out "
    "test dataset."
)


performance = pd.DataFrame({

    "Forecast": [

        "Tomorrow AQI",
        "Day-2 AQI"

    ],

    "Model": [

        "Random Forest",
        "Gradient Boosting"

    ],

    "MAE": [

        17.64,
        28.31

    ],

    "RMSE": [

        33.06,
        52.48

    ],

    "R²": [

        0.858,
        0.648

    ]

})


st.dataframe(
    performance,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# METRIC EXPLANATION
# =========================================================

with st.expander(
    "ℹ️ What do these metrics mean?"
):

    st.markdown(
        """
**MAE — Mean Absolute Error**

Average absolute difference between
predicted and actual AQI.

Lower is better.

---

**RMSE — Root Mean Squared Error**

Measures prediction error while giving
larger errors more weight.

Lower is better.

---

**R² — R-squared**

Measures how much of the variation in
AQI is explained by the model.

Higher is better.

Our Random Forest has an R² of 0.858,
meaning it explains approximately 85.8%
of the variation in the held-out test data.
"""
    )


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

st.divider()

st.subheader(
    "🔍 Model Feature Importance"
)


st.write(
    "These values show which features the "
    "tree-based models relied on most."
)


# ---------------------------------------------------------
# Random Forest
# ---------------------------------------------------------

rf_importance = pd.DataFrame({

    "Feature": features,

    "Importance":
        rf_tomorrow.feature_importances_

})


rf_importance = (
    rf_importance
    .sort_values(
        "Importance",
        ascending=False
    )
    .head(10)
)


st.markdown(
    "### Tomorrow AQI — Random Forest"
)


st.bar_chart(
    rf_importance.set_index(
        "Feature"
    ),
    y="Importance",
    use_container_width=True
)


# ---------------------------------------------------------
# Gradient Boosting
# ---------------------------------------------------------

gb_importance = pd.DataFrame({

    "Feature": features,

    "Importance":
        gb_day2.feature_importances_

})


gb_importance = (
    gb_importance
    .sort_values(
        "Importance",
        ascending=False
    )
    .head(10)
)


st.markdown(
    "### Day-2 AQI — Gradient Boosting"
)


st.bar_chart(
    gb_importance.set_index(
        "Feature"
    ),
    y="Importance",
    use_container_width=True
)


# =========================================================
# ALL FEATURES
# =========================================================

with st.expander(
    "📋 View all model features"
):

    feature_table = pd.DataFrame({

        "Feature": features

    })


    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# AQI CLASSIFICATION
# =========================================================

st.divider()

st.subheader(
    "📋 AQI Classification"
)


aqi_scale = pd.DataFrame({

    "AQI Range": [

        "0 – 50",
        "51 – 100",
        "101 – 200",
        "201 – 300",
        "301 – 400",
        "401+"

    ],

    "Category": [

        "Good",
        "Satisfactory",
        "Moderate",
        "Poor",
        "Very Poor",
        "Severe"

    ]

})


st.dataframe(
    aqi_scale,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AQI Forecasting Project | "
    "Historical ML data: 2015–2020 | "
    "Live air-quality source: Open-Meteo/CAMS | "
    "Models: Random Forest + Gradient Boosting"
)

"Ashwin M A"