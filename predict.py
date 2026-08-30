import pandas as pd
import joblib


# =========================================================
# 1. AQI CATEGORY FUNCTION
# =========================================================

def get_aqi_category(aqi):
    """
    Convert AQI value into the standard Indian AQI category.
    """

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
# 2. LOAD TRAINED MODELS
# =========================================================

print("\nLoading trained models...")

rf_tomorrow = joblib.load("rf_tomorrow.pkl")

gb_day2 = joblib.load("gb_day2.pkl")

model_info = joblib.load("model_info.pkl")

features = model_info["features"]

cities = model_info["cities"]


# =========================================================
# 3. LOAD DATASET
# =========================================================

print("Loading dataset...")

data = pd.read_csv("city_day.csv")

data["Date"] = pd.to_datetime(data["Date"])

data = data.sort_values(["City", "Date"])


# =========================================================
# 4. DISPLAY AVAILABLE CITIES
# =========================================================

print("\nAvailable cities:")

for city_name in cities:
    print("-", city_name)


# =========================================================
# 5. GET CITY FROM USER
# =========================================================

city_input = input("\nEnter city: ").strip()


# =========================================================
# 6. CASE-INSENSITIVE CITY MATCHING
# =========================================================

city = None

for available_city in cities:

    if available_city.lower() == city_input.lower():

        city = available_city

        break


# =========================================================
# 7. CHECK CITY
# =========================================================

if city is None:

    print("\nCity not found!")

    print("Please enter one of the available cities.")

    exit()


# =========================================================
# 8. GET SELECTED CITY DATA
# =========================================================

city_data = data[
    data["City"] == city
].copy()


# =========================================================
# 9. CREATE AQI LAG FEATURES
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
# 10. CREATE AQI TREND FEATURES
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

city_data["AQI_Change1"] = (
    city_data["AQI"] -
    city_data["AQI_Lag1"]
)

city_data["AQI_Change3"] = (
    city_data["AQI"] -
    city_data["AQI_Lag3"]
)


# =========================================================
# 11. CREATE DATE FEATURES
# =========================================================

city_data["Month"] = (
    city_data["Date"].dt.month
)

city_data["DayOfWeek"] = (
    city_data["Date"].dt.dayofweek
)


# =========================================================
# 12. FIND LATEST USABLE RECORD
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

    print(
        "\nNot enough historical data "
        "for this city."
    )

    exit()


latest = city_data.iloc[-1].copy()


# =========================================================
# 13. HANDLE MISSING POLLUTANT VALUES
# =========================================================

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


for column in pollutants:

    if pd.isna(latest[column]):

        # Try city median
        city_median = city_data[column].median()

        if pd.notna(city_median):

            latest[column] = city_median

        else:

            # Try overall dataset median
            overall_median = data[column].median()

            if pd.notna(overall_median):

                latest[column] = overall_median

            else:

                # Final fallback
                latest[column] = 0


# =========================================================
# 14. CREATE MODEL INPUT
# =========================================================

input_data = pd.DataFrame(
    [latest[features].values],
    columns=features
)


# =========================================================
# 15. MAKE PREDICTIONS
# =========================================================

tomorrow_prediction = (
    rf_tomorrow.predict(input_data)[0]
)

day2_prediction = (
    gb_day2.predict(input_data)[0]
)


# =========================================================
# 16. ROUND PREDICTIONS
# =========================================================

tomorrow_prediction = round(
    tomorrow_prediction,
    2
)

day2_prediction = round(
    day2_prediction,
    2
)


# =========================================================
# 17. GET AQI CATEGORIES
# =========================================================

latest_aqi = round(
    latest["AQI"],
    2
)

latest_category = get_aqi_category(
    latest_aqi
)

tomorrow_category = get_aqi_category(
    tomorrow_prediction
)

day2_category = get_aqi_category(
    day2_prediction
)


# =========================================================
# 18. DISPLAY FINAL FORECAST
# =========================================================

print("\n========================================")

print("             AQI FORECAST")

print("========================================")


print("\nCity:", city)

print(
    "Latest available date:",
    latest["Date"].date()
)


# Today's AQI

print("\n--- CURRENT AQI ---")

print(
    "AQI      :",
    latest_aqi
)

print(
    "Category :",
    latest_category
)


# Tomorrow

print("\n--- TOMORROW ---")

print(
    "AQI      :",
    tomorrow_prediction
)

print(
    "Category :",
    tomorrow_category
)


# Day 2

print("\n--- DAY-2 ---")

print(
    "AQI      :",
    day2_prediction
)

print(
    "Category :",
    day2_category
)


print("\n========================================")