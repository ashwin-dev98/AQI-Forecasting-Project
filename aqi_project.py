import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================================================
# 1. LOAD DATASET
# =========================================================

print("\nLoading dataset...")

data = pd.read_csv("city_day.csv")

data["Date"] = pd.to_datetime(data["Date"])

data = data.sort_values(["City", "Date"])


# =========================================================
# 2. CREATE AQI LAG FEATURES
# =========================================================

print("Creating AQI lag features...")

data["AQI_Lag1"] = (
    data.groupby("City")["AQI"].shift(1)
)

data["AQI_Lag2"] = (
    data.groupby("City")["AQI"].shift(2)
)

data["AQI_Lag3"] = (
    data.groupby("City")["AQI"].shift(3)
)


# =========================================================
# 3. CREATE AQI TREND FEATURES
# =========================================================

print("Creating AQI trend features...")

data["AQI_Rolling3"] = (
    data.groupby("City")["AQI"]
    .transform(
        lambda x: x.shift(1).rolling(3).mean()
    )
)

data["AQI_Rolling7"] = (
    data.groupby("City")["AQI"]
    .transform(
        lambda x: x.shift(1).rolling(7).mean()
    )
)

data["AQI_Change1"] = (
    data["AQI"] - data["AQI_Lag1"]
)

data["AQI_Change3"] = (
    data["AQI"] - data["AQI_Lag3"]
)


# =========================================================
# 4. CREATE FORECASTING TARGETS
# =========================================================

print("Creating forecasting targets...")

data["AQI_Tomorrow"] = (
    data.groupby("City")["AQI"].shift(-1)
)

data["AQI_Day2"] = (
    data.groupby("City")["AQI"].shift(-2)
)


# =========================================================
# 5. CREATE DATE FEATURES
# =========================================================

print("Creating date features...")

data["Month"] = data["Date"].dt.month

data["DayOfWeek"] = data["Date"].dt.dayofweek


# =========================================================
# 6. DEFINE FEATURES
# =========================================================

features = [
    "AQI",
    "AQI_Lag1",
    "AQI_Lag2",
    "AQI_Lag3",
    "AQI_Rolling3",
    "AQI_Rolling7",
    "AQI_Change1",
    "AQI_Change3",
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
    "Xylene",
    "Month",
    "DayOfWeek"
]


# =========================================================
# 7. PREPARE MODELLING DATA
# =========================================================

print("Preparing modelling dataset...")

model_data = data.dropna(
    subset=[
        "AQI",
        "AQI_Lag1",
        "AQI_Lag2",
        "AQI_Lag3",
        "AQI_Rolling3",
        "AQI_Rolling7",
        "AQI_Tomorrow",
        "AQI_Day2"
    ]
).copy()


# =========================================================
# 8. HANDLE MISSING POLLUTANT VALUES
# =========================================================

print("Handling missing pollutant values...")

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

    # First use the city's median
    model_data[column] = model_data[column].fillna(
        model_data.groupby("City")[column]
        .transform("median")
    )

    # If still missing, use overall median
    model_data[column] = model_data[column].fillna(
        model_data[column].median()
    )


# =========================================================
# 9. FINAL CHECK
# =========================================================

print("\nChecking missing values...")

print(
    model_data[
        features +
        ["AQI_Tomorrow", "AQI_Day2"]
    ].isna().sum()
)


# =========================================================
# 10. SORT CHRONOLOGICALLY
# =========================================================

model_data = model_data.sort_values("Date")


# =========================================================
# 11. TRAIN / TEST SPLIT
# =========================================================

print("\nCreating train/test split...")

split_index = int(len(model_data) * 0.80)

train_data = model_data.iloc[:split_index]

test_data = model_data.iloc[split_index:]


X_train = train_data[features]

X_test = test_data[features]

y_train_tomorrow = train_data["AQI_Tomorrow"]

y_test_tomorrow = test_data["AQI_Tomorrow"]

y_train_day2 = train_data["AQI_Day2"]

y_test_day2 = test_data["AQI_Day2"]


# =========================================================
# 12. TRAIN RANDOM FOREST
# =========================================================

print("\nTraining Random Forest for Tomorrow AQI...")

rf_tomorrow = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)

rf_tomorrow.fit(
    X_train,
    y_train_tomorrow
)


# =========================================================
# 13. TRAIN GRADIENT BOOSTING
# =========================================================

print("Training Gradient Boosting for Day-2 AQI...")

gb_day2 = GradientBoostingRegressor(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

gb_day2.fit(
    X_train,
    y_train_day2
)


# =========================================================
# 14. MAKE TEST PREDICTIONS
# =========================================================

print("\nEvaluating models...")

rf_prediction = rf_tomorrow.predict(X_test)

gb_prediction = gb_day2.predict(X_test)


# =========================================================
# 15. RANDOM FOREST METRICS
# =========================================================

rf_mae = mean_absolute_error(
    y_test_tomorrow,
    rf_prediction
)

rf_rmse = mean_squared_error(
    y_test_tomorrow,
    rf_prediction
) ** 0.5

rf_r2 = r2_score(
    y_test_tomorrow,
    rf_prediction
)


# =========================================================
# 16. GRADIENT BOOSTING METRICS
# =========================================================

gb_mae = mean_absolute_error(
    y_test_day2,
    gb_prediction
)

gb_rmse = mean_squared_error(
    y_test_day2,
    gb_prediction
) ** 0.5

gb_r2 = r2_score(
    y_test_day2,
    gb_prediction
)


# =========================================================
# 17. SAVE RANDOM FOREST MODEL
# =========================================================

print("\nSaving Random Forest model...")

joblib.dump(
    rf_tomorrow,
    "rf_tomorrow.pkl"
)


# =========================================================
# 18. SAVE GRADIENT BOOSTING MODEL
# =========================================================

print("Saving Gradient Boosting model...")

joblib.dump(
    gb_day2,
    "gb_day2.pkl"
)


# =========================================================
# 19. SAVE MODEL INFORMATION
# =========================================================

print("Saving model information...")

model_info = {
    "features": features,
    "pollutants": pollutants,
    "cities": sorted(
        model_data["City"].unique().tolist()
    )
}

joblib.dump(
    model_info,
    "model_info.pkl"
)


# =========================================================
# 20. FINAL RESULTS
# =========================================================

print("\n==========================================")
print("       FINAL MODEL RESULTS")
print("==========================================")

print(
    "\nTraining rows:",
    len(train_data)
)

print(
    "Testing rows :",
    len(test_data)
)


print("\n--- TOMORROW AQI ---")

print("Model : Random Forest")

print(
    "MAE   :",
    round(rf_mae, 2)
)

print(
    "RMSE  :",
    round(rf_rmse, 2)
)

print(
    "R²    :",
    round(rf_r2, 3)
)


print("\n--- DAY-2 AQI ---")

print("Model : Gradient Boosting")

print(
    "MAE   :",
    round(gb_mae, 2)
)

print(
    "RMSE  :",
    round(gb_rmse, 2)
)

print(
    "R²    :",
    round(gb_r2, 3)
)


print("\n==========================================")
print("Models saved successfully!")
print("==========================================")

print("\nCreated files:")

print("1. rf_tomorrow.pkl")
print("2. gb_day2.pkl")
print("3. model_info.pkl")