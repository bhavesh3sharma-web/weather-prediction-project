
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn

print("\nChecking Required Libraries...")

print("1. Requests       : Installed Successfully")
print("2. Pandas         : Installed Successfully")
print("3. NumPy          : Installed Successfully")
print("4. Matplotlib     : Installed Successfully")
print("5. Scikit-learn   : Installed Successfully")

print("\nAll Libraries Working Successfully!")

print("\n======================================")
print("       PROJECT READY TO START")
print("======================================")
# =====================================================
# WEATHER DATA ANALYSIS AND PREDICTION SYSTEM
# B.Tech Final Year Project
# =====================================================

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from datetime import date, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# -----------------------------------------------------
# 1. CITY SEARCH
# -----------------------------------------------------

def get_city(city):

    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": city,
        "count": 1,
        "language": "en",
        "format": "json"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    if not data.get("results"):
        raise ValueError("City not found. Try another city.")

    result = data["results"][0]

    return (
        result["name"],
        result["latitude"],
        result["longitude"]
    )


# -----------------------------------------------------
# 2. GET WEATHER DATA
# -----------------------------------------------------

def get_weather(url, params):

    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()

    data = response.json()

    if data.get("error"):
        raise ValueError(data.get("reason", "Weather API error"))

    return data


# -----------------------------------------------------
# 3. CONVERT HOURLY DATA TO DAILY DATA
# -----------------------------------------------------

def convert_to_daily(data):

    hourly = pd.DataFrame(data["hourly"])

    hourly["time"] = pd.to_datetime(hourly["time"])

    hourly = hourly.set_index("time")

    daily = pd.DataFrame()

    daily["temperature"] = (
        hourly["temperature_2m"].resample("D").mean()
    )

    daily["minimum_temperature"] = (
        hourly["temperature_2m"].resample("D").min()
    )

    daily["maximum_temperature"] = (
        hourly["temperature_2m"].resample("D").max()
    )

    daily["humidity"] = (
        hourly["relative_humidity_2m"].resample("D").mean()
    )

    daily["rainfall"] = (
        hourly["precipitation"].resample("D").sum()
    )

    daily["wind_speed"] = (
        hourly["wind_speed_10m"].resample("D").mean()
    )

    return daily


# -----------------------------------------------------
# 4. ADD DATE FEATURES
# -----------------------------------------------------

def add_features(data):

    data = data.copy()

    day = data.index.dayofyear

    data["day_sin"] = np.sin(2 * np.pi * day / 365.25)

    data["day_cos"] = np.cos(2 * np.pi * day / 365.25)

    return data


# -----------------------------------------------------
# 5. MAIN PROGRAM
# -----------------------------------------------------

def main():

    print("\n==========================================")
    print("       WEATHER ANALYSIS AND PREDICTION")
    print("==========================================")

    city = input("\nEnter Indian city name: ").strip()

    if not city:
        print("Please enter a city name.")
        return

    print("\nSearching for city...")

    city_name, latitude, longitude = get_city(city)

    print("Selected City:", city_name)

    # -------------------------------------------------
    # 6. HISTORICAL WEATHER DATA
    # -------------------------------------------------

    end_date = date.today() - timedelta(days=7)

    start_date = end_date - timedelta(days=3 * 365)

    historical_url = (
        "https://archive-api.open-meteo.com/v1/archive"
    )

    historical_params = {

        "latitude": latitude,
        "longitude": longitude,

        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),

        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "wind_speed_10m"
        ),

        "timezone": "auto"
    }

    print("\nDownloading historical weather data...")

    historical_data = get_weather(
        historical_url,
        historical_params
    )

    historical = convert_to_daily(historical_data)

    historical = historical.dropna()

    if len(historical) < 100:
        raise ValueError("Insufficient historical weather data.")

    historical = add_features(historical)

    historical.to_csv("historical_weather_data.csv")

    print("Historical data downloaded successfully!")

    # -------------------------------------------------
    # 7. WEATHER DATA ANALYSIS
    # -------------------------------------------------

    print("\n========== WEATHER DATA ANALYSIS ==========")

    print(
        "Average Temperature:",
        round(historical["temperature"].mean(), 2),
        "°C"
    )

    print(
        "Average Humidity:",
        round(historical["humidity"].mean(), 2),
        "%"
    )

    print(
        "Total Rainfall:",
        round(historical["rainfall"].sum(), 2),
        "mm"
    )

    hottest_day = historical["maximum_temperature"].idxmax()

    print("Hottest Day:", hottest_day.date())

    print(
        "Highest Temperature:",
        round(historical.loc[hottest_day, "maximum_temperature"], 2),
        "°C"
    )

    # -------------------------------------------------
    # 8. MACHINE LEARNING MODEL
    # -------------------------------------------------

    print("\n========== MACHINE LEARNING MODEL ==========")

    features = [
        "temperature",
        "minimum_temperature",
        "humidity",
        "rainfall",
        "wind_speed",
        "day_sin",
        "day_cos"
    ]

    X = historical[features]

    y = historical["maximum_temperature"]

    split = int(len(historical) * 0.80)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        min_samples_leaf=2
    )

    print("Training Machine Learning Model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    error = mean_absolute_error(y_test, predictions)

    print("Model training completed!")

    print("Mean Absolute Error:", round(error, 2), "°C")

    # Train on all historical data

    model.fit(X, y)

    # -------------------------------------------------
    # 9. GET FUTURE WEATHER DATA
    # -------------------------------------------------

    forecast_url = (
        "https://api.open-meteo.com/v1/forecast"
    )

    forecast_params = {

        "latitude": latitude,
        "longitude": longitude,

        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "precipitation,"
            "wind_speed_10m"
        ),

        "forecast_days": 8,
        "timezone": "auto"
    }

    print("\nDownloading upcoming weather data...")

    forecast_data = get_weather(
        forecast_url,
        forecast_params
    )

    forecast = convert_to_daily(forecast_data)

    forecast = add_features(forecast)

    local_today = pd.Timestamp.now(
        tz=forecast_data["timezone"]
    ).date()

    forecast = forecast[
        forecast.index.date > local_today
    ]

    if forecast.empty:
        raise ValueError("Future forecast is unavailable.")

    # -------------------------------------------------
    # 10. PREDICT TEMPERATURE
    # -------------------------------------------------

    print("\n========== WEATHER PREDICTION ==========")

    future_X = forecast[features]

    forecast["predicted_temperature"] = model.predict(
        future_X
    )

    results = forecast[
        [
            "predicted_temperature",
            "rainfall",
            "humidity",
            "wind_speed"
        ]
    ]

    results.to_csv("weather_predictions.csv")

    print("\nWeather Prediction for:", city_name)

    print("------------------------------------------")

    for day, row in results.iterrows():

        print("\nDate:", day.date())

        print(
            "Predicted Maximum Temperature:",
            round(row["predicted_temperature"], 2),
            "°C"
        )

        print(
            "Forecast Rainfall:",
            round(row["rainfall"], 2),
            "mm"
        )

        print(
            "Forecast Humidity:",
            round(row["humidity"], 2),
            "%"
        )

        print(
            "Forecast Wind Speed:",
            round(row["wind_speed"], 2),
            "km/h"
        )

    # -------------------------------------------------
    # 11. HISTORICAL WEATHER GRAPH
    # -------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        historical.index[-30:],
        historical["maximum_temperature"].tail(30),
        marker="o",
        label="Historical Maximum Temperature"
    )

    plt.title("Historical Weather Analysis - " + city_name)

    plt.xlabel("Date")

    plt.ylabel("Temperature (Celsius)")

    plt.xticks(rotation=45)

    plt.legend()

    plt.tight_layout()

    plt.savefig("weather_analysis.png")

    plt.close()

    # -------------------------------------------------
    # 12. FUTURE PREDICTION GRAPH
    # -------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(
        results.index,
        results["predicted_temperature"],
        marker="o",
        label="ML Predicted Temperature"
    )

    plt.title("Future Temperature Prediction - " + city_name)

    plt.xlabel("Date")

    plt.ylabel("Temperature (Celsius)")

    plt.xticks(rotation=45)

    plt.legend()

    plt.tight_layout()

    plt.savefig("weather_prediction.png")

    plt.close()

    # -------------------------------------------------
    # 13. SAVE FINAL RESULTS
    # -------------------------------------------------

    print("\n==========================================")
    print("          PROJECT COMPLETED!")
    print("==========================================")

    print("\nGenerated Files:")

    print("1. historical_weather_data.csv")
    print("2. weather_predictions.csv")
    print("3. weather_analysis.png")
    print("4. weather_prediction.png")

    print("\nThank you for using Weather Prediction System!")


# -----------------------------------------------------
# 14. RUN PROGRAM
# -----------------------------------------------------

if __name__ == "__main_s_":

    try:

        main()

    except requests.exceptions.RequestException as error:

        print("\nInternet or API Error:", error)

    except Exception as error:

        print("\nProgram Error:", error)