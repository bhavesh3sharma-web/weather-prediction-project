import streamlit as st
import requests
import pandas as pd

st.set_page_config(
    page_title="Weather Prediction System",
    page_icon="🌦️",
    layout="centered"
)

st.title("🌦️ Weather Data Analysis and Prediction")
st.write("Enter a city name to check its weather.")

city = st.text_input("Enter City Name", "Udaipur")

if st.button("Get Weather"):
    try:
        geo_url = "https://geocoding-api.open-meteo.com/v1/search"
        geo_data = requests.get(
            geo_url,
            params={"name": city, "count": 1},
            timeout=15
        ).json()

        if "results" not in geo_data:
            st.error("City not found. Please try another city.")
        else:
            place = geo_data["results"][0]
            latitude = place["latitude"]
            longitude = place["longitude"]

            weather_url = "https://api.open-meteo.com/v1/forecast"
            weather_data = requests.get(
                weather_url,
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                    "timezone": "auto"
                },
                timeout=15
            ).json()

            current = weather_data["current"]
            daily = weather_data["daily"]

            st.success(f"Weather in {place['name']}")

            col1, col2 = st.columns(2)
            col1.metric("Temperature", f"{current['temperature_2m']} °C")
            col2.metric("Humidity", f"{current['relative_humidity_2m']} %")

            col3, col4 = st.columns(2)
            col3.metric("Wind Speed", f"{current['wind_speed_10m']} km/h")
            col4.metric("Feels Like", f"{current['apparent_temperature']} °C")

            st.subheader("📊 7-Day Weather Forecast")

            df = pd.DataFrame({
                "Date": daily["time"],
                "Maximum Temperature": daily["temperature_2m_max"],
                "Minimum Temperature": daily["temperature_2m_min"],
                "Rainfall": daily["precipitation_sum"]
            })

            st.dataframe(df, use_container_width=True)

            st.subheader("Temperature Graph")
            st.line_chart(
                df.set_index("Date")[[
                    "Maximum Temperature",
                    "Minimum Temperature"
                ]]
            )

            st.subheader("Rainfall Graph")
            st.bar_chart(df.set_index("Date")["Rainfall"])

    except Exception as e:
        st.error(f"Something went wrong: {e}")