# =====================================================
# WEATHER AND GOLD PRICE ANALYSIS & PREDICTION SYSTEM
# B.TECH FINAL YEAR PROJECT
# =====================================================

import streamlit as st
import requests
import pandas as pd

from gold_prediction import get_current_gold_rates, predict_gold_price


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Weather & Gold Prediction System",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Weather & Gold Price Prediction System")

st.write(
    "An integrated system for Weather Forecasting "
    "and Gold Price Analysis using Python and Machine Learning."
)

st.divider()


# =====================================================
# TWO MAIN TABS
# =====================================================

weather_tab, gold_tab = st.tabs(
    ["🌦️ Weather Prediction", "🥇 Gold Price Analysis"]
)


# =====================================================
# WEATHER PREDICTION
# =====================================================

with weather_tab:

    st.header("🌦️ Weather Data Analysis and Prediction")

    st.write("Enter a city name to check its weather.")

    city = st.text_input(
        "Enter City Name",
        "Udaipur",
        key="weather_city"
    )

    if st.button("Get Weather", key="weather_button"):

        try:

            if not city.strip():
                st.warning("Please enter a city name.")

            else:

                with st.spinner("Fetching weather information..."):

                    # CITY SEARCH
                    geo_url = (
                        "https://geocoding-api.open-meteo.com/v1/search"
                    )

                    geo_response = requests.get(
                        geo_url,
                        params={
                            "name": city,
                            "count": 1
                        },
                        timeout=15
                    )

                    geo_response.raise_for_status()
                    geo_data = geo_response.json()

                    if not geo_data.get("results"):

                        st.error(
                            "City not found. Please try another city."
                        )

                    else:

                        place = geo_data["results"][0]

                        latitude = place["latitude"]
                        longitude = place["longitude"]

                        # WEATHER DATA
                        weather_url = (
                            "https://api.open-meteo.com/v1/forecast"
                        )

                        weather_response = requests.get(
                            weather_url,
                            params={
                                "latitude": latitude,
                                "longitude": longitude,
                                "current": (
                                    "temperature_2m,"
                                    "relative_humidity_2m,"
                                    "apparent_temperature,"
                                    "precipitation,"
                                    "wind_speed_10m"
                                ),
                                "daily": (
                                    "temperature_2m_max,"
                                    "temperature_2m_min,"
                                    "precipitation_sum"
                                ),
                                "timezone": "auto",
                                "forecast_days": 7
                            },
                            timeout=15
                        )

                        weather_response.raise_for_status()
                        weather_data = weather_response.json()

                if geo_data.get("results"):

                    current = weather_data["current"]
                    daily = weather_data["daily"]

                    st.success(
                        f"Weather in {place['name']}, "
                        f"{place.get('country', '')}"
                    )

                    # CURRENT WEATHER
                    st.subheader("Current Weather")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Temperature",
                        f"{current['temperature_2m']} °C"
                    )

                    col2.metric(
                        "Humidity",
                        f"{current['relative_humidity_2m']} %"
                    )

                    col3, col4 = st.columns(2)

                    col3.metric(
                        "Wind Speed",
                        f"{current['wind_speed_10m']} km/h"
                    )

                    col4.metric(
                        "Feels Like",
                        f"{current['apparent_temperature']} °C"
                    )

                    st.divider()

                    # 7 DAY FORECAST
                    st.subheader("📊 7-Day Weather Forecast")

                    df = pd.DataFrame({
                        "Date": daily["time"],
                        "Maximum Temperature": (
                            daily["temperature_2m_max"]
                        ),
                        "Minimum Temperature": (
                            daily["temperature_2m_min"]
                        ),
                        "Rainfall": daily["precipitation_sum"]
                    })

                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True
                    )

                    # TEMPERATURE GRAPH
                    st.subheader("🌡️ Temperature Graph")

                    st.line_chart(
                        df.set_index("Date")[[
                            "Maximum Temperature",
                            "Minimum Temperature"
                        ]]
                    )

                    # RAINFALL GRAPH
                    st.subheader("🌧️ Rainfall Graph")

                    st.bar_chart(
                        df.set_index("Date")["Rainfall"]
                    )

                    st.info(
                        "Weather data provided by Open-Meteo. "
                        "Forecasts are estimates and may change."
                    )

        except Exception as e:

            st.error(f"Weather Error: {e}")


# =====================================================
# GOLD PRICE ANALYSIS AND PREDICTION
# =====================================================

with gold_tab:

    st.header("🥇 Gold Price Analysis and Prediction")

    st.write(
        "Live available market data, India National Gold Rates "
        "and USA Gold Rates."
    )

    # =================================================
    # GET LATEST GOLD RATES
    # =================================================

    if st.button("Get Latest Gold Rates", key="gold_rates_button"):

        try:

            with st.spinner("Fetching latest gold rates..."):

                rates = get_current_gold_rates()

            # INDIA GOLD RATES
            st.subheader("🇮🇳 India National Gold Rates")

            st.caption(f"Rate Date: {rates['Rate Date']}")

            st.caption(
                "All India rates below include indicative 3% GST."
            )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "24K Gold - Per 10 Grams",
                    f"₹{rates['India 24K (₹ / 10g)']:,.2f}"
                )

                st.metric(
                    "24K Gold - Per Gram",
                    f"₹{rates['India 24K (₹ / gram)']:,.2f}"
                )

            with col2:

                st.metric(
                    "22K Gold - Per 10 Grams",
                    f"₹{rates['India 22K (₹ / 10g)']:,.2f}"
                )

                st.metric(
                    "22K Gold - Per Gram",
                    f"₹{rates['India 22K (₹ / gram)']:,.2f}"
                )

            st.info(
                "India rates are based on IBJA indicative rates "
                "with 3% GST added. Making charges are not included."
            )

            st.divider()

            # USA GOLD RATES
            st.subheader("🇺🇸 America Gold Market Rates")

            usa_col1, usa_col2 = st.columns(2)

            usa_24 = rates["USA 24K ($ / ounce)"]
            usa_22 = rates["USA 22K ($ / ounce)"]

            with usa_col1:

                if isinstance(usa_24, (int, float)):

                    st.metric(
                        "24K Gold - Per Ounce",
                        f"${usa_24:,.2f}"
                    )

                else:

                    st.metric(
                        "24K Gold - Per Ounce",
                        "Unavailable"
                    )

            with usa_col2:

                if isinstance(usa_22, (int, float)):

                    st.metric(
                        "22K Gold - Per Ounce",
                        f"${usa_22:,.2f}"
                    )

                else:

                    st.metric(
                        "22K Gold - Per Ounce",
                        "Unavailable"
                    )

            st.caption(
                "USA rates are gold futures estimates, "
                "not retail shop prices."
            )

        except Exception as e:

            st.error(f"Gold Rate Error: {e}")


    # =================================================
    # GOLD PRICE PREDICTION
    # =================================================

    st.divider()

    st.subheader("🔮 Gold Price Prediction")

    country = st.selectbox(
        "Select Country",
        ["India", "America"],
        key="gold_country"
    )

    karat = st.selectbox(
        "Select Gold Purity",
        ["22K", "24K"],
        key="gold_purity"
    )

    if st.button("Predict Gold Price", key="gold_predict_button"):

        try:

            with st.spinner("Predicting gold price..."):

                prediction = predict_gold_price(country, karat)

            if country == "India":

                # Add estimated 3% GST
                final_prediction = prediction * 1.03

                st.success(
                    f"Estimated {karat} Gold Price: "
                    f"₹{final_prediction:,.2f} per 10 grams "
                    "(including estimated 3% GST)"
                )

            else:

                st.success(
                    f"Estimated {karat} Gold Price: "
                    f"${prediction:,.2f} per ounce"
                )

            st.info(
                "This is a machine learning estimate, "
                "not a guaranteed future market price."
            )

        except Exception as e:

            st.error(f"Gold Prediction Error: {e}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "B.Tech Final Year Project | "
    "Weather & Gold Price Analysis and Prediction System"
)
