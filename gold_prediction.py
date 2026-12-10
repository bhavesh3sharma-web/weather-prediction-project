import requests
import re
import yfinance as yf
import pandas as pd
import numpy as np

from bs4 import BeautifulSoup
from sklearn.ensemble import RandomForestRegressor


# ==========================================
# GOLD PRICE ANALYSIS AND PREDICTION SYSTEM
# ==========================================

IBJA_URL = "https://www.ibja.co/"
OUNCE_TO_GRAM = 31.1034768
GST_RATE = 0.03


# ==========================================
# GET INDIA NATIONAL GOLD RATE FROM IBJA
# ==========================================

def get_india_national_rates():

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(
        IBJA_URL,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    page_text = soup.get_text(" ", strip=True)

    date_match = re.search(
        r"Gold Jewellery\s*\((?:AM|PM)\)\s*(\d{2}/\d{2}/\d{4})",
        page_text,
        re.IGNORECASE
    )

    rate_24_match = re.search(
        r"Fine Gold\s*\(999\)\s*:\s*₹?\s*([\d,]+)",
        page_text
    )

    rate_22_match = re.search(
        r"22\s*KT\s*:\s*₹?\s*([\d,]+)",
        page_text
    )

    if not date_match or not rate_24_match or not rate_22_match:
        raise ValueError(
            "IBJA rate data could not be read. "
            "Please try again later."
        )

    rate_date = date_match.group(1)

    rate_24 = float(
        rate_24_match.group(1).replace(",", "")
    )

    rate_22 = float(
        rate_22_match.group(1).replace(",", "")
    )

    # Add 3% GST
    rate_24_gst = rate_24 * (1 + GST_RATE)
    rate_22_gst = rate_22 * (1 + GST_RATE)

    return {
        "Rate Date": rate_date,

        "India 24K (₹ / gram)": round(rate_24_gst, 2),
        "India 22K (₹ / gram)": round(rate_22_gst, 2),

        "India 24K (₹ / 10g)": round(rate_24_gst * 10, 2),
        "India 22K (₹ / 10g)": round(rate_22_gst * 10, 2),

        "24K Before GST (₹ / 10g)": round(rate_24 * 10, 2),
        "22K Before GST (₹ / 10g)": round(rate_22 * 10, 2)
    }


# ==========================================
# GET LAST MARKET PRICE
# ==========================================

def get_last_price(data):

    if data.empty:
        raise ValueError("Market data is unavailable.")

    close = data["Close"]

    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]

    close = pd.to_numeric(
        close,
        errors="coerce"
    ).dropna()

    if close.empty:
        raise ValueError("No valid market price found.")

    return float(close.iloc[-1])


# ==========================================
# GET USD TO INR RATE
# ==========================================

def get_exchange_rate():

    data = yf.download(
        "USDINR=X",
        period="5d",
        interval="1d",
        progress=False
    )

    return get_last_price(data)


# ==========================================
# GET INDIA AND USA GOLD RATES
# ==========================================

def get_current_gold_rates():

    # India: IBJA national rates
    rates = get_india_national_rates()

    # USA: Gold futures estimate
    try:

        gold = yf.download(
            "GC=F",
            period="5d",
            interval="1d",
            progress=False
        )

        price_usd = get_last_price(gold)

        rates["USA 24K ($ / ounce)"] = round(
            price_usd, 2
        )

        rates["USA 22K ($ / ounce)"] = round(
            price_usd * (22 / 24), 2
        )

    except Exception:

        rates["USA 24K ($ / ounce)"] = "Unavailable"
        rates["USA 22K ($ / ounce)"] = "Unavailable"

    return rates


# ==========================================
# GET HISTORICAL GOLD DATA
# ==========================================

def get_gold_history():

    data = yf.download(
        "GC=F",
        period="5y",
        interval="1d",
        progress=False
    )

    if data.empty:
        raise ValueError("Historical gold data unavailable.")

    prices = data["Close"]

    if isinstance(prices, pd.DataFrame):
        prices = prices.iloc[:, 0]

    prices = pd.to_numeric(
        prices,
        errors="coerce"
    ).dropna()

    df = pd.DataFrame(index=prices.index)

    df["GoldPrice"] = prices
    df["PreviousPrice"] = prices
    df["Average7Days"] = prices.rolling(7).mean()
    df["Day"] = np.arange(len(prices))
    df["Target"] = prices.shift(-1)

    df = df.dropna()

    if len(df) < 30:
        raise ValueError("Not enough historical data.")

    return df


# ==========================================
# GOLD PRICE PREDICTION
# ==========================================

def predict_gold_price(country, karat):

    df = get_gold_history()

    X = df[[
        "PreviousPrice",
        "Average7Days",
        "Day"
    ]]

    y = df["Target"]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    latest_data = yf.download(
        "GC=F",
        period="10d",
        interval="1d",
        progress=False
    )

    last_price = get_last_price(latest_data)

    average = float(
        df["GoldPrice"].tail(7).mean()
    )

    next_day = int(df["Day"].iloc[-1] + 1)

    input_data = pd.DataFrame([{
        "PreviousPrice": last_price,
        "Average7Days": average,
        "Day": next_day
    }])

    prediction = float(
        model.predict(input_data)[0]
    )

    if karat == "22K":
        prediction *= (22 / 24)

    if country == "India":

        usd_to_inr = get_exchange_rate()

        final_price = (
            prediction / OUNCE_TO_GRAM
        ) * usd_to_inr * 10

        return round(final_price, 2)

    return round(prediction, 2)