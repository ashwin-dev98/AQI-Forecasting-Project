import requests


# =========================================================
# CITY COORDINATES
# =========================================================

CITY_COORDINATES = {

    "Ahmedabad": (23.0225, 72.5714),
    "Aizawl": (23.7271, 92.7176),
    "Amaravati": (16.5062, 80.6480),
    "Amritsar": (31.6340, 74.8723),
    "Bengaluru": (12.9716, 77.5946),
    "Bhopal": (23.2599, 77.4126),
    "Brajrajnagar": (21.8167, 83.9167),
    "Chandigarh": (30.7333, 76.7794),
    "Chennai": (13.0827, 80.2708),
    "Coimbatore": (11.0168, 76.9558),
    "Delhi": (28.6139, 77.2090),
    "Ernakulam": (9.9816, 76.2999),
    "Gurugram": (28.4595, 77.0266),
    "Guwahati": (26.1445, 91.7362),
    "Hyderabad": (17.3850, 78.4867),
    "Jaipur": (26.9124, 75.7873),
    "Jorapokhar": (23.7131, 86.3847),
    "Kochi": (9.9312, 76.2673),
    "Kolkata": (22.5726, 88.3639),
    "Lucknow": (26.8467, 80.9462),
    "Mumbai": (19.0760, 72.8777),
    "Patna": (25.5941, 85.1376),
    "Shillong": (25.5788, 91.8933),
    "Talcher": (20.9500, 85.2333),
    "Thiruvananthapuram": (8.5241, 76.9366),
    "Visakhapatnam": (17.6868, 83.2185)
}


# =========================================================
# OPEN-METEO API
# =========================================================

API_URL = (
    "https://air-quality-api.open-meteo.com/"
    "v1/air-quality"
)


# =========================================================
# GET LIVE AIR QUALITY
# =========================================================

def get_live_air_quality(city):

    """
    Fetch current air-quality information
    for a supported Indian city.

    Returns a dictionary containing:
        - city
        - time
        - latitude
        - longitude
        - PM2.5
        - PM10
        - CO
        - NO2
        - SO2
        - O3
        - US AQI
    """

    # -----------------------------------------------------
    # Check city
    # -----------------------------------------------------

    if city not in CITY_COORDINATES:

        raise ValueError(
            f"City '{city}' is not supported."
        )


    # -----------------------------------------------------
    # Get coordinates
    # -----------------------------------------------------

    latitude, longitude = (
        CITY_COORDINATES[city]
    )


    # -----------------------------------------------------
    # API parameters
    # -----------------------------------------------------

    params = {

        "latitude": latitude,

        "longitude": longitude,

        "current": (
            "pm2_5,"
            "pm10,"
            "carbon_monoxide,"
            "nitrogen_dioxide,"
            "sulphur_dioxide,"
            "ozone,"
            "us_aqi"
        ),

        "timezone": "auto"
    }


    # -----------------------------------------------------
    # Request
    # -----------------------------------------------------

    response = requests.get(
        API_URL,
        params=params,
        timeout=30
    )


    # Raise error for HTTP problems

    response.raise_for_status()


    # -----------------------------------------------------
    # Convert response to JSON
    # -----------------------------------------------------

    result = response.json()


    # -----------------------------------------------------
    # Make sure current data exists
    # -----------------------------------------------------

    if "current" not in result:

        raise ValueError(
            "The API response does not contain "
            "current air-quality data."
        )


    current = result["current"]


    # -----------------------------------------------------
    # Return clean dictionary
    # -----------------------------------------------------

    return {

        "city": city,

        "time": current.get("time"),

        "latitude": latitude,

        "longitude": longitude,

        "pm2_5": current.get("pm2_5"),

        "pm10": current.get("pm10"),

        "co": current.get(
            "carbon_monoxide"
        ),

        "no2": current.get(
            "nitrogen_dioxide"
        ),

        "so2": current.get(
            "sulphur_dioxide"
        ),

        "o3": current.get(
            "ozone"
        ),

        "us_aqi": current.get(
            "us_aqi"
        )
    }


# =========================================================
# COMMAND-LINE TEST
# =========================================================

if __name__ == "__main__":

    print()
    print("=" * 50)
    print("          LIVE AIR QUALITY")
    print("=" * 50)

    print()

    print("Available cities:")

    for city in CITY_COORDINATES:

        print("-", city)

    print()

    city = input(
        "Enter city: "
    ).strip()


    try:

        live_data = get_live_air_quality(
            city
        )


        print()

        print("-" * 50)

        print(
            "City:",
            live_data["city"]
        )

        print(
            "Time:",
            live_data["time"]
        )

        print(
            "Coordinates:",
            live_data["latitude"],
            live_data["longitude"]
        )

        print("-" * 50)

        print()

        print(
            "US AQI:",
            live_data["us_aqi"]
        )

        print()

        print(
            f"PM2.5 : {live_data['pm2_5']} μg/m³"
        )

        print(
            f"PM10  : {live_data['pm10']} μg/m³"
        )

        print(
            f"CO    : {live_data['co']} μg/m³"
        )

        print(
            f"NO₂   : {live_data['no2']} μg/m³"
        )

        print(
            f"SO₂   : {live_data['so2']} μg/m³"
        )

        print(
            f"O₃    : {live_data['o3']} μg/m³"
        )

        print()

        print("=" * 50)
        print("       LIVE DATA FETCH SUCCESSFUL")
        print("=" * 50)


    except requests.exceptions.Timeout:

        print()

        print(
            "ERROR: The Open-Meteo server "
            "did not respond in time."
        )


    except requests.exceptions.ConnectionError:

        print()

        print(
            "ERROR: Could not connect to "
            "Open-Meteo."
        )


    except requests.exceptions.HTTPError as e:

        print()

        print(
            "HTTP ERROR:",
            e
        )


    except Exception as e:

        print()

        print(
            "ERROR:",
            e
        )