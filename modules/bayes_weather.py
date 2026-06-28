def calculate_weather_risk(weather):
    if weather == "Hujan":
        return {
            "weather": weather,
            "jam_probability": 0.75,
            "risk_level": "Tinggi",
            "recommendation": (
                "Sebaiknya hindari rute dekat obstacle atau area rawan macet."
            ),
        }

    return {
        "weather": weather,
        "jam_probability": 0.25,
        "risk_level": "Rendah",
        "recommendation": "Rute normal masih aman digunakan.",
    }
