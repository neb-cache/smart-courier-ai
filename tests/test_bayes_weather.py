from modules.bayes_weather import calculate_weather_risk


def test_hujan_returns_high_jam_probability():
    result = calculate_weather_risk("Hujan")

    assert result["jam_probability"] == 0.75
    assert result["risk_level"] == "Tinggi"


def test_cerah_returns_low_jam_probability():
    result = calculate_weather_risk("Cerah")

    assert result["jam_probability"] == 0.25
    assert result["risk_level"] == "Rendah"
