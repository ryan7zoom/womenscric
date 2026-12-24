"""Tests for Open-Meteo weather classification regimes."""

from wcm.enrichment.weather import classify_weather


def test_weather_regimes() -> None:
    sunny = classify_weather("MCG", 24.0, 20.0, 45.0, 5.0, is_day_night_or_night=False)
    assert sunny.regime == "sunny_dry"
    assert sunny.overall_mult == 1.00
    assert sunny.powerplay_mult == 1.00
    assert not sunny.rain_delay_warning

    overcast = classify_weather("Bristol", 16.0, 85.0, 78.0, 15.0, is_day_night_or_night=True)
    assert overcast.regime == "overcast_humid"
    assert 0.94 <= overcast.powerplay_mult <= 0.96
    assert overcast.dew_flag is True

    wet = classify_weather("Taunton", 14.0, 95.0, 90.0, 75.0, is_day_night_or_night=False)
    assert wet.regime == "wet_damp"
    assert 0.90 <= wet.overall_mult <= 0.94
    assert wet.rain_delay_warning is True
