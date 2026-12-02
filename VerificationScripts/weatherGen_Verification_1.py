
import sys
import os
# Get the main project directory
project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Add the project directory to Python's search path
sys.path.insert(0, "../")

import weatherGen as weather

import unittest
from unittest.mock import patch, Mock


class TestWeatherData(unittest.TestCase):

    def setUp(self):
        """Create sample API responses for verification."""

        # Simulated ZIP-code lookup response
        self.geo_response = {
            "results": [
                {
                    "country_code": "US",
                    "postcodes": ["15301"],
                    "latitude": 40.17,
                    "longitude": -80.25
                }
            ]
        }

        # Simulated daily weather response
        self.daily_response = {
            "daily": {
                "time": [
                    "2024-01-01",
                    "2024-01-02"
                ],
                "weather_code": [0, 61],
                "temperature_2m_mean": [5.0, 8.0],
                "wind_speed_10m_mean": [10.0, 15.0]
            }
        }

        # Simulated hourly weather response
        self.hourly_response = {
            "hourly": {
                "time": [
                    "2024-01-01T00:00",
                    "2024-01-01T01:00"
                ],
                "wind_direction_10m": [90, 180]
            }
        }

    def create_response(self, data):
        """Create a simulated HTTP response."""

        response = Mock()
        response.json.return_value = data
        response.raise_for_status.return_value = None

        return response

    # ----------------------------------------
    # VERIFY getWeatherData()
    # ----------------------------------------

    @patch("weatherGen.requests.get")
    def test_get_weather_data(self, mock_get):

        mock_get.side_effect = [
            self.create_response(self.geo_response),
            self.create_response(self.daily_response)
        ]

        result = weather.getWeatherData(
            "15301",
            "2024-01-01",
            "2024-01-02"
        )

        # Verify the returned object is a DataFrame
        self.assertTrue(
            hasattr(result, "columns"),
            "Result should be a DataFrame"
        )

        # Verify the expected columns exist
        expected_columns = [
            "time",
            "weather_code",
            "temperature_2m_mean",
            "wind_speed_10m_mean"
        ]

        self.assertEqual(
            list(result.columns),
            expected_columns
        )

        # Verify the returned weather values
        self.assertEqual(
            result["weather_code"].tolist(),
            [0, 61]
        )

        self.assertEqual(
            result["temperature_2m_mean"].tolist(),
            [5.0, 8.0]
        )

        self.assertEqual(
            result["wind_speed_10m_mean"].tolist(),
            [10.0, 15.0]
        )

        # Verify the API was called twice
        self.assertEqual(mock_get.call_count, 2)

        # Verify the weather request used the correct coordinates
        weather_request = mock_get.call_args_list[1]

        self.assertEqual(
            weather_request.kwargs["params"]["latitude"],
            40.17
        )

        self.assertEqual(
            weather_request.kwargs["params"]["longitude"],
            -80.25
        )

    # ----------------------------------------
    # VERIFY getWeatherData_hourly()
    # ----------------------------------------

    @patch("weatherGen.requests.get")
    def test_get_weather_data_hourly(self, mock_get):

        mock_get.side_effect = [
            self.create_response(self.geo_response),
            self.create_response(self.hourly_response)
        ]

        result = weather.getWeatherData_hourly(
            "15301",
            "2024-01-01",
            "2024-01-02"
        )

        # Verify the returned object is a DataFrame
        self.assertTrue(
            hasattr(result, "columns"),
            "Result should be a DataFrame"
        )

        # Verify the expected columns exist
        expected_columns = [
            "time",
            "wind_direction_10m"
        ]

        self.assertEqual(
            list(result.columns),
            expected_columns
        )

        # Verify the returned wind directions
        self.assertEqual(
            result["wind_direction_10m"].tolist(),
            [90, 180]
        )

        # Verify the API was called twice
        self.assertEqual(mock_get.call_count, 2)

        # Verify the weather request used the correct coordinates
        weather_request = mock_get.call_args_list[1]

        self.assertEqual(
            weather_request.kwargs["params"]["latitude"],
            40.17
        )

        self.assertEqual(
            weather_request.kwargs["params"]["longitude"],
            -80.25
        )

    # ----------------------------------------
    # VERIFY INVALID ZIP CODE
    # ----------------------------------------

    @patch("weatherGen.requests.get")
    def test_invalid_zip_code(self, mock_get):

        # Simulate an API response with no matching ZIP code
        mock_get.return_value = self.create_response({
            "results": []
        })

        with self.assertRaises(ValueError):
            weather.getWeatherData(
                "00000",
                "2024-01-01",
                "2024-01-02"
            )

        # Verify that the function stopped after geocoding
        self.assertEqual(mock_get.call_count, 1)


if __name__ == "__main__":

    suite = unittest.TestLoader().loadTestsFromTestCase(
        TestWeatherData
    )

    total = suite.countTestCases()

    result = unittest.TextTestRunner(
        verbosity=0
    ).run(suite)

    print("\n--------------------------------")
    print("WEATHER DATA VERIFICATION RESULTS")
    print("--------------------------------")

    if result.wasSuccessful():
        print(f"PASSED: All {total} verifications passed.")
    else:
        print(f"FAILED: {len(result.failures) + len(result.errors)} verification(s) failed.")

    for test, error in result.failures + result.errors:
        print(f"FAILED: {test}")
        print(error)
