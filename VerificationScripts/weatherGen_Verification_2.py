
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


# --------------------------------
# IMPORT PROJECT MODULE
# --------------------------------

project_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

sys.path.insert(0, "../")

import weatherGen as weather


# --------------------------------
# SAMPLE WEATHER DATA
# --------------------------------

def create_daily_weather_data():

    dates = pd.date_range(
        start="2024-01-01",
        periods=12,
        freq="D"
    )

    return pd.DataFrame({
        "time": dates.strftime("%Y-%m-%d"),

        # Different valid WMO weather codes
        "weather_code": [
            0, 1, 2, 3, 45, 48,
            51, 61, 71, 80, 95, 96
        ],

        # Temperatures covering a broad range
        "temperature_2m_mean": [
            -25, -15, -5, 0, 5, 10,
            15, 20, 25, 30, 35, 40
        ],

        # Wind speeds covering a broad range
        "wind_speed_10m_mean": [
            0, 2, 7, 15, 25, 35,
            50, 70, 100, 120, 140, 160
        ]
    })


def create_hourly_weather_data():

    dates = pd.date_range(
        start="2024-01-01",
        periods=12,
        freq="h"
    )

    return pd.DataFrame({
        "time": dates.strftime("%Y-%m-%dT%H:%M"),
        "wind_direction_10m": [
            0, 45, 90, 135, 180, 225,
            270, 315, 0, 90, 180, 270
        ]
    })


# --------------------------------
# VERIFICATION TESTS
# --------------------------------

class TestMarkovChains(unittest.TestCase):

    def setUp(self):

        self.daily_data = create_daily_weather_data()
        self.hourly_data = create_hourly_weather_data()

        # Create a temporary folder for CSV output
        self.temp_directory = tempfile.TemporaryDirectory()

        self.original_directory = os.getcwd()
        os.chdir(self.temp_directory.name)

        os.makedirs("markov_chains", exist_ok=True)

    def tearDown(self):

        os.chdir(self.original_directory)
        self.temp_directory.cleanup()

    def verify_transition_matrix(self, filename):

        # Confirm that the CSV file was created
        self.assertTrue(
            os.path.exists(filename),
            f"Missing output file: {filename}"
        )

        # Read the generated transition matrix
        matrix = pd.read_csv(filename, index_col=0)

        # Confirm the matrix is not empty
        self.assertGreater(
            matrix.shape[0],
            0,
            "Transition matrix has no rows."
        )

        self.assertGreater(
            matrix.shape[1],
            0,
            "Transition matrix has no columns."
        )

        # Confirm all matrix values are numeric
        matrix = matrix.apply(pd.to_numeric, errors="raise")

        values = matrix.to_numpy(dtype=float)

        # Confirm all probabilities are valid numbers
        self.assertTrue(
            np.isfinite(values).all(),
            "Matrix contains invalid numeric values."
        )

        # Confirm probabilities are between 0 and 1
        self.assertTrue(
            ((values >= -1e-9) & (values <= 1 + 1e-9)).all(),
            "Matrix contains probabilities outside 0 to 1."
        )

        # Check that populated rows add up to approximately 1
        row_totals = matrix.sum(axis=1)

        populated_rows = row_totals[row_totals > 0]

        self.assertTrue(
            np.allclose(populated_rows, 1.0, atol=0.001),
            "Populated transition rows do not add up to 1."
        )

    @patch.object(weather, "getWeatherData")
    def test_weather_markov_chain(self, mock_data):

        mock_data.return_value = self.daily_data.copy()

        weather.genMKChain_Weather(
            "15301",
            "2024-01-01",
            "2024-01-12"
        )

        self.verify_transition_matrix(
            "markov_chains/markov_chain_weather.csv"
        )

        mock_data.assert_called_once()

    @patch.object(weather, "getWeatherData")
    def test_wind_markov_chain(self, mock_data):

        mock_data.return_value = self.daily_data.copy()

        weather.genMKChain_Wind(
            "15301",
            "2024-01-01",
            "2024-01-12"
        )

        self.verify_transition_matrix(
            "markov_chains/markov_chain_wind.csv"
        )

        mock_data.assert_called_once()

    @patch.object(weather, "getWeatherData_hourly")
    def test_wind_direction_markov_chain(self, mock_data):

        mock_data.return_value = self.hourly_data.copy()

        weather.genMKChain_WindDir(
            "15301",
            "2024-01-01",
            "2024-01-12"
        )

        self.verify_transition_matrix(
            "markov_chains/markov_chain_windDir.csv"
        )

        mock_data.assert_called_once()

    @patch.object(weather, "getWeatherData")
    def test_temperature_markov_chain(self, mock_data):

        mock_data.return_value = self.daily_data.copy()

        weather.genMKChain_Temp(
            "15301",
            "2024-01-01",
            "2024-01-12"
        )

        self.verify_transition_matrix(
            "markov_chains/markov_chain_temp.csv"
        )

        mock_data.assert_called_once()


# --------------------------------
# RUN VERIFICATIONS
# --------------------------------

if __name__ == "__main__":

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestMarkovChains
    )

    result = unittest.TextTestRunner(verbosity=0).run(suite)

    print("\n--------------------------------")
    print("MARKOV CHAIN VERIFICATION RESULTS")
    print("--------------------------------")

    if result.wasSuccessful():

        print("PASSED: All 4 Markov chain verifications passed.")

    else:

        print(
            f"FAILED: {len(result.failures) + len(result.errors)} "
            "verification(s) failed."
        )

        for test, error in result.failures + result.errors:
            print(f"\nFAILED: {test}")
            print(error)
