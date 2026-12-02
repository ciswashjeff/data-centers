
import os
import sys
import unittest

# --------------------------------------------------
# 1. IMPORT WEATHERGEN MODULE
# --------------------------------------------------

# Add the main project folder to the Python path.
project_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

sys.path.insert(0, "../")

import weatherGen as weather


# --------------------------------------------------
# 2. VERIFY WIND SPEED CATEGORIES
# --------------------------------------------------

class TestWindCategories(unittest.TestCase):

    def test_wind_categories(self):

        # Each value represents the maximum wind speed
        # allowed for that category.
        expected_categories = [
            (1, "Calm"),
            (5, "Light Air"),
            (11, "Light Breeze"),
            (19, "Gentle Breeze"),
            (28, "Moderate Breeze"),
            (38, "Fresh Breeze"),
            (49, "Strong Breeze"),
            (61, "Near Gale"),
            (74, "Gale"),
            (88, "Strong Gale"),
            (102, "Storm"),
            (117, "Violent Storm"),
            (118, "Hurricane")
        ]

        # Test each category's upper boundary.
        for speed, expected in expected_categories:

            with self.subTest(speed=speed):
                result = weather.getWindCateg(speed)

                self.assertEqual(result, expected)

        # Test values immediately above each boundary.
        for i in range(len(expected_categories) - 1):

            speed = expected_categories[i][0] + 0.01
            expected = expected_categories[i + 1][1]

            with self.subTest(speed=speed):
                result = weather.getWindCateg(speed)

                self.assertEqual(result, expected)

        # Test values below and above the defined range.
        self.assertEqual(weather.getWindCateg(0), "Calm")
        self.assertEqual(weather.getWindCateg(119), "Hurricane")


# --------------------------------------------------
# 3. VERIFY TEMPERATURE CATEGORIES
# --------------------------------------------------

class TestTemperatureCategories(unittest.TestCase):

    def test_temperature_categories(self):

        # Each value represents the maximum temperature
        # allowed for that category.
        expected_categories = [
            (-10, "Extreme Cold"),
            (0, "Freezing"),
            (10, "Cold"),
            (17, "Cool"),
            (24, "Mild"),
            (30, "Warm"),
            (37, "Hot"),
            (38, "Extreme Heat")
        ]

        # Test each category's upper boundary.
        for temperature, expected in expected_categories:

            with self.subTest(temperature=temperature):
                result = weather.getTempCateg(temperature)

                self.assertEqual(result, expected)

        # Test values immediately above each boundary.
        for i in range(len(expected_categories) - 1):

            temperature = expected_categories[i][0] + 0.1
            expected = expected_categories[i + 1][1]

            with self.subTest(temperature=temperature):
                result = weather.getTempCateg(temperature)

                self.assertEqual(result, expected)

        # Test values below and above the defined range.
        self.assertEqual(weather.getTempCateg(-15), "Extreme Cold")
        self.assertEqual(weather.getTempCateg(40), "Extreme Heat")


# --------------------------------------------------
# 4. VERIFY WIND DIRECTIONS
# --------------------------------------------------

class TestWindDirections(unittest.TestCase):

    def test_compass_directions(self):

        # Test the center of each compass direction.
        expected_directions = [
            (0, "N"),
            (45, "NE"),
            (90, "E"),
            (135, "SE"),
            (180, "S"),
            (225, "SW"),
            (270, "W"),
            (315, "NW"),
            (360, "N")
        ]

        for degrees, expected in expected_directions:

            with self.subTest(degrees=degrees):
                result = weather.getWindDir(degrees)

                self.assertEqual(result, expected)

    def test_direction_boundaries(self):

        # Test values around the 22.5-degree boundaries.
        # The exact boundary belongs to the earlier direction
        # because the function uses inclusive comparisons.
        expected_boundaries = [
            (22.5, "N"),
            (22.51, "NE"),
            (67.5, "NE"),
            (67.51, "E"),
            (112.5, "E"),
            (112.51, "SE"),
            (157.5, "SE"),
            (157.51, "S"),
            (202.5, "S"),
            (202.51, "SW"),
            (247.5, "SW"),
            (247.51, "W"),
            (292.5, "W"),
            (292.51, "NW"),
            (337.5, "N"),
            (337.51, "N")
        ]

        for degrees, expected in expected_boundaries:

            with self.subTest(degrees=degrees):
                result = weather.getWindDir(degrees)

                self.assertEqual(result, expected)

    def test_invalid_directions(self):

        # The current function returns None for values
        # outside the 0-to-360-degree range.
        self.assertIsNone(weather.getWindDir(-1))
        self.assertIsNone(weather.getWindDir(361))


# --------------------------------------------------
# 5. RUN ALL VERIFICATIONS
# --------------------------------------------------

if __name__ == "__main__":

    test_suite = unittest.TestSuite()

    test_suite.addTest(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            TestWindCategories
        )
    )

    test_suite.addTest(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            TestTemperatureCategories
        )
    )

    test_suite.addTest(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            TestWindDirections
        )
    )

    runner = unittest.TextTestRunner(verbosity=0)

    results = runner.run(test_suite)

    if results.wasSuccessful():

        print("\nPASSED: All 5 weather category verifications passed.")

    else:

        print("\nFAILED: One or more weather category verifications failed.")
