"""Check the UIKit scene configuration without requiring Xcode or an iPhone."""

import plistlib
import unittest
from pathlib import Path


IOS = Path(__file__).resolve().parents[2] / "ios"


class IOSSceneTest(unittest.TestCase):
    def test_capture_app_display_name(self):
        with (IOS / "e2e/app/Info.plist.in").open("rb") as stream:
            info = plistlib.load(stream)
        self.assertEqual(info["CFBundleDisplayName"], "Cross3DGS Capture-to-View")
        self.assertEqual(info["CFBundleIdentifier"], "$(PRODUCT_BUNDLE_IDENTIFIER)")

    def test_single_window_scene(self):
        # The launch path is selected by UIKit before the first controller loads.
        for folder, delegate in (("app", "TrainingSceneDelegate"),
                                 ("e2e/app", "E2eSceneDelegate")):
            with self.subTest(app=folder):
                with (IOS / folder / "Info.plist.in").open("rb") as stream:
                    info = plistlib.load(stream)
                manifest = info["UIApplicationSceneManifest"]
                self.assertIs(manifest["UIApplicationSupportsMultipleScenes"], False)
                configs = manifest["UISceneConfigurations"]
                windows = configs["UIWindowSceneSessionRoleApplication"]
                self.assertEqual(len(windows), 1)
                self.assertEqual(windows[0]["UISceneClassName"], "UIWindowScene")
                self.assertEqual(windows[0]["UISceneDelegateClassName"], delegate)


if __name__ == "__main__":
    unittest.main()
