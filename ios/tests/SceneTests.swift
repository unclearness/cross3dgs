import XCTest

/// UI smoke tests for installed apps. Each launch uses an isolated output
/// folder, so running a test cannot resume a user's capture or benchmark.
final class SceneTests: XCTestCase {
    private var bundleID: String {
        // The test bundle uses the training app ID with a .tests suffix.
        String(Bundle(for: SceneTests.self).bundleIdentifier!.dropLast(".tests".count))
    }

    @MainActor
    func testTrainingConsole() {
        let app = XCUIApplication(bundleIdentifier: bundleID)
        app.launchArguments = ["--ios-run-root", "@DOCUMENTS@/ui-test-\(UUID().uuidString)"]
        app.launch()
        XCTAssertTrue(app.textViews["Run log"].waitForExistence(timeout: 10))
    }

    @MainActor
    func testCaptureSettingsSurviveRelaunch() {
        continueAfterFailure = false
        let app = XCUIApplication(bundleIdentifier: bundleID + ".e2e")
        app.launchArguments = ["-run_id", UUID().uuidString]
        app.launch()
        XCTAssertTrue(app.buttons["Capture"].waitForExistence(timeout: 10))
        app.buttons["InstantGS"].tap()
        XCTAssertTrue(app.buttons["Apply"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.textFields["Updates"].exists)
        app.buttons["Cross3DGS"].tap()
        app.buttons["Apply"].tap()
        XCTAssertTrue(app.buttons["Cross3DGS"].waitForExistence(timeout: 5))

        app.terminate()
        app.launch()
        XCTAssertTrue(app.buttons["Cross3DGS"].waitForExistence(timeout: 10))
        app.buttons["Cross3DGS"].tap()
        app.buttons["InstantGS"].tap()
        app.buttons["Cancel"].tap()
        XCTAssertTrue(app.buttons["Cross3DGS"].waitForExistence(timeout: 5))
        app.buttons["Projects"].tap()
        app.buttons["Open finished run"].tap()
        XCTAssertTrue(app.buttons["Close"].waitForExistence(timeout: 5))
    }
}
