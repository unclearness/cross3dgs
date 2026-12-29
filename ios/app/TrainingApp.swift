import UIKit

@main
final class TrainingApp: UIResponder, UIApplicationDelegate {
    let runner = TrainingRunner()
    let console = ConsoleView()

    func application(_ application: UIApplication,
                     didFinishLaunchingWithOptions options: [UIApplication.LaunchOptionsKey: Any]?) -> Bool {
        // Scene reconnection must never re-run the CLI or truncate console.log.
        runner.onLog = { [weak self] line in self?.console.append(line) }
        runner.start()
        return true
    }

    func applicationDidReceiveMemoryWarning(_ application: UIApplication) {
        runner.memoryWarning()
    }
}

@objc(TrainingSceneDelegate)
final class TrainingSceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?
    private var app: TrainingApp { UIApplication.shared.delegate as! TrainingApp }

    func scene(_ scene: UIScene, willConnectTo session: UISceneSession,
               options connectionOptions: UIScene.ConnectionOptions) {
        guard let scene = scene as? UIWindowScene else { return }
        let controller = UIViewController()
        controller.view = app.console
        let window = UIWindow(windowScene: scene)
        window.rootViewController = controller
        self.window = window
        window.makeKeyAndVisible()
    }

    func sceneWillResignActive(_ scene: UIScene) {
        app.runner.recordLifecycle("will_resign_active")
    }

    func sceneDidEnterBackground(_ scene: UIScene) {
        app.runner.recordLifecycle("did_enter_background")
    }

    func sceneDidBecomeActive(_ scene: UIScene) {
        if app.runner.screenBrightness >= 0 {
            window?.windowScene?.screen.brightness = app.runner.screenBrightness
        }
        app.runner.recordLifecycle("did_become_active")
    }
}
