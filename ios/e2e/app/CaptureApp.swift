import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

@main
final class CaptureApp: UIResponder, UIApplicationDelegate {
    // A single session owns the native engine and its callbacks across scene
    // reconnections. Launch arguments are consumed only once.
    lazy var workspace = WorkspaceModel()
}

@objc(E2eSceneDelegate)
final class CaptureScene: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?

    func scene(_ scene: UIScene, willConnectTo session: UISceneSession,
               options connectionOptions: UIScene.ConnectionOptions) {
        guard let scene = scene as? UIWindowScene,
              let app = UIApplication.shared.delegate as? CaptureApp else { return }
        let workspace = app.workspace
        let root = UIHostingController(rootView: Workspace(model: workspace))
        workspace.presenter = root
        let window = UIWindow(windowScene: scene)
        window.rootViewController = root
        self.window = window
        window.makeKeyAndVisible()
    }

    func sceneDidBecomeActive(_ scene: UIScene) {
        let args = UserDefaults.standard
        if args.object(forKey: "screen_brightness") != nil {
            window?.windowScene?.screen.brightness = min(1, max(0, args.double(forKey: "screen_brightness")))
        }
    }
}

@MainActor
final class WorkspaceModel: NSObject, ObservableObject, E2eDisplay {
    let session = E2eSession()
    let console = ConsoleView()
    lazy var surface = OrbitSurface(session: session)
    weak var presenter: UIViewController?

    @Published private(set) var run: E2eRunState?
    @Published var status = ""
    @Published var progress: Float = 0
    @Published var issue: Issue?

    struct Issue: Identifiable {
        let id = UUID()
        let title: String
        let message: String
    }

    override init() {
        super.init()
        session.start(with: self, surface: surface)
    }

    func refresh(_ state: E2eRunState) { run = state }
    func appendLog(_ line: String) { console.append(line) }
    func clearLog() { console.text = "" }
    func alert(_ title: String, message: String) {
        issue = Issue(title: title, message: message)
    }

    func capture() {
        guard !session.refuseWhileRunning() else { return }
        presenter?.present(CameraController(capture: session.createCapture(), workspace: self), animated: true)
    }

    func share() {
        let items = session.shareItems()
        guard !items.isEmpty, let presenter else { return }
        let share = UIActivityViewController(activityItems: items, applicationActivities: nil)
        share.popoverPresentationController?.sourceView = surface
        share.popoverPresentationController?.sourceRect = surface.bounds
        presenter.present(share, animated: true)
    }
}

extension WorkspaceModel: PHPickerViewControllerDelegate, UIDocumentPickerDelegate {
    func chooseVideo(fromPhotos: Bool) {
        guard !session.refuseWhileRunning() else { return }
        if fromPhotos {
            var configuration = PHPickerConfiguration()
            configuration.filter = .videos
            configuration.selectionLimit = 1
            configuration.preferredAssetRepresentationMode = .current
            let picker = PHPickerViewController(configuration: configuration)
            picker.delegate = self
            presenter?.present(picker, animated: true)
        } else {
            let picker = UIDocumentPickerViewController(forOpeningContentTypes: [.movie], asCopy: true)
            picker.delegate = self
            presenter?.present(picker, animated: true)
        }
    }

    func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
        picker.dismiss(animated: true)
        if let provider = results.first?.itemProvider {
            session.importVideo(from: provider)
        }
    }

    func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
        if let url = urls.first { session.importVideo(atPath: url.path) }
    }
}
