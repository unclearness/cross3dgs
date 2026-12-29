import ARKit
import SwiftUI

@MainActor
private final class CameraState: ObservableObject {
    @Published var status = "Starting camera…"
    @Published var phase: E2eRecordingPhase = .ready
}

private struct RecordingControls: View {
    @ObservedObject var camera: CameraState
    let recorder: E2eRecorder

    var body: some View {
        VStack(spacing: 16) {
            Text(camera.status)
                .font(.system(.caption, design: .monospaced))
                .foregroundColor(.white)
                .padding(10)
                .background(.black.opacity(0.65), in: RoundedRectangle(cornerRadius: 12))
                .frame(maxWidth: .infinity, alignment: .leading)
            Spacer()
            HStack(spacing: 20) {
                Button("Cancel") { recorder.cancelCapture() }
                    .buttonStyle(.bordered)
                    .tint(.white)
                    .background(.black.opacity(0.6), in: Capsule())
                Button {
                    recorder.toggleRecording()
                } label: {
                    if camera.phase == .saving {
                        Label("Saving…", systemImage: "hourglass")
                    } else if camera.phase == .recording {
                        Label("Stop recording", systemImage: "stop.fill")
                    } else {
                        Label("Start recording", systemImage: "record.circle")
                    }
                }
                .buttonStyle(.borderedProminent)
                .tint(camera.phase == .recording ? .red : .blue)
            }
            .controlSize(.large)
            .buttonBorderShape(.capsule)
            .disabled(camera.phase == .saving)
        }
        .padding()
    }
}

final class CameraController: UIViewController, E2eRecordingDisplay {
    private let state = CameraState()
    var status: String {
        get { state.status }
        set { state.status = newValue }
    }
    var phase: E2eRecordingPhase {
        get { state.phase }
        set { state.phase = newValue }
    }
    private var ready = false
    private let capture: E2eCaptureRecord
    private let workspace: WorkspaceModel
    private lazy var camera = ARSCNView(frame: view.bounds)
    private lazy var recorder = E2eRecorder(captureRoot: capture.root, display: self)

    init(capture: E2eCaptureRecord, workspace: WorkspaceModel) {
        self.capture = capture
        self.workspace = workspace
        super.init(nibName: nil, bundle: nil)
        modalPresentationStyle = .fullScreen
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        guard !ready else { return }
        guard ARWorldTrackingConfiguration.isSupported else {
            finishRecording(nil, message: "ARKit world tracking is unavailable on this device.")
            return
        }
        let contents = try? FileManager.default.contentsOfDirectory(atPath: capture.root)
        guard contents?.isEmpty == true else {
            finishRecording(nil, message: "Recording requires a new empty folder.")
            return
        }
        Task {
            guard await AVCaptureDevice.requestAccess(for: .video) else {
                finishRecording(nil, message: "Allow camera access in Settings to record a capture.")
                return
            }
            startCamera()
        }
    }

    private func startCamera() {
        // Match extraction resolution. Prefer 30 fps when sizes tie.
        let configuration = ARWorldTrackingConfiguration()
        let formats = ARWorldTrackingConfiguration.supportedVideoFormats.filter {
            max($0.imageResolution.width, $0.imageResolution.height) <= 1920
        }
        if let best = formats.max(by: { a, b in
            let left = a.imageResolution.width * a.imageResolution.height
            let right = b.imageResolution.width * b.imageResolution.height
            return left == right ? a.framesPerSecond != 30 && b.framesPerSecond == 30 : left < right
        }) {
            configuration.videoFormat = best
        }
        configuration.isAutoFocusEnabled = true
        configuration.worldAlignment = .gravity
        let format = configuration.videoFormat
        let size = format.imageResolution
        let metadata = "# camera_config image \(Int(size.width))x\(Int(size.height)) fps \(format.framesPerSecond)"
            + " autofocus_enabled true world_alignment gravity"

        camera.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        camera.automaticallyUpdatesLighting = false
        view.addSubview(camera)
        recorder.attach(camera.session, formatLine: metadata)
        camera.session.run(configuration)
        UIApplication.shared.isIdleTimerDisabled = true
        ready = true
        let overlay = UIHostingController(rootView: RecordingControls(camera: state, recorder: recorder))
        addChild(overlay)
        overlay.view.frame = view.bounds
        overlay.view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        overlay.view.backgroundColor = .clear
        view.addSubview(overlay.view)
        overlay.didMove(toParent: self)
    }

    func captureSize() -> CGSize { view.bounds.size }

    func captureSnapshot() -> UIImage? {
        // ARSCNView's Metal layer must be captured separately from SwiftUI.
        view.layoutIfNeeded()
        let frame = camera.snapshot()
        return UIGraphicsImageRenderer(bounds: view.bounds).image { _ in
            frame.draw(in: camera.frame)
            for overlay in children {
                overlay.view.drawHierarchy(in: overlay.view.frame, afterScreenUpdates: true)
            }
        }
    }

    func finishRecording(_ result: E2eCaptureResult?, message: String?) {
        if ready { camera.session.pause() }
        UIApplication.shared.isIdleTimerDisabled = false
        dismiss(animated: true) { [workspace, capture] in
            if let result {
                workspace.session.useCapture(capture, result: result)
            } else if let message {
                workspace.alert("Capture failed", message: message)
            }
        }
    }
}
