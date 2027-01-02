import SwiftUI

private enum Sheet: String, Identifiable {
    case settings = "Settings"
    case captures = "Run saved capture"
    case finished = "Open finished run"
    case replay = "Replay frozen SfM input"
    var id: Self { self }
}

struct Workspace: View {
    @ObservedObject var model: WorkspaceModel
    @State private var sheet: Sheet?
    @State private var showLog = false
    @Environment(\.verticalSizeClass) private var height
    private var session: E2eSession { model.session }

    var body: some View {
        Group {
            if let run = model.run {
                VStack(spacing: 12) {
                    header(run)
                    ZStack {
                        Preview(surface: model.surface)
                        if run.stage == "capture" && !run.busy { welcome }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                    if !model.status.isEmpty {
                        Text(model.status)
                            .font(.footnote.monospacedDigit())
                            .lineLimit(3)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if run.busy {
                        if run.stage == "optimize" || run.stage == "extract" {
                            ProgressView(value: min(1, max(0, model.progress)))
                        } else {
                            ProgressView().progressViewStyle(.linear)
                        }
                    }
                    if showLog {
                        Console(console: model.console).frame(height: height == .compact ? 60 : 125)
                    }
                    controls(run)
                }
                .padding(.horizontal)
                .padding(.vertical, 8)
            } else {
                Text("Couldn’t start the run. Check the launch arguments.")
            }
        }
        .sheet(item: $sheet) { selection in
            if selection == .settings {
                SettingsSheet(session: session)
            } else {
                Library(selection: selection, session: session)
            }
        }
        .alert(item: $model.issue) { issue in
            Alert(title: Text(issue.title), message: Text(issue.message))
        }
    }

    private func header(_ run: E2eRunState) -> some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("Cross3DGS").font(.headline)
                Text(run.runID).font(.caption2).foregroundColor(.secondary)
                    .lineLimit(1).truncationMode(.middle)
            }
            Spacer()
            Button { showLog.toggle() } label: {
                Image(systemName: "terminal").frame(width: 42, height: 44)
            }
            .accessibilityLabel(showLog ? "Hide log" : "Show log")
            Button { sheet = .settings } label: {
                Label(session.optimizationConfig["trainer"] as? String == "instantgs" ? "InstantGS" : "Cross3DGS",
                      systemImage: "slider.horizontal.3")
            }
            .buttonStyle(.bordered)
            .accessibilityHint("Edit extraction, SfM and training settings")
            .disabled(run.busy)
        }
    }

    private var welcome: some View {
        let sfm = session.sfmConfig
        let flash = sfm["backend"] as? String == "flashsfm"
        let mapper = sfm["mapper"] as? String == "global" ? "Global"
            : sfm["matching"] as? String == "exhaustive" ? "All pairs" : "Sequential"
        let steps = session.optimizationConfig["iterations"] as? Int ?? 0
        return VStack(spacing: 24) {
            Spacer(minLength: 0)
            Image(systemName: "viewfinder")
                .font(.system(size: 122, weight: .ultraLight))
                .foregroundColor(.blue.opacity(0.45))
                .overlay {
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 62, weight: .light))
                        .foregroundColor(.blue)
                }
                .accessibilityHidden(true)
            VStack(spacing: 8) {
                Text("New capture").font(.title2.bold())
                Text("Walk slowly around your subject and keep it in frame.")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 250)
            }
            HStack(spacing: 0) {
                summary("Frames", String(session.frameTargetCount))
                Divider()
                if flash {
                    summary("FlashSfM", sfm["preset"] as? String == "fine" ? "Fine" : "Fastest")
                } else {
                    summary("SfM", mapper)
                }
                Divider()
                summary("Updates", steps.formatted())
            }
            .fixedSize(horizontal: false, vertical: true)
            .padding(.vertical, 16)
            .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 14))
            .padding(.horizontal, 12)
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(uiColor: .systemGroupedBackground))
    }

    private func summary(_ title: String, _ value: String) -> some View {
        VStack(spacing: 4) {
            Text(title).font(.caption).foregroundColor(.secondary)
            Text(value).font(.subheadline.bold()).lineLimit(1).minimumScaleFactor(0.75)
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }

    private func controls(_ run: E2eRunState) -> some View {
        HStack(spacing: 12) {
            if run.busy {
                Text(run.stage.capitalized).font(.headline)
                Spacer()
                Button("Cancel", role: .destructive) { session.cancelStage() }
                    .accessibilityLabel("Cancel stage")
            } else {
                Menu {
                    Button("Capture", action: model.capture)
                    Menu("Import video") {
                        Button("Photos") { model.chooseVideo(fromPhotos: true) }
                        Button("Files") { model.chooseVideo(fromPhotos: false) }
                    }
                    Divider()
                    ForEach([Sheet.finished, .captures, .replay]) { item in
                        Button(item.rawValue) { sheet = item }
                    }
                } label: {
                    if run.canView || run.canShare {
                        Image(systemName: "folder").accessibilityLabel("Projects")
                    } else {
                        Label("Projects", systemImage: "folder")
                    }
                }
                Spacer()
                if run.canShare {
                    Button(action: model.share) { Image(systemName: "square.and.arrow.up") }
                        .accessibilityLabel("Share PLY")
                }
                if run.canView {
                    Menu {
                        Button("View result") { session.prepareViewerAndRender() }
                        Button("Reset view") { session.resetView() }
                    } label: {
                        Image(systemName: "viewfinder")
                    }
                    .accessibilityLabel("Viewer")
                }
                Group {
                    if run.canExtract {
                        Button("Extract") { session.extractFrames() }
                    } else if run.canMap {
                        Button("SfM") { session.runSfm() }
                    } else if run.canOptimize {
                        Button(run.stage == "complete" ? "Retrain" : "Optimize") { session.runOptimization() }
                    } else if run.canView {
                        Button("View result") { session.prepareViewerAndRender() }
                    } else {
                        Button(action: model.capture) { Label("Capture", systemImage: "camera") }
                    }
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .controlSize(run.canView || run.canShare ? .regular : .large)
        .buttonStyle(.bordered)
    }
}

private struct Console: UIViewRepresentable {
    let console: ConsoleView
    func makeUIView(context: Context) -> ConsoleView { console }
    func updateUIView(_ view: ConsoleView, context: Context) {}
}

private struct Library: View {
    let selection: Sheet
    let session: E2eSession
    @Environment(\.dismiss) private var dismiss
    @State private var search = ""
    @State private var entries: [Entry] = []

    struct Entry: Identifiable {
        let id: String
        let detail: String
        let open: () -> Void
    }

    var body: some View {
        NavigationView {
            List {
                if entries.isEmpty { Text("No saved items").foregroundColor(.secondary) }
                ForEach(entries.filter { search.isEmpty || $0.id.localizedCaseInsensitiveContains(search) }) { item in
                    Button {
                        dismiss()
                        if !session.refuseWhileRunning() { item.open() }
                    } label: {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(item.id)
                            Text(item.detail).font(.caption).foregroundColor(.secondary)
                        }
                    }
                }
            }
            .navigationTitle(selection.rawValue)
            .navigationBarTitleDisplayMode(.inline)
            .searchable(text: $search, prompt: "Search by ID")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
            }
        }
        .navigationViewStyle(.stack)
        .onAppear { entries = loadEntries() }
    }

    private func loadEntries() -> [Entry] {
        if selection == .captures {
            return session.savedCaptures().map { record in
                Entry(id: record.captureId, detail: "Saved capture") { [session] in
                    session.useCapture(record, result: nil)
                }
            }
        }
        let finished = selection == .finished
        let runs = finished ? session.finishedRuns() : session.replayInputs()
        return runs.map { run in
            let manifest = run.loadManifest()
            let config = manifest?["optimization_config"] as? [String: Any]
            let method = config?["trainer"] as? String == "instantgs" ? "InstantGS" : "Cross3DGS"
            let steps = config?["iterations"] as? Int ?? 0
            let detail = finished ? "\(method) · \(steps) updates" : "Frozen SfM input"
            return Entry(id: URL(fileURLWithPath: run.root).lastPathComponent, detail: detail) { [session] in
                if finished { session.openFinishedRun(run) } else { session.beginRun(fromFrozenReplay: run) }
            }
        }
    }
}
