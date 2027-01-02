import SwiftUI

/// Edit a copy. Opening or cancelling the sheet never writes a run manifest.
struct TrainingDraft {
    var preset: String
    var frames: String
    var backend: String
    var flashPreset: String
    var mapper: String
    var matching: String
    var shared: Bool
    var options: [String: Any]
    var iterations: String
    var capacity: String
    var degree: Int
    var density: String
    var speed: String

    var instant: Bool { options["trainer"] as? String == "instantgs" }
    var maxCapacity: Int { instant ? 3_000_000 : 2_000_000 }

    init(preset: String, frames: Int, sfm: [String: Any], options: [String: Any]) {
        self.preset = preset
        self.frames = String(frames)
        backend = sfm["backend"] as? String ?? "colmap"
        flashPreset = sfm["preset"] as? String ?? "fastest"
        mapper = sfm["mapper"] as? String ?? "incremental"
        matching = sfm["matching"] as? String ?? "sequential"
        shared = sfm["shared_intrinsics"] as? Bool ?? true
        self.options = options
        iterations = String(options["iterations"] as? Int ?? 0)
        capacity = String(options["gaussian_capacity"] as? Int ?? 0)
        degree = options["sh_degree"] as? Int ?? 3
        density = options["density_strategy"] as? String ?? "mcmc"
        speed = options["speed_mode"] as? String ?? "fast"
    }

    var sfm: [String: Any] {
        ["backend": backend, "preset": flashPreset, "mapper": mapper,
         "matching": matching, "shared_intrinsics": shared]
    }

    var validationError: String? {
        guard let count = Int(frames), (8...240).contains(count) else { return "Enter 8 to 240 frames." }
        guard let steps = Int(iterations), (1...100_000).contains(steps) else { return "Enter 1 to 100,000 updates." }
        guard let points = Int(capacity), (10_000...maxCapacity).contains(points) else {
            return "Enter 10,000 to \(maxCapacity.formatted()) Gaussians."
        }
        return nil
    }

    var optimization: [String: Any]? {
        guard validationError == nil, let steps = Int(iterations), let points = Int(capacity) else { return nil }
        // Keep the native trainer's strict raster flag, pair capacity and any
        // other fields that aren't editable here.
        var result = options
        result["iterations"] = steps
        result["gaussian_capacity"] = points
        if !instant {
            result["sh_degree"] = degree
            result["density_strategy"] = density
            result["speed_mode"] = speed
        }
        return result
    }
}

struct SettingsSheet: View {
    let session: E2eSession
    @Environment(\.dismiss) private var dismiss
    @State private var draft: TrainingDraft

    init(session: E2eSession) {
        self.session = session
        _draft = State(initialValue: TrainingDraft(preset: session.preset, frames: session.frameTargetCount,
                                                   sfm: session.sfmConfig, options: session.optimizationConfig))
    }

    private func select(_ name: String) {
        let defaults = session.defaults(forPreset: name)
        draft.options = defaults
        draft.iterations = String(defaults["iterations"] as? Int ?? 0)
        draft.capacity = String(defaults["gaussian_capacity"] as? Int ?? 0)
        if !draft.instant {
            draft.preset = name
            draft.degree = 3
            draft.density = "mcmc"
        }
    }

    var body: some View {
        NavigationView {
            Form {
                Section("Frame extraction") {
                    number("Frames", value: $draft.frames)
                }
                Section("Structure from motion") {
                    Picker("Backend", selection: Binding(get: { draft.backend }, set: { value in
                        if value != draft.backend {
                            draft.backend = value
                            draft.matching = value == "flashsfm" ? "auto" : "sequential"
                        }
                    })) {
                        Text("COLMAP").tag("colmap")
                        if session.flashAvailable || draft.backend == "flashsfm" {
                            Text(session.flashAvailable ? "FlashSfM Vulkan" : "FlashSfM unavailable")
                                .tag("flashsfm")
                        }
                    }
                    if draft.backend == "flashsfm" {
                        Picker("FlashSfM preset", selection: $draft.flashPreset) {
                            Text("Fastest").tag("fastest")
                            Text("Fine").tag("fine")
                        }
                        .pickerStyle(.segmented)
                    } else {
                        Picker("Mapper", selection: $draft.mapper) {
                            Text("Incremental").tag("incremental")
                            Text("Global").tag("global")
                        }
                    }
                    if draft.backend == "flashsfm" || draft.mapper == "incremental" {
                        Picker("Matching", selection: $draft.matching) {
                            Text("Auto").tag("auto")
                            Text("Sequential").tag("sequential")
                            Text("Brute force").tag("exhaustive")
                        }
                    }
                    Toggle("Shared intrinsics", isOn: $draft.shared)
                }
                Section {
                    if session.instantAvailable {
                        Picker("Trainer", selection: Binding(get: { draft.instant }, set: {
                            select($0 ? "instantgs" : draft.preset)
                        })) {
                            Text("InstantGS").tag(true)
                            Text("Cross3DGS").tag(false)
                        }
                        .pickerStyle(.segmented)
                    }
                    if !draft.instant {
                        Picker("Preset", selection: Binding(get: { draft.preset }, set: select)) {
                            Text("Demo").tag("demo")
                            Text("Full").tag("full")
                        }
                        Picker("Speed", selection: $draft.speed) {
                            ForEach(["fast", "normal", "quality"], id: \.self) { Text($0.capitalized) }
                        }
                        Picker("SH degree", selection: $draft.degree) {
                            ForEach(0...3, id: \.self) { Text(String($0)) }
                        }
                        Picker("Density", selection: $draft.density) {
                            Text("MCMC").tag("mcmc")
                            Text("Fixed").tag("fixed")
                        }
                    }
                    number("Updates", value: $draft.iterations)
                    number("Max Gaussians", value: $draft.capacity)
                } header: {
                    Text("Training")
                } footer: {
                    if let error = draft.validationError {
                        Text(error).foregroundColor(.red)
                    } else if draft.instant {
                        Text("Strict rasterization, SH degree 3 and automatic density control.")
                    }
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Apply") {
                        guard let config = draft.optimization, let frames = Int(draft.frames) else { return }
                        session.applyPreset(draft.preset, frames: frames, optimization: config, sfm: draft.sfm)
                        dismiss()
                    }
                    .disabled(draft.validationError != nil)
                }
            }
        }
        .navigationViewStyle(.stack)
    }

    private func number(_ label: String, value: Binding<String>) -> some View {
        HStack {
            Text(label)
            TextField(label, text: value)
                .keyboardType(.numberPad)
                .multilineTextAlignment(.trailing)
                .accessibilityLabel(label)
        }
    }
}
