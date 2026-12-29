# Cross3DGS on iOS

This folder builds two apps that share the Cross3DGS trainer, running on the
GPU through MoltenVK:

| App | CMake target | Bundle ID | What it does |
|---|---|---|---|
| cross3dgs | `cross3dgs_ios` | `org.unclearness.cross3dgs`* | Trains on a bundled Mip-NeRF 360 scene and evaluates the held-out views |
| cross3dgs_e2e | `cross3dgs_e2e_ios` | `org.unclearness.cross3dgs.e2e` | ARKit capture, frame extraction, SfM, training, and a free-view viewer ([e2e/README.md](e2e/README.md)) |

\* Default; `-DCROSS_3DGS_IOS_BUNDLE_ID` changes it (the e2e app follows
with `.e2e`), see [Build and install](#build-and-install).

Both apps use Swift 6 and a single UIKit window scene on iOS 15 or later.
The capture app uses SwiftUI for the workspace, project picker, recording
controls and settings. The training app keeps a UIKit console. Objective-C++
connects both interfaces to the shared C++ trainers.

This page covers the training app. Prerequisites are listed in the
[top-level README](../README.md#ios).

The training app wraps the desktop CLI (`tools/train_cli`): launch arguments
pass straight to the trainer, with `@BUNDLE@` and `@DOCUMENTS@` replaced by
the app's bundle and Documents folders. Output, the console log, thermal and
memory telemetry, and a completion record (`run_status.json`) are written to
`Documents/`. Launched without arguments, the app only writes the device's
Vulkan capabilities to `Documents/caps.json`.

## Build and install

The app bundles the scenes in `CROSS_3DGS_IOS_BUNDLE_SCENES` (default
`bicycle`; for example `"bicycle;garden"`) from `data/360_v2`, so download them
first. CMake finds `MoltenVK.xcframework` under `$HOME/VulkanSDK/*/macOS/lib`,
or set `-DCROSS_3DGS_MOLTENVK_XCFRAMEWORK=<path>`.

```sh
uv run python scripts/download_datasets.py mipnerf360 --scenes bicycle
cmake -S ios -B build-ios -G Xcode -DCMAKE_SYSTEM_NAME=iOS \
      -DCROSS_3DGS_IOS_TEAM=<apple team id>
cmake --build build-ios --config Release --target cross3dgs_ios \
      -- -allowProvisioningUpdates
xcrun devicectl list devices                    # find the device identifier
xcrun devicectl device install app --device <udid> \
      build-ios/Release-iphoneos/cross3dgs.app
```

- Signing is automatic with the team of an Apple ID signed in to Xcode
  (Settings > Accounts). A free personal team works, with these limits:
  - A bundle id belongs to one team. If signing fails with "cannot be
    registered to your development team because it is not available",
    another team holds `org.unclearness.cross3dgs`; configure with your own,
    `-DCROSS_3DGS_IOS_BUNDLE_ID=com.<you>.cross3dgs` (the e2e app becomes
    `<id>.e2e`), and pass the same id to `benchmark_ios.py --bundle-id`.
  - Profiles and device registrations expire after 7 days. "Your team has no
    devices from which to generate a provisioning profile" means the device
    must be registered again: build once from Xcode with the iPhone as the
    run destination, or with `xcodebuild -scheme cross3dgs_ios
    -destination platform=iOS,id=<udid> -allowProvisioningUpdates
    -allowProvisioningDeviceRegistration` (configure with
    `-DCMAKE_XCODE_GENERATE_SCHEME=ON`).
  - At most three apps signed by a free team can be installed on a device;
    remove one to install another.
- The app requests `com.apple.developer.kernel.increased-memory-limit`. If
  your signing account rejects it, configure with
  `-DCROSS_3DGS_IOS_INCREASED_MEMORY_LIMIT=OFF`.
- To check that it compiles without signing, append `CODE_SIGNING_ALLOWED=NO`
  to the build command instead of passing a team.

The iPhone must trust the Mac, have Developer Mode enabled (Settings > Privacy
& Security > Developer Mode, offered after the first install attempt), and
stay unlocked with the app in the foreground during a run; iOS suspends
background compute.

## Train and evaluate from a Mac

```sh
uv run python scripts/benchmark_ios.py --device <udid> \
    --config configs/standard_quality.json \
    --output out/ios/bicycle --evaluate
```

The script launches the app with the preset's arguments, waits for
`run_status.json`, copies `bench.json`, the held-out renders and targets,
`splat.ply`, the console log, and telemetry, and with `--evaluate` writes
`common_eval.json` with PSNR, SSIM, and LPIPS. `--iterations 200` gives a
quick smoke run, and `--caps-only` only records the capabilities.

On the iPhone 12 Pro (6 GB of memory), the preset's one-million-Gaussian
capacity plus every image held in host memory exceeds the app's memory limit,
and iOS ends the app right after the scene loads; the script then waits until
`--timeout-minutes`. Add `--extra-arg=--stream-train-targets`: the app reads
each image from disk only when it uploads it and frees the trainer before
evaluation. Training is unchanged.

For [InstantGS](../docs/instantgs.md) select `--config configs/instantgs.json`
and a new host output directory. The iOS build includes this trainer by
default. For an existing build directory reconfigure with
`-DCROSS_3DGS_IOS_INSTANTGS=ON`. GLSL is embedded in the library. The
preset streams target batches and uses temporary file-backed storage for
decoded images. Leave free space for those images, the PLY and the
checkpoint. `-DCROSS_3DGS_IOS_INSTANTGS=OFF` builds the standard apps only.

To copy a single file by hand:

```sh
xcrun devicectl device copy from --device <udid> \
      --domain-type appDataContainer --domain-identifier <bundle id> \
      --source Documents/out/bicycle/bench.json --destination bench.json
```

## Scene smoke tests

The standalone XCUITest project checks the training console and the capture
app's trainer selection across a relaunch. Install both apps with InstantGS
enabled first. The tests launch each app with a fresh output directory or
run ID. They leave those test folders in Documents. No capture is recorded.

From the repository root, use the same team and base bundle ID as the apps.
The test runner needs its own development signature.

```sh
cmake -S ios/tests -B build-ios-tests -G Xcode -DCMAKE_SYSTEM_NAME=iOS \
  -DCROSS_3DGS_IOS_TEAM="$TEAM" -DCROSS_3DGS_IOS_BUNDLE_ID="$BUNDLE"
xcodebuild test -project build-ios-tests/SceneTests.xcodeproj -scheme SceneTests \
  -destination "platform=iOS,id=$DEVICE" -allowProvisioningUpdates
```
