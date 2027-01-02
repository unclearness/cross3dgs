# Builds the :e2e capture-to-view APK with the shared SfM backends
# (libs/cross3dgs_sfm via scripts/build_android_sfm.ps1) packaged in.
param(
    [string]$VcpkgRoot = "",
    [ValidateSet("AUTO", "ON", "OFF")][string]$FlashSfm = "AUTO",
    [switch]$SkipSfmBuild
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$sfmOut = Join-Path $repoRoot "build\android_sfm"
$jniRoot = Join-Path $sfmOut "jniLibs"
$jniLibrary = Join-Path $jniRoot "arm64-v8a\libcross3dgs_sfm_jni.so"

if (-not $SkipSfmBuild) {
    $sfmArgs = @{ Out = $sfmOut; FlashSfm = $FlashSfm }
    if ($VcpkgRoot) { $sfmArgs.VcpkgRoot = $VcpkgRoot }
    & (Join-Path $PSScriptRoot "build_android_sfm.ps1") @sfmArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if (-not (Test-Path -LiteralPath $jniLibrary -PathType Leaf)) {
    throw "SfM JNI library not found: $jniLibrary"
}
if ($SkipSfmBuild -and $FlashSfm -ne "AUTO" -and
    (Get-Content -LiteralPath "$jniLibrary.sha256") -notcontains "flashsfm=$FlashSfm") {
    throw "The packaged SfM library has a different backend selection. Rebuild without -SkipSfmBuild."
}

if (-not $env:JAVA_HOME) {
    $env:JAVA_HOME = "C:\Program Files\Android\Android Studio\jbr"
}
if (-not $env:ANDROID_HOME) {
    $env:ANDROID_HOME = Join-Path $env:LOCALAPPDATA "Android\Sdk"
}

$gradle = Join-Path $repoRoot "android\gradlew.bat"
Push-Location (Join-Path $repoRoot "android")
try {
    & $gradle :e2e:assembleRelease `
        ("-PsfmJniDir=" + $jniRoot) `
        --no-daemon
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

$apk = Join-Path $repoRoot "android\e2e\build\outputs\apk\release\e2e-release.apk"
if (-not (Test-Path -LiteralPath $apk -PathType Leaf)) {
    throw "E2E APK not found after build: $apk"
}
# Verify the payload as well as the input. The source .so is already stripped.
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [System.IO.Compression.ZipFile]::OpenRead($apk)
try {
    $sfm = $archive.GetEntry("lib/arm64-v8a/libcross3dgs_sfm_jni.so")
    if (-not $sfm -or -not $archive.GetEntry("lib/arm64-v8a/libcross3dgs_android.so")) {
        throw "E2E APK is missing a required native library"
    }
    $stream = $sfm.Open()
    try {
        $packaged = (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash
    } finally {
        $stream.Dispose()
    }
    if ($packaged -ne (Get-FileHash -LiteralPath $jniLibrary -Algorithm SHA256).Hash) {
        throw "E2E APK contains a different SfM library than $jniLibrary"
    }
} finally {
    $archive.Dispose()
}

Write-Host "E2E APK: $apk"
Write-Host "APK SHA-256: $((Get-FileHash -LiteralPath $apk -Algorithm SHA256).Hash)"
Write-Host "Packaged SfM JNI SHA-256: $packaged"
