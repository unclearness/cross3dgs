"""The mobile app must reject a stale SfM library before installation."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


@unittest.skipUnless(shutil.which("cmake"), "CMake is required for the SfM build check")
class SfmArtifactTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "scripts/sfm_artifact.cmake"
        self.script.parent.mkdir()
        shutil.copyfile(Path(__file__).resolve().parents[2] / "scripts/sfm_artifact.cmake",
                        self.script)
        self.write("build/flashsfm-enabled.txt", b"OFF\n")
        for path in ("scripts/build_android_sfm.ps1", "scripts/build_ios_sfm.sh",
                     "libs/cross3dgs_sfm/CMakeLists.txt", "libs/cross3dgs_sfm/vcpkg.json",
                     "libs/cross3dgs_sfm/vcpkg-configuration.json",
                     "libs/cross3dgs_sfm/src/cross3dgs_sfm.cc",
                     "libs/cross3dgs_sfm/jni/cross3dgs_sfm_jni.cc",
                     "android/e2e/src/main/java/org/unclearness/cross3dgs/SfmNativeBridge.kt",
                     "external/colmap/CMakeLists.txt", "external/colmap/src/pairing.cc"):
            self.write(path)

    def write(self, path, data=b"original"):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
        return file

    def check(self, platform, library, *, record=False, valid=True):
        result = subprocess.run(["cmake", f"-DSFM_PLATFORM={platform}",
                                 f"-DSFM_LIBRARY={library}",
                                 f"-DSFM_BUILD={self.root / 'build'}",
                                 f"-DSFM_RECORD={'ON' if record else 'OFF'}",
                                 "-P", self.script], capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, valid, result.stderr)
        if not valid:
            self.assertIn(f"build_{platform}_sfm", result.stderr)

    def test_android_bridge_change(self):
        library = self.write("jniLibs/arm64-v8a/libcross3dgs_sfm_jni.so")
        self.check("android", library, valid=False)
        self.check("android", library, record=True)
        self.check("android", library)
        self.write("android/e2e/src/main/java/org/unclearness/cross3dgs/SfmNativeBridge.kt",
                   b"new matching argument")
        self.check("android", library, valid=False)

    def test_fresh_checkout(self):
        # A build host can have different line endings and a generated
        # version.cc. Changes to the template still require a rebuild.
        library = self.write("build/libcross3dgs_sfm.a")
        template = "external/colmap/src/colmap/util/version.cc.in"
        generated = self.write("external/colmap/src/colmap/util/version.cc")
        self.write(template, b"version\r\n")
        self.check("ios", library, record=True)
        generated.unlink()
        self.write(template, b"version\n")
        self.check("ios", library)
        self.write(template, b"changed\n")
        self.check("ios", library, valid=False)

    def test_optional_flashsfm_sources(self):
        for platform in ("android", "ios"):
            with self.subTest(platform=platform):
                library = self.write(f"{platform} build/library")
                shader = "external/flashsfm-vulkan/shaders/match.comp"
                self.write("external/flashsfm-vulkan/CMakeLists.txt")
                self.write("build/flashsfm-enabled.txt", b"OFF\n")
                self.check(platform, library, record=True)
                self.write(shader)
                self.check(platform, library)
                self.write("build/flashsfm-enabled.txt", b"ON\n")
                self.check(platform, library, record=True)
                self.check(platform, library)
                self.write(shader, b"changed")
                self.check(platform, library, valid=False)
                self.write(shader)
                self.check(platform, library)

    def test_binary_and_sources(self):
        for platform in ("android", "ios"):
            with self.subTest(platform=platform):
                library = self.write(f"{platform} build/library")
                self.check(platform, library, record=True)
                self.check(platform, library)
                library.write_bytes(b"different binary")
                self.check(platform, library, valid=False)
                library.write_bytes(b"original")
                for source in ("libs/cross3dgs_sfm/src/cross3dgs_sfm.cc",
                               "external/colmap/src/pairing.cc"):
                    self.write(source, b"changed")
                    self.check(platform, library, valid=False)
                    self.write(source)
                self.check(platform, library)


if __name__ == "__main__":
    unittest.main()
