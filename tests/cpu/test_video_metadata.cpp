// cross3dgs_sfm_video_focal_35mm on hand-built MP4/MOV containers.
#include "cross3dgs_sfm.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

std::string Be32(uint32_t value) {
    return {static_cast<char>(value >> 24), static_cast<char>(value >> 16),
            static_cast<char>(value >> 8), static_cast<char>(value)};
}

std::string Box(const std::string& type, const std::string& payload) {
    return Be32(static_cast<uint32_t>(payload.size() + 8)) + type + payload;
}

// A large-size box header (32-bit size 1, then the 64-bit size).
std::string LargeBox(const std::string& type, const std::string& payload) {
    return Be32(1) + type + Be32(0) +
           Be32(static_cast<uint32_t>(payload.size() + 16)) + payload;
}

constexpr const char* kFocal =
        "com.apple.quicktime.camera.focal_length.35mm_equivalent";

// A QuickTime "meta" whose second key is the focal length.
std::string Meta(const std::string& key, uint32_t type,
                 const std::string& value, bool iso = false) {
    const std::string other = "com.apple.quicktime.make";
    const std::string keys = Box(
            "keys", Be32(0) + Be32(2) +
                            Be32(static_cast<uint32_t>(other.size() + 8)) +
                            "mdta" + other +
                            Be32(static_cast<uint32_t>(key.size() + 8)) +
                            "mdta" + key);
    const std::string items = Box(
            "ilst", Box(Be32(1), Box("data", Be32(1) + Be32(0) + "Apple")) +
                            Box(Be32(2), Box("data", Be32(type) + Be32(0) + value)));
    return Box("meta", (iso ? Be32(0) : std::string()) +
                               Box("hdlr", std::string(24, '\0')) + keys + items);
}

double Focal(const std::string& bytes) {
    const auto path =
            std::filesystem::temp_directory_path() / "cross3dgs_video_metadata.mp4";
    {
        std::ofstream file(path, std::ios::binary);
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    const double focal = cross3dgs_sfm_video_focal_35mm(path.string().c_str());
    std::filesystem::remove(path);
    return focal;
}

int failures = 0;

void Expect(const char* name, double actual, double expected) {
    if (actual == expected) return;
    std::cerr << name << ": got " << actual << ", expected " << expected << '\n';
    ++failures;
}

}  // namespace

int main() {
    const std::string ftyp = Box("ftyp", "qt  ");
    const std::string mdat = Box("mdat", std::string(1000, 'x'));
    const std::string track = Box("trak", Meta(kFocal, 22, Be32(26)));

    Expect("track item, moov last", Focal(ftyp + mdat + Box("moov", track)), 26);
    Expect("64-bit mdat",
           Focal(ftyp + LargeBox("mdat", std::string(1000, 'x')) + Box("moov", track)), 26);
    Expect("moov first", Focal(ftyp + Box("moov", track) + mdat), 26);
    Expect("movie item, ISO meta",
           Focal(ftyp + Box("moov", Meta(kFocal, 22, Be32(24), true))), 24);
    Expect("text value", Focal(ftyp + Box("moov", Meta(kFocal, 1, "13.5"))), 13.5);
    Expect("float32 value", Focal(ftyp + Box("moov", Meta(kFocal, 23, Be32(0x41D00000)))), 26);
    Expect("second track", Focal(ftyp + Box("moov", Box("trak", "") + track)), 26);

    Expect("no such key", Focal(ftyp + Box("moov", Meta("com.other", 22, Be32(26)))), 0);
    Expect("implausible value", Focal(ftyp + Box("moov", Meta(kFocal, 22, Be32(0)))), 0);
    Expect("no metadata", Focal(ftyp + mdat + Box("moov", Box("trak", ""))), 0);
    Expect("not a container", Focal("hello, this is not a video"), 0);
    Expect("missing file", cross3dgs_sfm_video_focal_35mm("no/such/file.mp4"), 0);
    Expect("null path", cross3dgs_sfm_video_focal_35mm(nullptr), 0);

    // Truncated and corrupted inputs must neither crash nor read outside.
    const std::string whole = ftyp + Box("moov", track);
    for (size_t size = 0; size < whole.size(); ++size) Focal(whole.substr(0, size));
    for (size_t at = 0; at < whole.size(); ++at) {
        std::string broken = whole;
        broken[at] = static_cast<char>(0xFF);
        Focal(broken);
    }
    if (failures == 0) std::cout << "video metadata: all passed\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
