// Focal length from the metadata of an MP4/MOV container.
//
// Phone camera apps that record the focal length do so as a QuickTime
// metadata item ("mdta" key plus "ilst" value) in the movie or in the video
// track; iPhones write com.apple.quicktime.camera.focal_length.35mm_equivalent.
// Only the 35 mm equivalent is usable: a physical focal length needs the
// sensor size, which no container records. No dependency on COLMAP, so the
// desktop tests build this file alone.

#include "cross3dgs_sfm.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kMaxMovieBox = uint64_t{64} << 20;
constexpr const char* kFocalKeySuffix = "focal_length.35mm_equivalent";

uint64_t ReadBe(const uint8_t* p, size_t bytes) {
  uint64_t value = 0;
  for (size_t i = 0; i < bytes; ++i) value = (value << 8) | p[i];
  return value;
}

struct Box {
  uint32_t type = 0;
  const uint8_t* payload = nullptr;
  size_t size = 0;  // of the payload
};

constexpr uint32_t FourCc(const char (&name)[5]) {
  return (uint32_t(uint8_t(name[0])) << 24) | (uint32_t(uint8_t(name[1])) << 16) |
         (uint32_t(uint8_t(name[2])) << 8) | uint32_t(uint8_t(name[3]));
}

// Reads the box at *offset and advances past it; false at the end or when
// the box does not fit its parent.
bool NextBox(const uint8_t* data, size_t size, size_t* offset, Box* box) {
  if (*offset > size || size - *offset < 8) return false;
  const uint8_t* p = data + *offset;
  const size_t left = size - *offset;
  uint64_t box_size = ReadBe(p, 4);
  size_t header = 8;
  if (box_size == 1) {
    if (left < 16) return false;
    box_size = ReadBe(p + 8, 8);
    header = 16;
  } else if (box_size == 0) {
    box_size = left;
  }
  if (box_size < header || box_size > left) return false;
  box->type = static_cast<uint32_t>(ReadBe(p + 4, 4));
  box->payload = p + header;
  box->size = static_cast<size_t>(box_size) - header;
  *offset += static_cast<size_t>(box_size);
  return true;
}

// A QuickTime "data" value as a number; 0 when it is none.
double DataValue(const Box& data) {
  if (data.size < 8) return 0.0;
  const uint32_t type = static_cast<uint32_t>(ReadBe(data.payload, 4)) & 0xFFFFFF;
  const uint8_t* value = data.payload + 8;
  const size_t bytes = data.size - 8;
  if (bytes == 0) return 0.0;
  if (type == 1) {
    return std::strtod(
        std::string(reinterpret_cast<const char*>(value), bytes).c_str(), nullptr);
  }
  if (type == 23 && bytes == 4) {
    const uint32_t bits = static_cast<uint32_t>(ReadBe(value, 4));
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  }
  if (type == 24 && bytes == 8) {
    const uint64_t bits = ReadBe(value, 8);
    double d;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
  }
  // Big-endian integers: 21/22 with any size, 65-78 with a fixed one. A focal
  // length is positive, so signedness does not matter.
  const bool integer = type == 21 || type == 22 || (type >= 65 && type <= 78);
  if (integer && bytes <= 8) return static_cast<double>(ReadBe(value, bytes));
  return 0.0;
}

double FocalFromMeta(const uint8_t* data, size_t size) {
  // QuickTime's "meta" holds boxes directly; ISO's starts with a version and
  // flags word.
  if (size >= 8 && ReadBe(data + 4, 4) != FourCc("hdlr")) {
    data += 4;
    size -= 4;
  }
  size_t offset = 0;
  Box box, keys, items;
  while (NextBox(data, size, &offset, &box)) {
    if (box.type == FourCc("keys")) keys = box;
    if (box.type == FourCc("ilst")) items = box;
  }
  if (keys.size < 8 || items.payload == nullptr) return 0.0;

  // keys: version/flags, count, then {size, namespace, name}; ilst items are
  // typed by the 1-based index of their key.
  uint32_t focal_index = 0;
  const uint32_t count = static_cast<uint32_t>(ReadBe(keys.payload + 4, 4));
  size_t at = 8;
  for (uint32_t index = 1; index <= count && keys.size - at >= 8; ++index) {
    const uint64_t entry = ReadBe(keys.payload + at, 4);
    if (entry < 8 || entry > keys.size - at) break;
    const std::string name(reinterpret_cast<const char*>(keys.payload + at + 8),
                           static_cast<size_t>(entry) - 8);
    const size_t suffix = std::strlen(kFocalKeySuffix);
    if (name.size() >= suffix &&
        name.compare(name.size() - suffix, suffix, kFocalKeySuffix) == 0) {
      focal_index = index;
      break;
    }
    at += static_cast<size_t>(entry);
  }
  if (focal_index == 0) return 0.0;
  offset = 0;
  while (NextBox(items.payload, items.size, &offset, &box)) {
    if (box.type != focal_index) continue;
    size_t inner = 0;
    Box value;
    while (NextBox(box.payload, box.size, &inner, &value)) {
      if (value.type == FourCc("data")) return DataValue(value);
    }
  }
  return 0.0;
}

double FindFocal(const uint8_t* data, size_t size, int depth) {
  size_t offset = 0;
  Box box;
  while (NextBox(data, size, &offset, &box)) {
    double focal = 0.0;
    if (box.type == FourCc("meta")) {
      focal = FocalFromMeta(box.payload, box.size);
    } else if (depth < 4 &&
               (box.type == FourCc("trak") || box.type == FourCc("udta"))) {
      focal = FindFocal(box.payload, box.size, depth + 1);
    }
    // Phone cameras span roughly 10-250 mm; anything else is not one.
    if (focal >= 8.0 && focal <= 400.0) return focal;
  }
  return 0.0;
}

}  // namespace

extern "C" double cross3dgs_sfm_video_focal_35mm(const char* video_path) {
  if (video_path == nullptr) return 0.0;
  std::ifstream file(video_path, std::ios::binary | std::ios::ate);
  if (!file) return 0.0;
  const uint64_t file_size = static_cast<uint64_t>(file.tellg());
  uint64_t offset = 0;
  while (file_size >= 8 && offset <= file_size - 8) {
    uint8_t header[16];
    file.seekg(static_cast<std::streamoff>(offset));
    if (!file.read(reinterpret_cast<char*>(header), 8)) return 0.0;
    uint64_t box_size = ReadBe(header, 4);
    uint64_t header_size = 8;
    if (box_size == 1) {
      if (!file.read(reinterpret_cast<char*>(header + 8), 8)) return 0.0;
      box_size = ReadBe(header + 8, 8);
      header_size = 16;
    } else if (box_size == 0) {
      box_size = file_size - offset;
    }
    if (box_size < header_size || box_size > file_size - offset) return 0.0;
    if (ReadBe(header + 4, 4) == FourCc("moov")) {
      const uint64_t payload = box_size - header_size;
      if (payload > kMaxMovieBox) return 0.0;
      std::vector<uint8_t> movie(static_cast<size_t>(payload));
      if (!movie.empty() &&
          !file.read(reinterpret_cast<char*>(movie.data()),
                     static_cast<std::streamsize>(movie.size()))) {
        return 0.0;
      }
      return FindFocal(movie.data(), movie.size(), 0);
    }
    offset += box_size;
  }
  return 0.0;
}
