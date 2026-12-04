#include "fusion/partition.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>

namespace fusion {

namespace partfiles {
std::string SegmentName(uint32_t partition) { return StrFormat("part-%05u.seg", partition); }
}  // namespace partfiles

namespace {

constexpr uint32_t kSegMagic = 0x47535452;  // "RTSG" little endian
constexpr uint32_t kSegVersion = 3;  // 1: IDs only (payload lists-only); 2: no holders

struct CrcTable {
  uint32_t t[256];
  CrcTable() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
  }
};

}  // namespace

// IEEE CRC-32 (same as zlib and Go's hash/crc32.ChecksumIEEE).
uint32_t Crc32(const void* data, size_t bytes, uint32_t crc) {
  static const CrcTable table;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  crc = ~crc;
  for (size_t i = 0; i < bytes; ++i) crc = table.t[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
  return ~crc;
}

PartitionManifest PartitionManifest::Load(const std::string& dir) {
  IndexMeta meta = IndexMeta::Load(JoinPath(dir, partfiles::kManifest));
  PartitionManifest m;
  m.num_lists = static_cast<uint32_t>(meta.GetU64("num_lists"));
  m.num_partitions = static_cast<uint32_t>(meta.GetU64("num_partitions"));
  m.max_list_len = static_cast<uint32_t>(meta.GetU64("max_list_len"));
  m.payload = meta.GetOr("payload", kPayloadListsOnly);
  if (m.payload == kPayloadListsLocations) {
    m.layout = meta.Get("layout");
    m.raw.page_size = static_cast<uint32_t>(meta.GetU64("page_size"));
    m.raw.vec_bytes = static_cast<uint32_t>(meta.GetU64("vec_bytes"));
    m.raw.vectors_per_page = static_cast<uint32_t>(meta.GetU64("vectors_per_page"));
    m.raw.num_pages = meta.GetU64("num_pages");
    FUSION_CHECK(m.raw.vec_bytes > 0 && m.raw.vectors_per_page >= 1 &&
                     static_cast<uint64_t>(m.raw.vec_bytes) * m.raw.vectors_per_page <= m.raw.page_size,
                 "partition manifest in %s: bad page geometry", dir.c_str());
    FUSION_CHECK(m.raw.locations() < kInvalidId, "partition manifest in %s: too many locations",
                 dir.c_str());
  }
  m.list_part = LoadU32Array(JoinPath(dir, partfiles::kListPart));
  FUSION_CHECK(m.list_part.size() == m.num_lists, "list_part.bin has %zu entries, expected %u",
               m.list_part.size(), m.num_lists);
  for (uint32_t p : m.list_part)
    FUSION_CHECK(p < m.num_partitions, "list_part.bin names partition %u >= %u", p,
                 m.num_partitions);
  return m;
}

void PartitionManifest::Save(const std::string& dir) const {
  MakeDirs(dir);
  IndexMeta meta;
  meta.Set("num_lists", num_lists);
  meta.Set("num_partitions", num_partitions);
  meta.Set("max_list_len", max_list_len);
  meta.Set("payload", payload);
  meta.Set("layout", layout);
  meta.Set("page_size", raw.page_size);
  meta.Set("vec_bytes", raw.vec_bytes);
  meta.Set("vectors_per_page", raw.vectors_per_page);
  meta.Set("num_pages", raw.num_pages);
  meta.Save(JoinPath(dir, partfiles::kManifest));
  SaveU32Array(JoinPath(dir, partfiles::kListPart), list_part);
}

const uint32_t* ListSegment::Find(uint32_t list, uint32_t* len) const {
  auto it = std::lower_bound(list_ids.begin(), list_ids.end(), list);
  if (it == list_ids.end() || *it != list) return nullptr;
  const size_t i = static_cast<size_t>(it - list_ids.begin());
  *len = static_cast<uint32_t>(offsets[i + 1] - offsets[i]);
  return ids.data() + offsets[i];
}

void ListSegment::Save(const std::string& path) const {
  FUSION_CHECK(offsets.size() == list_ids.size() + 1, "segment offsets/list mismatch");
  FUSION_CHECK(locs.size() == ids.size(), "segment has %zu locations for %zu IDs", locs.size(),
               ids.size());
  FUSION_CHECK(holders.empty() || holders.size() == ids.size(), "segment has %zu holders for %zu IDs",
               holders.size(), ids.size());
  std::vector<uint8_t> buf;
  auto put = [&](const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
  };
  const uint32_t hdr[4] = {kSegMagic, kSegVersion, partition,
                           static_cast<uint32_t>(list_ids.size())};
  put(hdr, sizeof(hdr));
  put(list_ids.data(), list_ids.size() * 4);
  put(offsets.data(), offsets.size() * 8);
  put(ids.data(), ids.size() * 4);
  put(locs.data(), locs.size() * 4);
  if (holders.empty()) {
    buf.resize(buf.size() + ids.size() * 2, 0);  // kNoHolder
  } else {
    put(holders.data(), holders.size() * 2);
  }
  const uint32_t crc = Crc32(buf.data(), buf.size());
  put(&crc, 4);
  // Write to a temporary name and rename, so a reader never sees a half-written segment.
  const std::string tmp = path + ".tmp";
  WriteFile(tmp, buf.data(), buf.size());
  FUSION_CHECK(std::rename(tmp.c_str(), path.c_str()) == 0, "rename %s: %s", tmp.c_str(),
               std::strerror(errno));
}

ListSegment ListSegment::Load(const std::string& path) {
  std::vector<uint8_t> buf = ReadFile(path);
  FUSION_CHECK(buf.size() >= 16 + 8 + 4, "segment %s is truncated", path.c_str());
  uint32_t crc_stored;
  std::memcpy(&crc_stored, buf.data() + buf.size() - 4, 4);
  FUSION_CHECK(Crc32(buf.data(), buf.size() - 4) == crc_stored, "segment %s: checksum mismatch",
               path.c_str());
  uint32_t hdr[4];
  std::memcpy(hdr, buf.data(), sizeof(hdr));
  FUSION_CHECK(hdr[0] == kSegMagic, "%s is not a segment file", path.c_str());
  FUSION_CHECK(hdr[1] == kSegVersion || hdr[1] == 2,
               "segment %s has version %u, expected %u (version 1 has no raw-vector locations: "
               "rerun rtier_segment)",
               path.c_str(), hdr[1], kSegVersion);
  const bool with_holders = hdr[1] >= 3;
  ListSegment s;
  s.partition = hdr[2];
  const size_t nl = hdr[3];
  size_t off = 16;
  auto need = [&](size_t n) {
    FUSION_CHECK(off + n + 4 <= buf.size(), "segment %s is truncated", path.c_str());
  };
  need(nl * 4);
  s.list_ids.resize(nl);
  std::memcpy(s.list_ids.data(), buf.data() + off, nl * 4);
  off += nl * 4;
  need((nl + 1) * 8);
  s.offsets.resize(nl + 1);
  std::memcpy(s.offsets.data(), buf.data() + off, (nl + 1) * 8);
  off += (nl + 1) * 8;
  FUSION_CHECK(s.offsets[0] == 0, "segment %s: offsets do not start at 0", path.c_str());
  for (size_t i = 0; i < nl; ++i)
    FUSION_CHECK(s.offsets[i] <= s.offsets[i + 1], "segment %s: offsets not monotonic", path.c_str());
  const uint64_t nid = s.offsets.back();
  const size_t per = with_holders ? 10 : 8;
  FUSION_CHECK(nid <= (buf.size() - off) / per, "segment %s is truncated", path.c_str());
  need(nid * per);
  s.ids.resize(nid);
  std::memcpy(s.ids.data(), buf.data() + off, nid * 4);
  off += nid * 4;
  s.locs.resize(nid);
  std::memcpy(s.locs.data(), buf.data() + off, nid * 4);
  off += nid * 4;
  if (with_holders) {
    s.holders.resize(nid);
    std::memcpy(s.holders.data(), buf.data() + off, nid * 2);
    off += nid * 2;
  }
  FUSION_CHECK(off + 4 == buf.size(), "segment %s has trailing bytes", path.c_str());
  FUSION_CHECK(std::is_sorted(s.list_ids.begin(), s.list_ids.end()),
               "segment %s: list IDs not sorted", path.c_str());
  return s;
}

uint64_t SegmentImageSize(const ListSegment& s) {
  return 16 + s.list_ids.size() * 4 + s.offsets.size() * 8 + s.ids.size() * 10;
}

void ReadSegmentImage(const ListSegment& s, uint64_t off, size_t n, uint8_t* out, const HolderReader& holders) {
  FUSION_CHECK(s.offsets.size() == s.list_ids.size() + 1 && s.locs.size() == s.ids.size(),
               "segment of partition %u is malformed", s.partition);
  const uint64_t size = SegmentImageSize(s);
  FUSION_CHECK(off <= size && n <= size - off, "bytes [%llu, %llu) of a %llu-byte segment image",
               static_cast<unsigned long long>(off), static_cast<unsigned long long>(off + n),
               static_cast<unsigned long long>(size));
  const uint32_t header[4] = {kSegMagic, kSegVersion, s.partition, static_cast<uint32_t>(s.list_ids.size())};
  struct Part {
    const void* p;  // null: the holders
    uint64_t bytes;
  };
  const Part parts[] = {{header, sizeof(header)},
                        {s.list_ids.data(), s.list_ids.size() * 4},
                        {s.offsets.data(), s.offsets.size() * 8},
                        {s.ids.data(), s.ids.size() * 4},
                        {s.locs.data(), s.locs.size() * 4},
                        {nullptr, s.ids.size() * 2}};
  uint64_t at = 0;  // where the part starts in the image
  std::vector<uint16_t> hs;
  for (const Part& part : parts) {
    const uint64_t lo = std::max(off, at), hi = std::min(off + n, at + part.bytes);
    if (lo < hi) {
      if (part.p) {
        std::memcpy(out + (lo - off), static_cast<const uint8_t*>(part.p) + (lo - at), hi - lo);
      } else {  // the holders of the postings these bytes cover, even part of one
        const size_t first = (lo - at) / 2, last = (hi - at + 1) / 2;
        hs.resize(last - first);
        holders(first, hs.size(), hs.data());
        std::memcpy(out + (lo - off), reinterpret_cast<const uint8_t*>(hs.data()) + (lo - at) % 2, hi - lo);
      }
    }
    at += part.bytes;
  }
}

SegmentLoader::SegmentLoader(uint32_t partition, uint64_t max_lists, uint32_t max_list_len)
    : max_lists_(max_lists), max_list_len_(max_list_len) {
  s_.partition = partition;
  dst_ = reinterpret_cast<uint8_t*>(header_);
  left_ = sizeof(header_);
}

void SegmentLoader::Append(const uint8_t* p, size_t n) {
  while (n > 0) {
    FUSION_CHECK(section_ != kDone, "partition %u: %zu bytes past the end of its segment", s_.partition, n);
    const size_t k = std::min(n, left_);
    std::memcpy(dst_, p, k);
    dst_ += k;
    left_ -= k;
    p += k;
    n -= k;
    received_ += k;
    if (left_ == 0) Next();
  }
}

void SegmentLoader::Next() {
  auto fill = [&](void* p, size_t bytes) {
    dst_ = static_cast<uint8_t*>(p);
    left_ = bytes;
  };
  do {
    switch (++section_) {
      case kListIds:
        FUSION_CHECK(header_[0] == kSegMagic && header_[1] == kSegVersion,
                     "partition %u: not a segment image of version %u", s_.partition, kSegVersion);
        FUSION_CHECK(header_[2] == s_.partition, "the segment of partition %u, not of %u", header_[2], s_.partition);
        FUSION_CHECK(header_[3] <= max_lists_, "partition %u: a segment of %u lists, more than the %llu there are",
                     s_.partition, header_[3], static_cast<unsigned long long>(max_lists_));
        s_.list_ids.resize(header_[3]);
        fill(s_.list_ids.data(), s_.list_ids.size() * 4);
        break;
      case kOffsets:
        FUSION_CHECK(std::is_sorted(s_.list_ids.begin(), s_.list_ids.end()),
                     "partition %u: list IDs not sorted", s_.partition);
        s_.offsets.resize(s_.list_ids.size() + 1);
        fill(s_.offsets.data(), s_.offsets.size() * 8);
        break;
      case kIds:
        // Every list within max_list_len, before the postings are allocated by the last offset.
        FUSION_CHECK(s_.offsets[0] == 0, "partition %u: offsets do not start at 0", s_.partition);
        for (size_t i = 0; i + 1 < s_.offsets.size(); ++i)
          FUSION_CHECK(s_.offsets[i] <= s_.offsets[i + 1] && s_.offsets[i + 1] - s_.offsets[i] <= max_list_len_,
                       "partition %u: list %u holds %lld postings, more than the %u a request may gather "
                       "(--max-list-len), or the offsets are out of order",
                       s_.partition, s_.list_ids[i], static_cast<long long>(s_.offsets[i + 1] - s_.offsets[i]),
                       max_list_len_);
        s_.ids.resize(s_.offsets.back());
        fill(s_.ids.data(), s_.ids.size() * 4);
        break;
      case kLocs:
        s_.locs.resize(s_.ids.size());
        fill(s_.locs.data(), s_.locs.size() * 4);
        break;
      case kHolders:
        s_.holders.resize(s_.ids.size());
        fill(s_.holders.data(), s_.holders.size() * 2);
        break;
      case kDone:
        dst_ = nullptr;
        left_ = 0;
        return;
    }
  } while (left_ == 0);
}

std::vector<uint64_t> WritePartitions(const PostingLists& lists,
                                      const std::vector<uint32_t>& list_part,
                                      uint32_t num_partitions, const std::string& out_dir,
                                      const LayoutMap& layout, const std::string& layout_name) {
  const uint32_t nl = lists.num_lists();
  FUSION_CHECK(list_part.size() == nl, "assignment has %zu entries but the index has %u lists",
               list_part.size(), nl);
  FUSION_CHECK(num_partitions >= 1, "need at least one partition");
  // Locations must fit in 32 bits (next to the 32-bit ID), with kInvalidId left free.
  FUSION_CHECK(layout.raw().locations() < kInvalidId,
               "layout '%s' has %llu locations, more than a 32-bit location can address",
               layout_name.c_str(), static_cast<unsigned long long>(layout.raw().locations()));
  PartitionManifest m;
  m.num_lists = nl;
  m.num_partitions = num_partitions;
  m.list_part = list_part;
  m.layout = layout_name;
  m.raw = layout.raw();
  for (uint32_t c = 0; c < nl; ++c) {
    FUSION_CHECK(list_part[c] < num_partitions, "list %u assigned to partition %u >= %u", c,
                 list_part[c], num_partitions);
    m.max_list_len = std::max(m.max_list_len, lists.Size(c));
  }
  MakeDirs(out_dir);

  std::vector<ListSegment> segs(num_partitions);
  for (uint32_t p = 0; p < num_partitions; ++p) {
    segs[p].partition = p;
    segs[p].offsets.push_back(0);
  }
  for (uint32_t c = 0; c < nl; ++c) {  // ascending list IDs -> sorted segments
    ListSegment& s = segs[list_part[c]];
    s.list_ids.push_back(c);
    for (const uint32_t* v = lists.List(c); v != lists.List(c) + lists.Size(c); ++v) {
      FUSION_CHECK(*v < layout.size() && layout.page_of[*v] != kInvalidId,
                   "list %u names vector %u, which layout '%s' does not place", c, *v,
                   layout_name.c_str());
      s.ids.push_back(*v);
      s.locs.push_back(static_cast<uint32_t>(layout.Loc(*v)));
    }
    s.offsets.push_back(s.ids.size());
  }
  std::vector<uint64_t> sizes(num_partitions);
  for (uint32_t p = 0; p < num_partitions; ++p) {
    segs[p].Save(JoinPath(out_dir, partfiles::SegmentName(p)));
    sizes[p] = segs[p].bytes();
  }
  m.Save(out_dir);  // manifest last: its presence marks a complete directory
  return sizes;
}

std::vector<uint32_t> PagePartitions(const LayoutMap& layout, const std::vector<uint32_t>& primary,
                                     const std::vector<uint32_t>& list_part) {
  FUSION_CHECK(primary.size() == layout.size(), "primary lists of %zu vectors, but the layout places %llu",
               primary.size(), static_cast<unsigned long long>(layout.size()));
  const uint64_t pages = layout.num_pages;
  std::vector<uint32_t> part(pages, kInvalidId);
  std::vector<uint16_t> slot(pages, 0);
  for (uint64_t v = 0; v < layout.size(); ++v) {
    const uint32_t p = layout.page_of[v];
    // An ID that no vector of this index has: a next generation's layout keeps the locations of the
    // vectors its data version deleted, with no primary list, and leaves unused IDs without a page.
    if (p == kInvalidId || primary[v] == kInvalidId) continue;
    FUSION_CHECK(p < pages, "vector %llu is on page %u of %llu", static_cast<unsigned long long>(v), p,
                 static_cast<unsigned long long>(pages));
    if (part[p] != kInvalidId && layout.slot_of[v] >= slot[p]) continue;
    FUSION_CHECK(primary[v] < list_part.size(), "vector %llu has primary list %u of %zu",
                 static_cast<unsigned long long>(v), primary[v], list_part.size());
    part[p] = list_part[primary[v]];
    slot[p] = layout.slot_of[v];
  }
  for (uint64_t p = 0; p < pages; ++p)
    if (part[p] == kInvalidId) part[p] = p ? part[p - 1] : 0;
  return part;
}

void WritePagePartitions(const std::string& index_dir, const std::string& dir) {
  const PartitionManifest man = PartitionManifest::Load(dir);
  const LayoutMap layout = LayoutMap::Load(JoinPath(index_dir, files::LayoutMap(man.layout)));
  FUSION_CHECK(layout.num_pages == man.raw.num_pages, "%s was made for a page file of %llu pages, the index's has %llu",
               dir.c_str(), static_cast<unsigned long long>(man.raw.num_pages),
               static_cast<unsigned long long>(layout.num_pages));
  const std::vector<uint32_t> part =
      PagePartitions(layout, LoadU32Array(JoinPath(index_dir, files::kPrimary)), man.list_part);
  // Under a temporary name first: a node never reads half of it.
  const std::string path = JoinPath(dir, partfiles::kPagePart), tmp = path + ".tmp";
  SaveU32Array(tmp, part);
  FUSION_CHECK(std::rename(tmp.c_str(), path.c_str()) == 0, "rename %s: %s", tmp.c_str(), std::strerror(errno));
}

std::vector<uint32_t> LoadPagePartitions(const std::string& dir, const PartitionManifest& man) {
  const std::string path = JoinPath(dir, partfiles::kPagePart);
  FUSION_CHECK(FileExists(path),
               "%s has no %s (the partition of every page, which the remote raw-vector tier is placed by): "
               "rtier_segment --index DIR --out %s --page-map writes it",
               dir.c_str(), partfiles::kPagePart, dir.c_str());
  std::vector<uint32_t> part = LoadU32Array(path);
  FUSION_CHECK(part.size() == man.raw.num_pages, "%s names %zu pages, the page file has %llu", path.c_str(),
               part.size(), static_cast<unsigned long long>(man.raw.num_pages));
  for (uint32_t p : part)
    FUSION_CHECK(p < man.num_partitions, "%s names partition %u >= %u", path.c_str(), p, man.num_partitions);
  return part;
}

}  // namespace fusion
