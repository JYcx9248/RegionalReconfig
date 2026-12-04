// Partitions of the posting lists, for the regional tier (rtier).
//
// A partition is a fixed group of posting lists. Which partition a list belongs to is decided
// once, before deployment, and never changes (list -> partition). Which node serves a
// partition is the placement, owned by the Go controller (partition -> node, per epoch).
//
// rtier_segment writes a partition directory:
//   manifest.txt      key=value: num_lists, num_partitions, max_list_len, payload, and the
//                     geometry of the page file the locations refer to (layout, page_size,
//                     vec_bytes, vectors_per_page, num_pages)
//   list_part.bin     uint32 partition of every list (SaveU32Array format)
//   page_part.bin     optional: uint32 partition of every page of the page file (PagePartitions
//                     below; rtier_segment --page-map adds it, for the Remote baseline's tier)
//   part-00000.seg    posting lists of partition 0, ...  (format below)
//
// Segment file (little endian):
//   u32 magic 'RTSG' | u32 version (3) | u32 partition | u32 num_lists
//   u32 list_ids[num_lists]            ascending
//   u64 offsets[num_lists + 1]         CSR offsets into ids
//   u32 ids[offsets[num_lists]]        vector IDs
//   u32 locs[offsets[num_lists]]       canonical location of each posting's raw vector
//   u16 holders[offsets[num_lists]]    version 3: the node holding each posting's raw vector
//   u32 crc32 of every byte before it
// Version 2 (no holders) still loads, with no holder recorded.
//
// Payload (the decided part of U1). A posting is (vector ID, location): the location is where
// the vector sits in the index's page file (fusion/layout.h, RawLayout), 8 B per posting with
// the ID. It travels with the list and never changes, so a node holds any subset of the page
// file at the same offsets without a vector -> page map, and the same vector reached through
// two lists names the same location. PQ codes and raw vectors are node-level and move
// separately, deduplicated per node (fusion/pq_store.h, fusion/raw_store.h); segments carry
// only the lists.
//
// Where a vector is, in the cluster: every key (list, vector ID) has one current holder, a node
// that stores its raw vector -- the list's owner once it holds the vector, otherwise the node
// recorded in the posting (the cluster's node ID, kNoHolder for none). A segment written at a
// hand-off records it for every posting, so the next owner fetches each missing vector straight
// from its holder.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "fusion/common.h"
#include "fusion/index_meta.h"
#include "fusion/layout.h"

namespace fusion {

namespace partfiles {
constexpr const char* kManifest = "manifest.txt";
constexpr const char* kListPart = "list_part.bin";
constexpr const char* kPagePart = "page_part.bin";
std::string SegmentName(uint32_t partition);  // "part-00042.seg"
}  // namespace partfiles

// Payloads. kListsLocations is the current one; kListsOnly (segment version 1, IDs without
// locations: every node had to open the whole page file) is only recognized to reject old
// partition directories with a clear message.
constexpr const char* kPayloadListsLocations = "lists+locations";
constexpr const char* kPayloadListsOnly = "lists-only";

struct PartitionManifest {
  uint32_t num_lists = 0;
  uint32_t num_partitions = 0;
  uint32_t max_list_len = 0;
  std::string payload = kPayloadListsLocations;
  // The page file the locations refer to: the index's vectors_<layout>.bin.
  std::string layout;
  RawLayout raw;
  std::vector<uint32_t> list_part;  // list -> partition

  static PartitionManifest Load(const std::string& dir);
  void Save(const std::string& dir) const;
};

// No holder recorded for a posting (a version-2 segment, or one rtier_segment wrote).
constexpr uint16_t kNoHolder = 0;

// One partition's posting lists.
struct ListSegment {
  uint32_t partition = 0;
  std::vector<uint32_t> list_ids;  // ascending
  std::vector<uint64_t> offsets;   // list_ids.size() + 1
  std::vector<uint32_t> ids;
  std::vector<uint32_t> locs;      // parallel to ids
  std::vector<uint16_t> holders;   // parallel to ids, or empty: none recorded

  // Vector IDs of `list`, or nullptr if the list is not in this segment.
  const uint32_t* Find(uint32_t list, uint32_t* len) const;
  uint64_t bytes() const {
    return list_ids.size() * 4 + offsets.size() * 8 + ids.size() * 4 + locs.size() * 4 + holders.size() * 2;
  }

  void Save(const std::string& path) const;
  static ListSegment Load(const std::string& path);
};

// A partition's lists move from one node's memory to another's as the segment format's bytes
// without the checksum (the image), never through a file: the owner serves any range of a
// resident segment's image from memory (SEGMENT_GET) and the next owner builds the segment from
// the bytes as they arrive (SEGMENT_PUT), so neither end holds a second copy -- the path of the
// navigation graph's bytes (fusion/graph_image.h), and checked by the transfer the same way. The
// image is version 3: every posting has a holder in it.
uint64_t SegmentImageSize(const ListSegment& s);  // with a holder for each of s.ids
// holders(first, count, out): the holders of postings [first, first + count), read as the bytes
// are (a resident segment's change: a fetch makes a posting name the node that fetched).
using HolderReader = std::function<void(size_t first, size_t count, uint16_t* out)>;
// Bytes [off, off + n) of s's image (off + n at most its size).
void ReadSegmentImage(const ListSegment& s, uint64_t off, size_t n, uint8_t* out, const HolderReader& holders);

// A segment built from its image's bytes, in order as they arrive, straight into its arrays.
// Malformed bytes throw, with the segment unusable: a header of another partition or format, a
// list longer than max_list_len, more than max_lists lists, offsets out of order, list IDs not
// ascending, bytes past the end.
class SegmentLoader {
 public:
  SegmentLoader(uint32_t partition, uint64_t max_lists, uint32_t max_list_len);
  void Append(const uint8_t* p, size_t n);
  uint64_t received() const { return received_; }
  bool complete() const { return section_ == kDone; }
  ListSegment& segment() { return s_; }  // the whole segment once complete

 private:
  enum Section { kHeader, kListIds, kOffsets, kIds, kLocs, kHolders, kDone };
  void Next();  // the section being filled is in: check it and go on to the next non-empty one
  uint64_t max_lists_;
  uint32_t max_list_len_;
  ListSegment s_;
  uint32_t header_[4] = {0, 0, 0, 0};
  int section_ = kHeader;
  uint8_t* dst_;
  size_t left_;  // bytes of the current section still to come
  uint64_t received_ = 0;
};

// Splits `lists` by `list_part` and writes the manifest, list_part.bin and one segment per
// partition into `out_dir`; every posting gets its vector's location in `layout` (the index's
// layout named `layout_name`). Returns the segments' sizes in bytes (indexed by partition).
std::vector<uint64_t> WritePartitions(const PostingLists& lists,
                                      const std::vector<uint32_t>& list_part,
                                      uint32_t num_partitions, const std::string& out_dir,
                                      const LayoutMap& layout, const std::string& layout_name);

// The partition of every page of the page file. A raw vector is stored once, at its location, while
// the postings of several lists -- of several partitions -- name it; the one partition its page
// belongs to is that of the vector's primary list, the list whose bucket the layout put there
// (`primary`: the index's primary.bin). A page that the tails of several buckets share goes with
// the vector in its lowest slot, and a page that holds none with the page before it. This is what
// the Remote baseline's raw-vector tier places (fusion/raw_remote.h): whole partitions, the unit
// the data nodes own and move, never a finer one.
std::vector<uint32_t> PagePartitions(const LayoutMap& layout, const std::vector<uint32_t>& primary,
                                     const std::vector<uint32_t>& list_part);
// Computes them for the partition directory `dir` of the index in `index_dir` and writes
// page_part.bin there (rtier_segment --page-map). Only a Remote tier of several nodes and its
// data nodes read the file, so a directory has none until such a run needs it.
void WritePagePartitions(const std::string& index_dir, const std::string& dir);
// Reads page_part.bin of `dir`, checked against its manifest: one partition per page.
std::vector<uint32_t> LoadPagePartitions(const std::string& dir, const PartitionManifest& man);

uint32_t Crc32(const void* data, size_t bytes, uint32_t crc = 0);

}  // namespace fusion
