// Tests for the rtier additions: partition files, NodeEngine primitives, the wire protocol.
#include <arpa/inet.h>
#include <fcntl.h>
#include <linux/magic.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <thread>

#include "../node/raw_server.h"
#include "../node/server.h"
#include "../node/stream.h"
#include "fusion/builder.h"
#include "fusion/dataset.h"
#include "fusion/filter.h"
#include "fusion/graph_image.h"
#include "fusion/hnsw_space.h"
#include "fusion/index_meta.h"
#include "fusion/layout.h"
#include "fusion/node_engine.h"
#include "fusion/partition.h"
#include "fusion/raw_remote.h"
#include "fusion/raw_store.h"

using namespace fusion;

namespace {

int g_failed_checks = 0;
#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("    check failed at line %d: %s\n", __LINE__, #cond); \
      ++g_failed_checks;                                                  \
    }                                                                     \
  } while (0)

std::string TempDir() {
  char tmpl[] = "/tmp/rtier_test_XXXXXX";
  char* d = mkdtemp(tmpl);
  if (!d) throw std::runtime_error("mkdtemp failed");
  return d;
}

template <class F>
bool Throws(F&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

void TestCrc32() {
  const char* s = "123456789";
  CHECK(Crc32(s, 9) == 0xCBF43926u);  // standard check value of CRC-32/IEEE
}

void TestPartitionFiles() {
  PostingLists pl;
  pl.offsets = {0, 2, 2, 5, 6};  // 4 lists, list 1 empty
  pl.ids = {7, 9, 1, 2, 3, 9};
  const std::vector<uint32_t> assign = {1, 0, 1, 0};
  const std::string dir = TempDir() + "/parts";
  // 10 vectors of 1 KB, 4 per page, stored in reverse ID order: vector v at location 9 - v.
  LayoutMap layout;
  layout.vec_bytes = 1024;
  layout.vectors_per_page = 4;
  layout.num_pages = 3;
  for (uint32_t v = 0; v < 10; ++v) {
    layout.page_of.push_back((9 - v) / 4);
    layout.slot_of.push_back(static_cast<uint16_t>((9 - v) % 4));
  }
  const auto sizes = WritePartitions(pl, assign, 2, dir, layout, "test");
  CHECK(sizes.size() == 2);
  PartitionManifest m = PartitionManifest::Load(dir);
  CHECK(m.num_lists == 4 && m.num_partitions == 2 && m.max_list_len == 3);
  CHECK(m.list_part == assign);
  CHECK(m.payload == kPayloadListsLocations && m.layout == "test");
  CHECK(m.raw.vec_bytes == 1024 && m.raw.vectors_per_page == 4 && m.raw.num_pages == 3 &&
        m.raw.page_size == kPageSize && m.raw.locations() == 12);
  ListSegment s1 = ListSegment::Load(JoinPath(dir, partfiles::SegmentName(1)));
  CHECK(s1.partition == 1);
  CHECK((s1.list_ids == std::vector<uint32_t>{0, 2}));
  uint32_t len = 0;
  const uint32_t* v = s1.Find(2, &len);
  CHECK(v != nullptr && len == 3 && v[0] == 1 && v[2] == 3);
  // Every posting carries its vector's location, the same wherever the vector appears.
  CHECK((s1.ids == std::vector<uint32_t>{7, 9, 1, 2, 3}));
  CHECK((s1.locs == std::vector<uint32_t>{2, 0, 8, 7, 6}));
  CHECK(s1.Find(1, &len) == nullptr);
  ListSegment s0 = ListSegment::Load(JoinPath(dir, partfiles::SegmentName(0)));
  v = s0.Find(1, &len);
  CHECK(v != nullptr && len == 0);
  // Corruption is detected.
  std::vector<uint8_t> raw = ReadFile(JoinPath(dir, partfiles::SegmentName(0)));
  raw[20] ^= 0xFF;
  WriteFile(JoinPath(dir, "bad.seg"), raw.data(), raw.size());
  bool threw = false;
  try {
    ListSegment::Load(JoinPath(dir, "bad.seg"));
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
  CHECK((s0.ids == std::vector<uint32_t>{9} && s0.locs == std::vector<uint32_t>{0}));
  // Offsets that point outside the segment are rejected even with a valid checksum.
  ListSegment bad = s0;
  bad.holders.clear();
  bad.offsets = {0, 5, 3};
  bad.list_ids = {1, 3};
  bad.ids = {1, 2, 3, 4, 5};
  bad.locs = {1, 2, 3, 4, 5};
  bad.Save(JoinPath(dir, "bad2.seg"));
  threw = false;
  try {
    ListSegment::Load(JoinPath(dir, "bad2.seg"));
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);

  // The image a partition moves as: the file's bytes without the checksum, read in any pieces --
  // holders included, of whatever posting the piece's bytes cover -- and built back as it arrives,
  // a byte at a time if need be.
  const std::vector<uint8_t> file1 = ReadFile(JoinPath(dir, partfiles::SegmentName(1)));
  s1.holders = {3, 4, 5, 6, 7};
  s1.Save(JoinPath(dir, "with-holders.seg"));
  const std::vector<uint8_t> want = ReadFile(JoinPath(dir, "with-holders.seg"));
  const uint64_t size1 = SegmentImageSize(s1);
  CHECK(size1 + 4 == want.size() && size1 + 4 == file1.size());
  auto holders1 = [&](size_t first, size_t k, uint16_t* h) {
    CHECK(first + k <= s1.ids.size());
    std::copy(s1.holders.begin() + first, s1.holders.begin() + first + k, h);
  };
  for (size_t piece : {size_t{1}, size_t{3}, size_t{7}, size_t{size1}}) {
    std::vector<uint8_t> image(size1);
    for (uint64_t off = 0; off < size1; off += piece)
      ReadSegmentImage(s1, off, std::min<uint64_t>(piece, size1 - off), image.data() + off, holders1);
    CHECK(std::equal(image.begin(), image.end(), want.begin()));
    SegmentLoader l(1, 4, 3);
    for (uint64_t off = 0; off < size1; off += piece) {
      CHECK(!l.complete());
      l.Append(image.data() + off, std::min<uint64_t>(piece, size1 - off));
    }
    const ListSegment& got = l.segment();
    CHECK(l.complete() && l.received() == size1 && got.partition == 1 && got.list_ids == s1.list_ids &&
          got.offsets == s1.offsets && got.ids == s1.ids && got.locs == s1.locs && got.holders == s1.holders);
    CHECK(Throws([&] { l.Append(image.data(), 1); }));  // past the end
  }
  CHECK(Throws([&] { ReadSegmentImage(s1, size1 - 2, 3, nullptr, holders1); }));
  std::vector<uint8_t> image1(size1);
  ReadSegmentImage(s1, 0, size1, image1.data(), holders1);
  auto refused = [&](uint32_t partition, uint64_t max_lists, uint32_t max_len, std::vector<uint8_t> bytes) {
    SegmentLoader l(partition, max_lists, max_len);
    return Throws([&] { l.Append(bytes.data(), bytes.size()); });
  };
  CHECK(!refused(1, 4, 3, image1));
  CHECK(refused(0, 4, 3, image1));  // another partition's
  CHECK(refused(1, 1, 3, image1));  // more lists than there are
  CHECK(refused(1, 4, 2, image1));  // a list longer than a request may gather
  std::vector<uint8_t> unsorted = image1;
  std::swap_ranges(unsorted.begin() + 16, unsorted.begin() + 20, unsorted.begin() + 20);  // lists 2, 0
  CHECK(refused(1, 4, 3, unsorted));
  std::vector<uint8_t> magic = image1;
  magic[0] ^= 1;
  CHECK(refused(1, 4, 3, magic));
}

// A small index shared by the engine and wire tests.
struct Fixture {
  std::string index, parts;
  std::string index_nopages;  // symlinks to index, without vectors_bucket.bin
  uint32_t dim = 16, nq = 40, num_parts = 4;
  std::vector<float> queries;
  std::vector<float> base;  // the index's vectors
};

Fixture& GetFixture() {
  static Fixture f = [] {
    Fixture x;
    const uint64_t n = 6000;
    std::mt19937_64 rng(5);
    std::normal_distribution<float> nd;
    std::vector<float> centers(40 * x.dim), base(n * x.dim);
    for (auto& c : centers) c = nd(rng) * 4.f;
    auto sample = [&](std::vector<float>* out, uint64_t cnt) {
      out->resize(cnt * x.dim);
      for (uint64_t i = 0; i < cnt; ++i) {
        const uint64_t c = rng() % 40;
        for (uint32_t j = 0; j < x.dim; ++j) (*out)[i * x.dim + j] = centers[c * x.dim + j] + nd(rng);
      }
    };
    sample(&base, n);
    sample(&x.queries, x.nq);
    x.base = base;
    const std::string dir = TempDir();
    SaveBin(dir + "/base.fbin", DType::kFloat, n, x.dim, base.data());
    BuildParams bp;
    bp.base_path = dir + "/base.fbin";
    bp.out_dir = dir + "/index";
    bp.pq_m = 8;
    bp.pq_train_n = 4000;
    BuildIndex(bp);
    x.index = bp.out_dir;
    // Placeholder assignment for tests only: contiguous ranges of list IDs.
    PostingLists pl = PostingLists::Load(JoinPath(x.index, files::kPostings));
    std::vector<uint32_t> assign(pl.num_lists());
    for (uint32_t c = 0; c < pl.num_lists(); ++c)
      assign[c] = static_cast<uint32_t>(uint64_t(c) * x.num_parts / pl.num_lists());
    x.parts = dir + "/parts";
    WritePartitions(pl, assign, x.num_parts, x.parts,
                    LayoutMap::Load(JoinPath(x.index, files::LayoutMap("bucket"))), "bucket");
    // The same index without its page file: a node opened on it can only get raw vectors from
    // peers, which shows that nothing but bootstrapping reads the index's pages.
    x.index_nopages = dir + "/index-nopages";
    MakeDirs(x.index_nopages);
    for (const char* name : {files::kMeta, files::kHeads, files::kCentroids, files::kGraph,
                             files::kPostings, files::kPrimary, files::kPQCodebook, files::kPQCodes})
      if (FileExists(JoinPath(x.index, name)))
        CHECK(::symlink(JoinPath(x.index, name).c_str(), JoinPath(x.index_nopages, name).c_str()) == 0);
    return x;
  }();
  return f;
}

std::unique_ptr<NodeEngine> OpenNode(const Fixture& f, const std::vector<uint32_t>& parts,
                                     bool graph, const std::string& index_dir = "",
                                     uint64_t read_iops = 0, int workers = 2, uint32_t holder_load_ms = 0) {
  NodeOptions o;
  if (holder_load_ms) o.holder_load_ms = holder_load_ms;
  o.index_dir = index_dir.empty() ? f.index : index_dir;
  o.partitions_dir = f.parts;
  o.num_workers = workers;
  o.max_nprobe = 64;
  o.max_rerank = 4096;
  o.direct_io = false;
  o.read_iops = read_iops;
  auto e = NodeEngine::Open(o);
  if (graph) e->LoadGraph(JoinPath(f.index, files::kGraph));
  for (uint32_t p : parts)
    e->LoadPartition(p, JoinPath(f.parts, partfiles::SegmentName(p)), PQSource::kIndex);
  return e;
}

using Result = std::vector<std::pair<float, uint32_t>>;

// In-process stand-in for the node server's peer pool and the agents' address book: `node` is
// node `self` and reaches each of `peers` (by node ID) by calling its RawGet directly.
void LinkPeers(NodeEngine* node, uint16_t self, std::map<uint16_t, NodeEngine*> peers) {
  std::vector<std::pair<uint16_t, std::string>> book;
  std::map<std::string, NodeEngine*> by_addr;
  for (const auto& kv : peers) {
    const std::string addr = "node-" + std::to_string(kv.first);
    book.emplace_back(kv.first, addr);
    by_addr[addr] = kv.second;
  }
  node->SetNodes(self, book);
  node->SetRawFetcher([by_addr](const std::string& peer, const uint32_t* locs, size_t n, uint8_t* out) {
    auto it = by_addr.find(peer);
    if (it == by_addr.end()) throw std::runtime_error("unknown peer " + peer);
    it->second->RawGet(locs, n, out);
  });
}

// A partition's move as the agents relay it: SEGMENT_GET's chunks from the owner's memory, each
// SEGMENT_PUT into the next owner's as it comes -- chunks of an odd size, so that some split a
// holder. The next owner then holds the segment received, not resident (InstallSegment loads
// it). Returns the image's size.
uint64_t MoveSegment(NodeEngine* from, NodeEngine* to, uint32_t p, uint32_t version = 0, size_t chunk = 4093) {
  std::vector<uint8_t> bytes;
  uint64_t off = 0, size = 0, stamp = 0, first = 0;
  do {
    size = from->ReadSegment(p, version, off, chunk, &bytes, &stamp);
    if (off == 0) first = stamp;
    CHECK(stamp == first && !bytes.empty());
    CHECK(to->PutSegment(p, version, off, bytes.data(), bytes.size()) == off + bytes.size());
    off += bytes.size();
  } while (off < size);
  return size;
}

// The segment a node serves of version `version` of partition p, as the next owner builds it.
ListSegment ServedSegment(NodeEngine* from, uint32_t p, uint32_t version) {
  std::vector<uint8_t> bytes;
  uint64_t stamp = 0;
  from->ReadSegment(p, version, 0, SIZE_MAX, &bytes, &stamp);
  SegmentLoader l(p, UINT32_MAX, UINT32_MAX);
  l.Append(bytes.data(), bytes.size());
  CHECK(l.complete());
  return std::move(l.segment());
}

// For each of `ids`, the first list of partition `part` that names it (deduplicated): the lists
// a FILTER over that partition would have gathered those candidates from.
std::vector<uint32_t> ListsNaming(const Fixture& f, uint32_t part, const std::vector<uint32_t>& ids) {
  const ListSegment s = ListSegment::Load(JoinPath(f.parts, partfiles::SegmentName(part)));
  std::vector<uint32_t> out;
  for (uint32_t id : ids)
    for (size_t i = 0; i < s.list_ids.size(); ++i)
      if (std::find(s.ids.begin() + s.offsets[i], s.ids.begin() + s.offsets[i + 1], id) !=
          s.ids.begin() + s.offsets[i + 1]) {
        out.push_back(s.list_ids[i]);
        break;
      }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

// A list of partition `part` that names location `loc` (kInvalidId if none).
uint32_t ListNamingLoc(const Fixture& f, uint32_t part, uint32_t loc) {
  const ListSegment s = ListSegment::Load(JoinPath(f.parts, partfiles::SegmentName(part)));
  for (size_t i = 0; i < s.list_ids.size(); ++i)
    for (uint64_t j = s.offsets[i]; j < s.offsets[i + 1]; ++j)
      if (s.locs[j] == loc) return s.list_ids[i];
  return kInvalidId;
}

// Distinct IDs and locations named by the given partitions' segments.
std::pair<std::vector<uint32_t>, std::vector<uint32_t>> Named(const Fixture& f,
                                                              const std::vector<uint32_t>& parts) {
  std::vector<uint32_t> ids, locs;
  for (uint32_t p : parts) {
    const ListSegment s = ListSegment::Load(JoinPath(f.parts, partfiles::SegmentName(p)));
    ids.insert(ids.end(), s.ids.begin(), s.ids.end());
    locs.insert(locs.end(), s.locs.begin(), s.locs.end());
  }
  for (auto* v : {&ids, &locs}) {
    std::sort(v->begin(), v->end());
    v->erase(std::unique(v->begin(), v->end()), v->end());
  }
  return {ids, locs};
}

void TestNodePrimitives() {
  Fixture& f = GetFixture();
  auto all = OpenNode(f, {0, 1, 2, 3}, true);
  auto left = OpenNode(f, {0, 1}, false);  // two "data nodes" holding half the partitions each
  auto right = OpenNode(f, {2, 3}, false);
  const uint32_t k = 10, nprobe = 16;
  PartitionManifest man = PartitionManifest::Load(f.parts);
  for (uint32_t qi = 0; qi < f.nq; ++qi) {
    const float* q = &f.queries[qi * f.dim];
    // Single-node oracle: exhaustive (every probed candidate re-ranked, no early stop).
    SearchParams sp;
    sp.k = k;
    sp.nprobe = nprobe;
    sp.rerank = 4096;
    sp.rr.heuristic = false;
    std::vector<uint32_t> ids(k);
    std::vector<float> d(k);
    QueryStats qs;
    const uint32_t n0 = all->SearchLocal(0, q, sp, ids.data(), d.data(), &qs);
    Result oracle;
    for (uint32_t i = 0; i < n0; ++i) oracle.emplace_back(d[i], ids[i]);

    // Same query spread over two nodes: navigate, filter per owner, re-rank per owner, merge.
    std::vector<uint32_t> lists(nprobe);
    const uint32_t nl = all->Navigate(q, nprobe, 0, lists.data());
    CHECK(nl == nprobe);
    std::map<uint32_t, std::vector<uint32_t>> by_node;  // 0 = left, 1 = right
    for (uint32_t i = 0; i < nl; ++i) by_node[man.list_part[lists[i]] < 2 ? 0 : 1].push_back(lists[i]);
    std::map<uint32_t, float> merged;  // id -> exact distance (dedup across nodes)
    for (auto& [node, ls] : by_node) {
      NodeEngine* e = node == 0 ? left.get() : right.get();
      std::vector<uint32_t> cand(4096);
      std::vector<float> pqd(4096);
      FilterStats fs;
      const uint32_t nc = e->Filter(0, q, ls.data(), nullptr, static_cast<uint32_t>(ls.size()), 4096,
                                    cand.data(), pqd.data(), &fs);
      CHECK(nc == fs.unique);
      for (uint32_t i = 1; i < nc; ++i)
        CHECK(pqd[i - 1] < pqd[i] || (pqd[i - 1] == pqd[i] && cand[i - 1] < cand[i]));
      std::vector<uint32_t> rid(k);
      std::vector<float> rd(k);
      RerankStats rs;
      const uint32_t nr = e->Rerank(1, q, cand.data(), nc, k, ls.data(), nullptr,
                                    static_cast<uint32_t>(ls.size()), rid.data(), rd.data(), &rs);
      for (uint32_t i = 0; i < nr; ++i) merged[rid[i]] = rd[i];
    }
    Result dist;
    for (auto& [id, dd] : merged) dist.emplace_back(dd, id);
    std::sort(dist.begin(), dist.end());
    if (dist.size() > k) dist.resize(k);
    CHECK(dist == oracle);
  }

  // Residency errors and eviction.
  std::vector<uint32_t> lists(4);
  const uint32_t nl = all->Navigate(&f.queries[0], 4, 0, lists.data());
  CHECK(nl == 4);
  bool not_resident = false, no_graph = false;
  CHECK(all->EvictPartition(man.list_part[lists[0]]));
  CHECK(!all->EvictPartition(man.list_part[lists[0]]));
  try {
    std::vector<uint32_t> ids(10);
    std::vector<float> d(10);
    FilterStats fs;
    all->Filter(0, &f.queries[0], lists.data(), nullptr, nl, 10, ids.data(), d.data(), &fs);
  } catch (const NotResidentError&) {
    not_resident = true;
  }
  CHECK(not_resident);
  try {
    left->Navigate(&f.queries[0], 4, 0, lists.data());
  } catch (const NoGraphError&) {
    no_graph = true;
  }
  CHECK(no_graph);
  CHECK(all->ResidentPartitions().size() == 3);
}

// A partition can be resident at several versions (U14): FILTER and RERANK name the version
// their query's epoch sees, loading a version replaces only that version, and an eviction drops
// every version.
void TestPartitionVersions() {
  Fixture& f = GetFixture();
  auto node = OpenNode(f, {0, 1, 2, 3}, true);  // every partition at version 0
  PartitionManifest man = PartitionManifest::Load(f.parts);
  const float* q = &f.queries[0];
  std::vector<uint32_t> lists(8);
  const uint32_t nl = node->Navigate(q, 8, 0, lists.data());
  CHECK(nl == 8);
  const uint32_t p = man.list_part[lists[0]];
  std::vector<uint32_t> mine;  // the probed lists of partition p
  for (uint32_t i = 0; i < nl; ++i)
    if (man.list_part[lists[i]] == p) mine.push_back(lists[i]);
  const uint32_t nm = static_cast<uint32_t>(mine.size());
  auto filter = [&](const std::vector<uint32_t>* versions, std::vector<uint32_t>* ids) {
    ids->assign(200, 0);
    std::vector<float> d(200);
    FilterStats fs;
    const uint32_t n = node->Filter(0, q, mine.data(), versions ? versions->data() : nullptr, nm,
                                    200, ids->data(), d.data(), &fs);
    ids->resize(n);
  };
  auto versions_of = [&](uint32_t part) {
    std::vector<uint32_t> vs;
    for (const auto& [pp, v] : node->ResidentVersions())
      if (pp == part) vs.push_back(v);
    return vs;
  };
  const std::vector<uint32_t> v0(nm, 0), v1(nm, 1);
  std::vector<uint32_t> at0, at1, newest;
  filter(&v0, &at0);
  CHECK(!at0.empty());
  bool not_resident = false;
  try {
    filter(&v1, &at1);
  } catch (const NotResidentError&) {
    not_resident = true;
  }
  CHECK(not_resident);

  // Version 1 next to version 0 (the same lists here): both serve, and no version means the
  // newest one.
  const std::string seg = JoinPath(f.parts, partfiles::SegmentName(p));
  node->LoadPartition(p, seg, PQSource::kPresent, 1);
  filter(&v1, &at1);
  filter(nullptr, &newest);
  CHECK(at1 == at0 && newest == at0);
  filter(&v0, &at0);
  CHECK(at0 == at1);
  CHECK((versions_of(p) == std::vector<uint32_t>{0, 1}));
  // Loading a version again replaces it; RERANK takes the versions too.
  node->LoadPartition(p, seg, PQSource::kPresent, 1);
  CHECK((versions_of(p) == std::vector<uint32_t>{0, 1}));
  {
    std::vector<uint32_t> out(10);
    std::vector<float> d(10);
    RerankStats rs;
    CHECK(node->Rerank(0, q, at1.data(), static_cast<uint32_t>(at1.size()), 10, mine.data(),
                       v1.data(), nm, out.data(), d.data(), &rs) > 0);
  }
  // An eviction drops every version.
  CHECK(node->EvictPartition(p));
  CHECK(versions_of(p).empty());
  const auto res = node->ResidentPartitions();
  CHECK(std::find(res.begin(), res.end(), p) == res.end());
}

// Inserted vectors (U14). ASSIGN routes a vector the way the build did (the same lists and
// the same PQ code); the ID and location spaces leave room for inserts; RAW_ADD serves inserted
// vectors from memory at once, writes them only while update writes are not paused, and holds
// the sender back when its buffer is full.
void TestInsertedVectors() {
  Fixture& f = GetFixture();
  const uint64_t n = f.base.size() / f.dim;
  const PartitionManifest man = PartitionManifest::Load(f.parts);
  auto open = [&](bool full, uint64_t buffer) {
    NodeOptions o;
    o.index_dir = f.index;
    o.partitions_dir = f.parts;
    o.num_workers = 2;
    o.max_nprobe = 64;
    o.max_rerank = 4096;
    o.direct_io = false;
    o.max_vectors = n + 64;
    o.max_pages = man.raw.num_pages + 4;
    o.update_buffer_bytes = buffer;
    auto e = NodeEngine::Open(o);
    if (full) {
      e->LoadGraph(JoinPath(f.index, files::kGraph));
      for (uint32_t p = 0; p < f.num_parts; ++p)
        e->LoadPartition(p, JoinPath(f.parts, partfiles::SegmentName(p)), PQSource::kIndex);
    }
    return e;
  };
  auto node = open(true, 256u << 20);
  CHECK(node->id_capacity() == n + 64);
  const uint64_t space0 = man.raw.locations();
  CHECK(node->raw_stats(false).locations == space0 + 4ull * man.raw.vectors_per_page);

  // ASSIGN on the index's own vectors gives back what the build gave them.
  const uint32_t r = node->assign_replicas(), m = node->pq_m(), k = 300;
  std::vector<uint32_t> lists(static_cast<size_t>(k) * r);
  std::vector<uint8_t> codes(static_cast<size_t>(k) * m);
  node->Assign(f.base.data(), k, lists.data(), codes.data());
  const PostingLists pl = PostingLists::Load(JoinPath(f.index, files::kPostings));
  std::vector<std::vector<uint32_t>> built(k);
  for (uint32_t c = 0; c < pl.num_lists(); ++c)
    for (uint32_t j = 0; j < pl.Size(c); ++j)
      if (pl.List(c)[j] < k) built[pl.List(c)[j]].push_back(c);
  uint32_t same = 0;
  for (uint32_t i = 0; i < k; ++i) {
    std::vector<uint32_t> got;
    for (uint32_t j = 0; j < r; ++j)
      if (lists[i * r + j] != kInvalidId) got.push_back(lists[i * r + j]);
    std::sort(got.begin(), got.end());
    if (got == built[i]) ++same;
  }
  std::printf("    ASSIGN: %u of %u vectors get the build's lists\n", same, k);
  CHECK(same == k);
  std::vector<uint8_t> stored(codes.size());
  {
    std::FILE* pf = std::fopen(JoinPath(f.index, files::kPQCodes).c_str(), "rb");
    CHECK(pf != nullptr);
    CHECK(std::fseek(pf, 16, SEEK_SET) == 0);
    CHECK(std::fread(stored.data(), 1, stored.size(), pf) == stored.size());
    std::fclose(pf);
  }
  CHECK(codes == stored);

  // New IDs past the index's vectors take PQ codes; one past the ID space does not.
  std::vector<uint32_t> new_ids = {static_cast<uint32_t>(n), static_cast<uint32_t>(n + 1)};
  CHECK(node->PQPut(new_ids.data(), 2, codes.data()).installed == 2);
  bool refused = false;
  try {
    const uint32_t far = static_cast<uint32_t>(n + 64);
    node->PQPut(&far, 1, codes.data());
  } catch (const std::exception&) {
    refused = true;
  }
  CHECK(refused);

  // Inserted vectors at new locations: served at once, written only once writes resume.
  const uint32_t vb = node->vec_bytes();
  std::vector<uint32_t> locs = {static_cast<uint32_t>(space0), static_cast<uint32_t>(space0 + 1),
                                static_cast<uint32_t>(space0 + 2)};
  const uint8_t* vecs = reinterpret_cast<const uint8_t*>(f.base.data());
  node->PauseUpdateWrites(true);
  CHECK(node->RawAdd(locs.data(), locs.size(), vecs).installed == 3);
  CHECK(node->RawAdd(locs.data(), 1, vecs).skipped == 1);
  std::vector<uint8_t> out(locs.size() * vb);
  node->RawGet(locs.data(), locs.size(), out.data());
  CHECK(std::memcmp(out.data(), vecs, out.size()) == 0);
  CHECK(node->RawAbsent(locs.data(), locs.size()).empty());
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK(node->fetch_stats().added_queued == 3 && node->fetch_stats().added_written == 0);
  node->PauseUpdateWrites(false);
  for (int i = 0; i < 500 && node->fetch_stats().added_written < 3; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK(node->fetch_stats().added_written == 3 && node->fetch_stats().added_queued == 0);
  CHECK(node->raw_stats(false).added == 3);
  std::fill(out.begin(), out.end(), 0);
  node->RawGet(locs.data(), locs.size(), out.data());
  CHECK(std::memcmp(out.data(), vecs, out.size()) == 0);
  refused = false;
  try {
    const uint32_t far = static_cast<uint32_t>(space0 + 4ull * man.raw.vectors_per_page);
    node->RawAdd(&far, 1, vecs);
  } catch (const std::exception&) {
    refused = true;
  }
  CHECK(refused);

  // Backpressure: with room for 4 vectors and writes paused, a fifth waits for the writer.
  auto small = open(false, 4ull * vb);
  small->PauseUpdateWrites(true);
  std::vector<uint32_t> five = {static_cast<uint32_t>(space0), static_cast<uint32_t>(space0 + 1),
                                static_cast<uint32_t>(space0 + 2), static_cast<uint32_t>(space0 + 3),
                                static_cast<uint32_t>(space0 + 4)};
  CHECK(small->RawAdd(five.data(), 4, vecs).installed == 4);
  std::atomic<bool> done{false};
  std::thread t([&] {
    small->RawAdd(&five[4], 1, vecs + 4 * vb);
    done = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  CHECK(!done);
  small->PauseUpdateWrites(false);
  t.join();
  CHECK(done);
}

// An update batch on one node (U14): StageVersions builds each partition's next version from
// the base one (inserts in, deletes out) next to it, all or nothing; the base version keeps
// serving; dropping it and forgetting the deleted vectors frees their codes; a version saved
// as a segment loads elsewhere.
void TestStageVersions() {
  Fixture& f = GetFixture();
  const uint64_t n = f.base.size() / f.dim;
  const PartitionManifest man = PartitionManifest::Load(f.parts);
  NodeOptions o;
  o.index_dir = f.index;
  o.partitions_dir = f.parts;
  o.num_workers = 2;
  o.max_nprobe = 64;
  o.max_rerank = 4096;
  o.direct_io = false;
  o.max_vectors = n + 64;
  o.max_pages = man.raw.num_pages + 4;
  o.max_list_len = man.max_list_len + 16;
  auto node = NodeEngine::Open(o);
  node->SetNodes(1, {});  // ReadSegment names this node as the holder of what it holds
  node->LoadGraph(JoinPath(f.index, files::kGraph));
  for (uint32_t p = 0; p < f.num_parts; ++p)
    node->LoadPartition(p, JoinPath(f.parts, partfiles::SegmentName(p)), PQSource::kIndex);
  const float* q = &f.queries[0];
  auto search = [&](uint32_t* top) {
    SearchParams sp;
    sp.k = 10;
    sp.nprobe = 16;
    sp.rerank = 4096;
    sp.rr.heuristic = false;
    std::vector<uint32_t> ids(10);
    std::vector<float> d(10);
    QueryStats qs;
    node->SearchLocal(0, q, sp, ids.data(), d.data(), &qs);
    *top = ids[0];
    return std::vector<uint32_t>(ids.begin(), ids.end());
  };
  uint32_t top0 = 0;
  const std::vector<uint32_t> before = search(&top0);

  // The batch: the query itself as a new vector, and the old top answer deleted.
  const uint32_t r = node->assign_replicas(), m = node->pq_m();
  std::vector<uint32_t> lists(r);
  std::vector<uint8_t> code(m);
  node->Assign(q, 1, lists.data(), code.data());
  const uint32_t id = static_cast<uint32_t>(n), loc = static_cast<uint32_t>(man.raw.locations());
  std::vector<uint32_t> al, ai, ac;
  for (uint32_t c : lists)
    if (c != kInvalidId) {
      al.push_back(c);
      ai.push_back(id);
      ac.push_back(loc);
    }
  std::vector<VersionStage> parts;
  for (uint32_t p = 0; p < f.num_parts; ++p) parts.push_back({p, 0, 1});
  const uint32_t del = top0;

  // Refused, and nothing changes: the new vector's code and raw vector are not here yet.
  bool refused = false;
  try {
    node->StageVersions(parts, al.data(), ai.data(), ac.data(), al.size(), &del, 1);
  } catch (const RawMissingError&) {
    refused = true;
  }
  CHECK(refused);
  CHECK(node->RawAdd(&loc, 1, reinterpret_cast<const uint8_t*>(q)).installed == 1);
  refused = false;
  try {
    node->StageVersions(parts, al.data(), ai.data(), ac.data(), al.size(), &del, 1);
  } catch (const PQMissingError&) {
    refused = true;
  }
  CHECK(refused);
  CHECK(node->ResidentVersions().size() == f.num_parts);  // still version 0 only
  CHECK(node->PQPut(&id, 1, code.data()).installed == 1);
  const auto res = node->StageVersions(parts, al.data(), ai.data(), ac.data(), al.size(), &del, 1);
  std::vector<uint32_t> changed;
  uint64_t added = 0, removed = 0;
  for (const auto& x : res) {
    if (x.changed) changed.push_back(x.partition);
    added += x.added;
    removed += x.removed;
  }
  CHECK(!changed.empty() && added == al.size() && removed > 0);
  CHECK(node->ResidentVersions().size() == f.num_parts + changed.size());

  // Version 0 still answers as before; version 1 has the insert and not the deleted vector.
  std::vector<uint32_t> probe(16);
  const uint32_t np = node->Navigate(q, 16, 0, probe.data());
  auto filter = [&](uint32_t v, std::vector<uint32_t>* out) {
    std::vector<uint32_t> vs(np);
    for (uint32_t i = 0; i < np; ++i) {
      const uint32_t p = man.list_part[probe[i]];
      vs[i] = std::find(changed.begin(), changed.end(), p) != changed.end() ? v : 0;
    }
    out->assign(4096, 0);
    std::vector<float> d(4096);
    FilterStats fs;
    out->resize(node->Filter(0, q, probe.data(), vs.data(), np, 4096, out->data(), d.data(), &fs));
  };
  std::vector<uint32_t> c0, c1;
  filter(0, &c0);
  filter(1, &c1);
  auto has = [](const std::vector<uint32_t>& v, uint32_t x) { return std::find(v.begin(), v.end(), x) != v.end(); };
  CHECK(has(c0, del) && !has(c0, id));
  CHECK(!has(c1, del) && has(c1, id));
  uint32_t top1 = 0;
  const std::vector<uint32_t> after = search(&top1);  // the newest versions
  CHECK(top1 == id && !has(after, del) && after != before);

  // Version 1 as a next owner gets it, from this node's memory: the batch's lists, every posting
  // naming this node, which holds every vector.
  const uint32_t p0 = changed[0];
  const ListSegment back = ServedSegment(node.get(), p0, 1);
  CHECK(back.partition == p0 && std::find(back.ids.begin(), back.ids.end(), del) == back.ids.end());
  CHECK(std::all_of(back.holders.begin(), back.holders.end(), [](uint16_t h) { return h == 1; }));
  CHECK(Throws([&] { ServedSegment(node.get(), p0, 2); }));

  // A node without room for a list that long refuses the segment at load, before it changes
  // anything (here: one list grown past the build's longest, on a node at the build's limit).
  ListSegment longer = back;
  longer.holders.clear();
  const uint64_t grow = man.max_list_len + 1 - (longer.offsets[1] - longer.offsets[0]);
  longer.ids.insert(longer.ids.begin() + longer.offsets[1], grow, longer.ids[longer.offsets[0]]);
  longer.locs.insert(longer.locs.begin() + longer.offsets[1], grow, longer.locs[longer.offsets[0]]);
  for (size_t i = 1; i < longer.offsets.size(); ++i) longer.offsets[i] += grow;
  const std::string long_path = JoinPath(TempDir(), "longer.seg");
  longer.Save(long_path);
  NodeOptions tight = o;
  tight.max_list_len = 0;  // the manifest's
  auto small = NodeEngine::Open(tight);
  refused = false;
  try {
    small->LoadPartition(p0, long_path, PQSource::kIndex);
  } catch (const std::exception& e) {
    refused = std::string(e.what()).find("--max-list-len") != std::string::npos;
  }
  CHECK(refused && small->ResidentVersions().empty() && small->pq_stats().resident == 0);
  // So does one receiving it from its owner, at the offsets, before a posting comes; and what it
  // had received is given up.
  std::vector<uint8_t> image(SegmentImageSize(longer));
  ReadSegmentImage(longer, 0, image.size(), image.data(), [](size_t, size_t k, uint16_t* h) { std::fill(h, h + k, 1); });
  refused = false;
  try {
    small->PutSegment(p0, 1, 0, image.data(), image.size());
  } catch (const std::exception& e) {
    refused = std::string(e.what()).find("--max-list-len") != std::string::npos;
  }
  CHECK(refused && Throws([&] { small->InstallSegment(p0, 1); }));

  // Reclaim, in the controller's order. The deleted vector is marked first: version 0 still
  // names it, so its code stays for the old epoch's queries. Then version 0 of the changed
  // partitions goes, and the code goes with its last reference -- freed, never cached. Without
  // the deleted flag a code that a version names is left alone (the inserted one here).
  CHECK(node->ForgetVectors(&id, 1, false) == 0 && node->pq_stats().deleted == 0);
  const PQStats pq0 = node->pq_stats();
  CHECK(node->ForgetVectors(&del, 1, true) == 0 && node->pq_stats().deleted == 1);
  for (uint32_t p : changed) CHECK(node->DropVersion(p, 0) && !node->DropVersion(p, 0));
  CHECK(node->ResidentVersions().size() == f.num_parts);
  const PQStats pq1 = node->pq_stats();
  CHECK(pq1.deleted == 0 && pq1.cached == pq0.cached && pq1.freed == pq0.freed + 1 &&
        pq1.resident == pq0.resident - 1);
  std::vector<uint8_t> gone(m);
  refused = false;
  try {
    node->PQGet(&del, 1, gone.data());
  } catch (const PQMissingError&) {
    refused = true;
  }
  CHECK(refused);
  CHECK(node->ForgetVectors(&del, 1, true) == 0);
  uint32_t top2 = 0;
  CHECK(search(&top2) == after);

  // A posting may only name a list of a staged partition.
  std::vector<VersionStage> one = {{changed[0], 1, 2}};
  uint32_t other = kInvalidId;
  for (uint32_t c = 0; c < man.num_lists && other == kInvalidId; ++c)
    if (man.list_part[c] != changed[0]) other = c;
  refused = false;
  try {
    node->StageVersions(one, &other, &id, &loc, 1, nullptr, 0);
  } catch (const std::exception&) {
    refused = true;
  }
  CHECK(refused);
}

// Concurrent Puts, as a staging's PQ_PUTs from several sources run: each ID is installed once,
// by whichever Put claims it first, and skipped by the others; every code is the one sent; the
// accounting adds up; a reader never finds a slot before its code is whole. With room for only
// half the codes, a Put that does not fit installs nothing -- but what it installed before it
// took over the claims of another Put that failed -- and no ID stays claimed.
void TestPQStoreConcurrentPuts() {
  constexpr uint32_t kIds = 20000, kM = 8;
  constexpr int kWriters = 8;
  auto code = [](uint32_t id, uint32_t j) { return static_cast<uint8_t>(id * 7 + j * 13); };
  std::vector<std::vector<uint32_t>> lists(kWriters);  // each a random third of the IDs, shuffled
  std::mt19937 rng(5);
  for (auto& l : lists) {
    for (uint32_t id = 0; id < kIds; ++id)
      if (rng() % 3 == 0) l.push_back(id);
    std::shuffle(l.begin(), l.end(), rng);
  }
  std::set<uint32_t> distinct;
  for (const auto& l : lists) distinct.insert(l.begin(), l.end());
  // Writers put their lists in batches of 500, a reader Gets random IDs throughout. Returns the
  // codes installed, the IDs offered, the Puts refused for capacity, the codes read wrong.
  struct Result {
    uint64_t installed = 0, offered = 0, refused = 0, wrong = 0, unsorted = 0, mirrored = 0;
  };
  auto run = [&](PQStore& s) {
    std::atomic<uint64_t> installed{0}, offered{0}, refused{0}, wrong{0}, unsorted{0}, mirrored{0};
    s.SetMirror([&](const uint32_t* slots, uint32_t n, const uint8_t*) {
      if (!std::is_sorted(slots, slots + n)) ++unsorted;
      mirrored += n;
    });
    std::atomic<bool> done{false};
    std::thread reader([&] {
      std::vector<uint8_t> out(kM);
      std::mt19937 r(9);
      while (!done) {
        const uint32_t id = static_cast<uint32_t>(r() % kIds);
        try {
          s.Get(&id, 1, out.data());
          for (uint32_t j = 0; j < kM; ++j)
            if (out[j] != code(id, j)) ++wrong;
        } catch (const PQMissingError&) {
        }
      }
    });
    std::vector<std::thread> writers;
    for (int w = 0; w < kWriters; ++w)
      writers.emplace_back([&, w] {
        const auto& l = lists[w];
        std::vector<uint8_t> c;
        for (size_t lo = 0; lo < l.size(); lo += 500) {
          const size_t n = std::min<size_t>(500, l.size() - lo);
          c.resize(n * kM);
          for (size_t i = 0; i < n; ++i)
            for (uint32_t j = 0; j < kM; ++j) c[i * kM + j] = code(l[lo + i], j);
          try {
            installed += s.Put(l.data() + lo, n, c.data(), PQOrigin::kReceived);
            offered += n;
          } catch (const PQCapacityError&) {
            ++refused;
          }
        }
      });
    for (auto& t : writers) t.join();
    done = true;
    reader.join();
    s.SetMirror(nullptr);
    return Result{installed, offered, refused, wrong, unsorted, mirrored};
  };
  auto codes_right = [&](PQStore& s, uint64_t* present) {  // and no two IDs share a slot
    std::set<uint32_t> slots;
    std::vector<uint8_t> out(kM);
    bool right = true;
    for (uint32_t id = 0; id < kIds; ++id) {
      const uint32_t slot = s.SlotOf(id);
      if (slot == PQStore::kNoSlot) continue;
      slots.insert(slot);
      s.Get(&id, 1, out.data());
      for (uint32_t j = 0; j < kM; ++j) right = right && out[j] == code(id, j);
    }
    *present = slots.size();
    return right;
  };

  PQStore s(kIds, kM, kIds);
  const Result r = run(s);
  PQStats st = s.Stats();
  uint64_t present = 0;
  CHECK(r.refused == 0 && r.installed == distinct.size() && r.mirrored == distinct.size());
  CHECK(st.resident == distinct.size() && st.staged == distinct.size() && st.received == distinct.size() &&
        st.skipped == r.offered - distinct.size());
  CHECK(r.wrong == 0 && r.unsorted == 0);
  CHECK(codes_right(s, &present) && present == distinct.size());

  PQStore half(kIds, kM, distinct.size() / 2);
  const Result h = run(half);
  st = half.Stats();
  CHECK(h.refused > 0 && h.installed <= st.resident && st.received == st.resident && h.mirrored == st.resident &&
        h.wrong == 0);
  CHECK(codes_right(half, &present) && present == st.resident);
  // Every refused ID went back to absent: once the staged codes are released, all of them fit
  // again, one Put at a time (a Put would wait forever for an ID left claimed).
  CHECK(half.ReleaseStaged() == st.resident && half.Stats().resident == 0);
  std::vector<uint32_t> some(distinct.begin(), distinct.end());
  some.resize(half.capacity());
  std::vector<uint8_t> c(some.size() * kM);
  for (size_t i = 0; i < some.size(); ++i)
    for (uint32_t j = 0; j < kM; ++j) c[i * kM + j] = code(some[i], j);
  CHECK(half.Put(some.data(), some.size(), c.data(), PQOrigin::kReceived) == some.size());
}

// A Put that meets an ID another Put has claimed returns only once that code is here, since its
// caller references the codes next: a node that loads two partitions of a next generation at
// once, both lacking a code, failed now and then when the second load's Put skipped the code and
// its Ref came before the first load published it. The Put publishes its own codes before it
// waits, so no two Puts wait for each other; if the other Put fails, it installs the code itself.
void TestPQStoreClaims() {
  PQStore s(100, 2, 10);
  auto codes_of = [](const std::vector<uint32_t>& ids, uint8_t tag) {
    std::vector<uint8_t> c;
    for (uint32_t id : ids) {
      c.push_back(static_cast<uint8_t>(id));
      c.push_back(tag);
    }
    return c;
  };
  auto here = [&](uint32_t id) { return s.SlotOf(id) != PQStore::kNoSlot; };
  auto tag_of = [&](uint32_t id) {
    uint8_t out[2];
    s.Get(&id, 1, out);
    return out[1];
  };
  auto eventually = [](const std::function<bool()>& cond) {  // within 10 s
    for (int i = 0; i < 10000 && !cond(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return cond();
  };
  // The first Put of each case stops in the mirror -- its IDs claimed and their codes written,
  // not published -- until the gate opens, and then fails if told to.
  std::mutex mu;
  std::condition_variable cv;
  bool stopped = false, open = false, fail = false;
  int calls = 0;
  s.SetMirror([&](const uint32_t*, uint32_t, const uint8_t*) {
    std::unique_lock<std::mutex> l(mu);
    if (calls++ > 0) return;
    stopped = true;
    cv.notify_all();
    cv.wait(l, [&] { return open; });
    if (fail) throw std::runtime_error("device copy failed");
  });
  auto start_case = [&](bool fails) {
    std::lock_guard<std::mutex> l(mu);
    stopped = open = false;
    fail = fails;
    calls = 0;
  };
  auto until_stopped = [&] {
    std::unique_lock<std::mutex> l(mu);
    cv.wait(l, [&] { return stopped; });
  };
  auto open_gate = [&] {
    std::lock_guard<std::mutex> l(mu);
    open = true;
    cv.notify_all();
  };

  // A stops holding its claims on 1-3. B, given 3 and 4, publishes 4 and waits for 3.
  start_case(false);
  const std::vector<uint32_t> a = {1, 2, 3}, b = {3, 4};
  std::atomic<bool> b_done{false};
  size_t got_a = 0, got_b = 0;
  std::thread ta([&] { got_a = s.Put(a.data(), a.size(), codes_of(a, 1).data(), PQOrigin::kIndex); });
  until_stopped();
  std::thread tb([&] {
    got_b = s.Put(b.data(), b.size(), codes_of(b, 2).data(), PQOrigin::kIndex);
    b_done = true;
  });
  CHECK(eventually([&] { return here(4); }));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK(!b_done && !here(3));
  open_gate();
  ta.join();
  tb.join();
  CHECK(got_a == 3 && got_b == 1 && tag_of(3) == 1 && tag_of(4) == 2);
  std::vector<uint32_t> slots(b.size());
  s.Ref(b.data(), b.size(), slots.data());  // what B's caller does next
  PQStats st = s.Stats();
  CHECK(st.resident == 4 && st.live == 2 && st.skipped == 1 && st.from_index == 4);

  // C fails after D met its claim on 6: D installs 6 itself.
  start_case(true);
  const std::vector<uint32_t> c = {5, 6}, d = {6, 7};
  bool c_failed = false;
  size_t got_d = 0;
  std::thread tc([&] {
    try {
      s.Put(c.data(), c.size(), codes_of(c, 3).data(), PQOrigin::kIndex);
    } catch (const std::runtime_error&) {
      c_failed = true;
    }
  });
  until_stopped();
  std::thread td([&] { got_d = s.Put(d.data(), d.size(), codes_of(d, 4).data(), PQOrigin::kIndex); });
  CHECK(eventually([&] { return here(7); }));
  open_gate();
  tc.join();
  td.join();
  CHECK(c_failed && got_d == 2 && !here(5) && here(6) && tag_of(6) == 4);
  st = s.Stats();
  CHECK(st.resident == 6 && st.skipped == 1 && st.from_index == 6);
  s.SetMirror(nullptr);
}

void TestPQStore() {
  PQStore s(100, 2, 5);  // IDs 0..99, 2-byte codes, room for 5 codes
  auto codes_of = [](const std::vector<uint32_t>& ids) {
    std::vector<uint8_t> c;
    for (uint32_t id : ids) {
      c.push_back(static_cast<uint8_t>(id));
      c.push_back(static_cast<uint8_t>(id * 3));
    }
    return c;
  };
  auto throws_capacity = [&](const std::vector<uint32_t>& ids) {
    try {
      s.Put(ids.data(), ids.size(), codes_of(ids).data(), PQOrigin::kReceived);
    } catch (const PQCapacityError&) {
      return true;
    }
    return false;
  };
  std::vector<uint32_t> mirrored;
  std::vector<uint8_t> mirrored_codes;
  s.SetMirror([&](const uint32_t* slots, uint32_t n, const uint8_t* codes) {
    mirrored.assign(slots, slots + n);
    mirrored_codes.assign(codes, codes + size_t{n} * 2);
  });

  // New codes arrive staged; a repeated ID is installed once. The mirror gets them in slot
  // order, each its slot's code.
  const std::vector<uint32_t> a = {7, 3, 7, 9};
  CHECK((s.Missing(a.data(), a.size()) == std::vector<uint32_t>{3, 7, 9}));
  CHECK(s.Put(a.data(), a.size(), codes_of(a).data(), PQOrigin::kReceived) == 3);
  CHECK(mirrored.size() == 3 && std::is_sorted(mirrored.begin(), mirrored.end()));
  for (size_t j = 0; j < mirrored.size(); ++j)
    CHECK(std::memcmp(mirrored_codes.data() + j * 2, s.codes() + size_t{mirrored[j]} * 2, 2) == 0);
  PQStats st = s.Stats();
  CHECK(st.resident == 3 && st.staged == 3 && st.received == 3 && st.skipped == 1);
  CHECK(s.Missing(a.data(), a.size()).empty());

  // Nothing cached: 3 new codes do not fit in the 2 free slots, and nothing changes.
  const std::vector<uint32_t> b = {1, 2, 4, 3};
  CHECK(throws_capacity(b) && s.Stats().resident == 3 && s.Missing(b.data(), b.size()).size() == 3);

  // A mirror failure undoes the Put.
  s.SetMirror([](const uint32_t*, uint32_t, const uint8_t*) { throw std::runtime_error("device copy failed"); });
  const std::vector<uint32_t> one = {50};
  bool threw = false;
  try {
    s.Put(one.data(), 1, codes_of(one).data(), PQOrigin::kReceived);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw && s.Stats().resident == 3 && s.Missing(one.data(), 1).size() == 1);
  s.SetMirror(nullptr);

  // A segment references each vector it names once, with its location: two segments, both
  // naming 7, make 3 and 7 live. IDs out of order, or repeated, are refused with nothing changed.
  const std::vector<uint32_t> seg_a = {3, 7}, seg_b = {7}, locs_a = {30, 70}, locs_b = {70};
  const std::vector<uint32_t> repeated = {3, 3}, unordered = {7, 3};
  CHECK(Throws([&] { s.Ref(repeated.data(), 2, nullptr); }) && Throws([&] { s.Ref(unordered.data(), 2, nullptr); }));
  CHECK(s.Stats().live == 0);
  std::vector<uint32_t> slots_a(2), slots_b(1);
  s.Ref(seg_a.data(), seg_a.size(), slots_a.data(), locs_a.data());
  const std::vector<uint32_t> wrong_loc = {71};
  CHECK(Throws([&] { s.Ref(seg_b.data(), 1, slots_b.data(), wrong_loc.data()); }) && s.Stats().live == 2);
  s.Ref(seg_b.data(), seg_b.size(), slots_b.data(), locs_b.data());
  CHECK(slots_b[0] == slots_a[1] && slots_a[0] != slots_a[1]);
  CHECK(s.SlotOf(3) == slots_a[0] && s.SlotOf(7) == slots_a[1] && s.SlotOf(50) == PQStore::kNoSlot &&
        s.SlotOf(1000) == PQStore::kNoSlot);
  std::vector<uint32_t> where(3);
  const std::vector<uint32_t> asked = {7, 3, 9};  // 9 is here, named by no segment yet
  CHECK(s.Locate(asked.data(), 3, where.data()) == 1 && where[0] == 70 && where[1] == 30 &&
        where[2] == PQStore::kNoLoc);
  st = s.Stats();
  CHECK(st.live == 2 && st.staged == 1 && st.cached == 0);
  std::vector<uint8_t> out(4);
  const std::vector<uint32_t> g = {7, 3};
  s.Get(g.data(), g.size(), out.data());
  CHECK(out[0] == 7 && out[1] == 21 && out[2] == 3 && out[3] == 9);

  // A staging that did not load: the code installed for it (9) is freed.
  CHECK(s.ReleaseStaged() == 1 && s.Stats().resident == 2 && s.Stats().staged == 0);
  const std::vector<uint32_t> nine = {9};
  threw = false;
  try {
    s.Get(nine.data(), 1, out.data());
  } catch (const PQMissingError&) {
    threw = true;
  }
  CHECK(threw);
  threw = false;
  try {
    s.Ref(nine.data(), 1, nullptr);
  } catch (const PQMissingError&) {
    threw = true;
  }
  CHECK(threw);

  // A partition moving away leaves its codes cached, not freed (static dataset).
  s.Unref(slots_a.data(), slots_a.size());  // 3, and one of 7's two references
  st = s.Stats();
  CHECK(st.live == 1 && st.cached == 1 && st.resident == 2);
  s.Unref(slots_b.data(), slots_b.size());
  st = s.Stats();
  CHECK(st.live == 0 && st.cached == 2 && st.resident == 2 && st.freed == 1);
  const std::vector<uint32_t> both = {3, 7};
  CHECK(s.Missing(both.data(), both.size()).empty());

  // Cached codes make room only when needed: 3 free slots, 4 new codes -> one is dropped.
  const std::vector<uint32_t> four = {20, 21, 22, 23};
  CHECK(s.Put(four.data(), four.size(), codes_of(four).data(), PQOrigin::kReceived) == 4);
  st = s.Stats();
  CHECK(st.resident == 5 && st.staged == 4 && st.cached == 1 && st.evicted == 1);
  const auto gone = s.Missing(both.data(), both.size());
  CHECK(gone.size() == 1);
  const uint32_t kept = gone.empty() || gone[0] == 7 ? 3 : 7;

  // Live and staged codes are never dropped: 2 more codes need 2 slots, only 1 is cached.
  CHECK(throws_capacity({30, 31}) && s.Stats().resident == 5 && s.Stats().evicted == 1);

  // A staging protects the cached codes it needs: they cannot be dropped for its new codes.
  const std::vector<uint32_t> want = {kept, 40};
  CHECK((s.Reserve(want.data(), want.size()) == std::vector<uint32_t>{40}));
  st = s.Stats();
  CHECK(st.cached == 0 && st.staged == 5);
  CHECK(throws_capacity({40}) && s.Stats().resident == 5);

  // Rollback: the codes installed for the staging go, the protected one returns to the cache.
  CHECK(s.ReleaseStaged() == 4);
  st = s.Stats();
  CHECK(st.resident == 1 && st.cached == 1 && st.staged == 0);
  const std::vector<uint32_t> kept_v = {kept};
  s.Get(kept_v.data(), 1, out.data());
  CHECK(out[0] == kept && out[1] == static_cast<uint8_t>(kept * 3));

  // Freed slots are reused.
  const std::vector<uint32_t> idx = {10, 11, 12, 13};
  CHECK(s.Put(idx.data(), idx.size(), codes_of(idx).data(), PQOrigin::kIndex) == 4);
  const std::vector<uint32_t> thirteen = {13};
  s.Get(thirteen.data(), 1, out.data());
  CHECK(out[0] == 13 && out[1] == 39 && s.Stats().from_index == 4 && s.Stats().resident == 5);

  // Deleted vectors (U14) never leave a cached code. An unreferenced copy goes at once; a code
  // still named is marked and goes with its last reference, or when the staging protecting it
  // ends. Without the deleted flag only unreferenced copies go.
  const std::vector<uint32_t> ten_eleven = {10, 11};
  std::vector<uint32_t> te_slots(2);
  s.Ref(ten_eleven.data(), 2, te_slots.data());  // 10 and 11 live; 12 and 13 staged, never named
  const std::vector<uint32_t> unused = {kept, 10, 12};
  CHECK(s.Forget(unused.data(), unused.size(), false) == 1);  // the cached one only
  st = s.Stats();
  CHECK(st.deleted == 0 && st.resident == 4 && st.cached == 0);
  CHECK(s.Forget(ten_eleven.data(), 2, true) == 0);
  CHECK(s.Stats().deleted == 2 && s.Stats().live == 2);
  s.Unref(te_slots.data(), 1);  // 10's last reference: freed, not cached
  st = s.Stats();
  CHECK(st.deleted == 1 && st.cached == 0 && st.live == 1 && st.resident == 3);
  const std::vector<uint32_t> eleven = {11};
  CHECK(s.Reserve(eleven.data(), 1).empty());  // a staging claims 11 ...
  s.Unref(te_slots.data() + 1, 1);              // ... so it stays, staged, past its last reference
  st = s.Stats();
  CHECK(st.staged == 3 && st.deleted == 1 && st.resident == 3);
  CHECK(s.ReleaseStaged() == 3);  // 12 and 13 never named, and 11 deleted: none is cached
  st = s.Stats();
  CHECK(st.resident == 0 && st.cached == 0 && st.deleted == 0);
}

// Moving partitions between two NodeEngines the way an agent does: the lists from the source's
// memory (MoveSegment), PQMissing on the destination, PQGet on the source, PQPut, then
// InstallSegment.
void TestPQMigration() {
  Fixture& f = GetFixture();
  auto seg = [&](uint32_t p) { return JoinPath(f.parts, partfiles::SegmentName(p)); };
  auto distinct = [&](const std::vector<uint32_t>& parts) {
    std::vector<uint32_t> v;
    for (uint32_t p : parts) {
      const ListSegment s = ListSegment::Load(seg(p));
      v.insert(v.end(), s.ids.begin(), s.ids.end());
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
  };
  auto move_codes = [](NodeEngine* from, NodeEngine* to, const std::vector<uint32_t>& ids) {
    std::vector<uint8_t> c(ids.size() * from->pq_stats().m);
    from->PQGet(ids.data(), ids.size(), c.data());
    return to->PQPut(ids.data(), ids.size(), c.data());
  };

  auto src = OpenNode(f, {0, 1, 2}, true);  // bootstrapped from the index
  const auto d012 = distinct({0, 1, 2}), d12 = distinct({1, 2}), d1 = distinct({1});
  PQStats st = src->pq_stats();
  CHECK(st.resident == d012.size() && st.from_index == d012.size() && st.received == 0);
  size_t postings = 0;
  for (uint32_t p : {0u, 1u, 2u}) postings += ListSegment::Load(seg(p)).ids.size();
  CHECK(postings > d012.size());  // boundary replication: fewer codes than postings

  auto dst = OpenNode(f, {}, false);
  LinkPeers(dst.get(), 2, {{1, src.get()}});
  src->SetNodes(1, {});  // the source names itself as the holder of the vectors it holds
  bool threw = false;
  try {  // a segment file that records no holder: raw vectors missing, and nowhere to fetch them
    dst->LoadPartition(1, seg(1), PQSource::kPresent);
  } catch (const RawMissingError&) {
    threw = true;
  }
  CHECK(threw && dst->ResidentPartitions().empty() && dst->pq_stats().resident == 0);
  // From the source's memory: received, not resident. Without its PQ codes it does not load,
  // and stays received for another try; a segment not received cannot be listed.
  for (uint32_t p : {1u, 2u})
    CHECK(MoveSegment(src.get(), dst.get(), p) == SegmentImageSize(ListSegment::Load(seg(p))));
  threw = false;
  try {
    dst->InstallSegment(1, 0);
  } catch (const PQMissingError&) {
    threw = true;
  }
  CHECK(threw && dst->ResidentPartitions().empty() && dst->pq_stats().resident == 0 &&
        dst->raw_stats(true).pending == 0);
  CHECK(Throws([&] { dst->PQMissing({{{0, 0}}}); }) && Throws([&] { dst->PQMissing({{{1, 1}}}); }));

  // Two sources: the needs are split so that no code is fetched twice.
  const auto miss = dst->PQMissing({{{1, 0}}, {{2, 0}}});
  CHECK(miss.size() == 2 && miss[0] == d1 && miss[0].size() + miss[1].size() == d12.size());
  for (const auto& ids : miss) {
    const PQPutResult r = move_codes(src.get(), dst.get(), ids);
    CHECK(r.installed == ids.size() && r.skipped == 0);
  }
  CHECK(dst->pq_stats().staged == d12.size());
  dst->InstallSegment(1, 0);
  dst->InstallSegment(2, 0);
  CHECK(Throws([&] { dst->InstallSegment(1, 0); }));  // installed: no longer received
  st = dst->pq_stats();
  CHECK(st.resident == d12.size() && st.live == d12.size() && st.staged == 0 &&
        st.received == d12.size() && st.from_index == 0);
  // The lists as the build made them, every posting naming the source: none of the vectors is
  // here yet.
  for (uint32_t p : {1u, 2u}) {
    const ListSegment s = ListSegment::Load(seg(p));
    for (size_t i = 0; i < s.list_ids.size(); ++i) {
      const ListPostings lp = dst->GetList(s.list_ids[i], 0);
      CHECK(lp.ids == std::vector<uint32_t>(s.ids.begin() + s.offsets[i], s.ids.begin() + s.offsets[i + 1]));
      CHECK(std::all_of(lp.holders.begin(), lp.holders.end(), [](uint16_t h) { return h == 1; }));
    }
  }

  // Another partition later: only the codes the node lacks are listed.
  MoveSegment(src.get(), dst.get(), 0);
  const auto miss0 = dst->PQMissing({{{0, 0}}});
  CHECK(miss0[0].size() == d012.size() - d12.size());
  move_codes(src.get(), dst.get(), miss0[0]);
  dst->InstallSegment(0, 0);
  CHECK(dst->pq_stats().resident == d012.size());

  // Same PQ top-n as the source for every query (codes are addressed by slot on both nodes,
  // with different slots).
  PartitionManifest man = PartitionManifest::Load(f.parts);
  for (uint32_t qi = 0; qi < f.nq; ++qi) {
    const float* q = &f.queries[qi * f.dim];
    std::vector<uint32_t> lists(16), mine;
    const uint32_t nl = src->Navigate(q, 16, 0, lists.data());
    for (uint32_t i = 0; i < nl; ++i)
      if (man.list_part[lists[i]] <= 2) mine.push_back(lists[i]);
    std::vector<uint32_t> ia(200), ib(200);
    std::vector<float> da(200), db(200);
    FilterStats fa, fb;
    const uint32_t na = src->Filter(0, q, mine.data(), nullptr, static_cast<uint32_t>(mine.size()), 200,
                                    ia.data(), da.data(), &fa);
    const uint32_t nb = dst->Filter(0, q, mine.data(), nullptr, static_cast<uint32_t>(mine.size()), 200,
                                    ib.data(), db.data(), &fb);
    CHECK(na == nb && ia == ib && da == db);
  }

  // Evicting partition 0 keeps its codes: those only partition 0 named become cached.
  CHECK(dst->EvictPartition(0));
  st = dst->pq_stats();
  CHECK(st.resident == d012.size() && st.live == d12.size() &&
        st.cached == d012.size() - d12.size());
  // Bringing partition 0 back moves its lists and no PQ code.
  MoveSegment(src.get(), dst.get(), 0);
  CHECK(dst->PQMissing({{{0, 0}}})[0].empty());
  dst->InstallSegment(0, 0);
  st = dst->pq_stats();
  CHECK(st.live == d012.size() && st.cached == 0 && st.staged == 0 && st.received == d012.size());
  CHECK(dst->EvictPartition(0));

  // Aborted staging: the codes installed for it are freed, the cached codes it protected go
  // back to the cache, and the eviction that rolls it back drops the segment received.
  auto full = OpenNode(f, {0, 1, 2, 3}, false);
  full->SetNodes(3, {});
  MoveSegment(full.get(), dst.get(), 3);
  const auto miss3 = dst->PQMissing({{{3, 0}}});
  CHECK(!miss3[0].empty());
  const auto d3 = distinct({3});
  size_t claimed = 0;  // cached codes (named only by partition 0) that partition 3 also names
  for (uint32_t id : d3)
    if (std::binary_search(d012.begin(), d012.end(), id) &&
        !std::binary_search(d12.begin(), d12.end(), id))
      ++claimed;
  move_codes(full.get(), dst.get(), miss3[0]);
  CHECK(dst->pq_stats().staged == miss3[0].size() + claimed);
  CHECK(dst->PQReleaseStaged() == miss3[0].size());
  st = dst->pq_stats();
  CHECK(st.resident == d012.size() && st.staged == 0 && st.cached == d012.size() - d12.size());
  CHECK(!dst->EvictPartition(3) && Throws([&] { dst->PQMissing({{{3, 0}}}); }));

  // A node whose budget is smaller than a partition's vectors cannot load it.
  NodeOptions o;
  o.index_dir = f.index;
  o.partitions_dir = f.parts;
  o.max_nprobe = 64;
  o.max_rerank = 4096;
  o.direct_io = false;
  o.pq_capacity = d1.size() - 1;
  auto small = NodeEngine::Open(o);
  threw = false;
  try {
    small->LoadPartition(1, seg(1), PQSource::kIndex);
  } catch (const PQCapacityError&) {
    threw = true;
  }
  CHECK(threw && small->ResidentPartitions().empty() && small->pq_stats().resident == 0);
}

// Queries race evictions, agent-style stagings (the lists from another node's memory, PQMissing,
// PQGet on that node, PQPut, InstallSegment) and releases on a node whose PQ budget forces cached codes out and slots to be
// reused. Every Filter that succeeds must equal the answer of a node holding everything;
// afterwards exactly the codes of the resident partitions are live.
// Bootstrap's PQ codes in one pass (PQFromIndex): the codes the segments name that the node
// lacks, read from the index's file -- here a few codes a read, so that the pass crosses many
// reads and bit words -- and staged until their partitions load, which then read none: the
// codes a load a partition at a time copies. The codes held already are protected, not read; a
// staging that does not load frees what it installed.
void TestPQFromIndex() {
  Fixture& f = GetFixture();
  auto seg = [&](uint32_t p) { return JoinPath(f.parts, partfiles::SegmentName(p)); };
  std::vector<uint32_t> all;
  std::vector<std::string> segs;
  for (uint32_t p = 0; p < f.num_parts; ++p) {
    segs.push_back(seg(p));
    const ListSegment s = ListSegment::Load(segs.back());
    all.insert(all.end(), s.ids.begin(), s.ids.end());
  }
  std::sort(all.begin(), all.end());
  all.erase(std::unique(all.begin(), all.end()), all.end());
  auto ref = OpenNode(f, {0, 1, 2, 3}, false);  // a partition at a time
  NodeOptions o = ref->options();
  o.pq_read_bytes = 3 * ref->pq_stats().m;
  auto e = NodeEngine::Open(o);
  e->LoadPartition(3, seg(3), PQSource::kIndex);
  const uint64_t had = e->pq_stats().from_index;
  const PQPutResult r = e->PQFromIndex(segs);
  PQStats st = e->pq_stats();
  CHECK(had > 0 && r.installed == all.size() - had && r.skipped == 0 && st.from_index == all.size() &&
        st.staged == r.installed && st.resident == all.size());
  for (uint32_t p = 0; p < 3; ++p) e->LoadPartition(p, seg(p), PQSource::kIndex);
  st = e->pq_stats();
  CHECK(st.from_index == all.size() && st.live == all.size() && st.staged == 0);
  std::vector<uint8_t> a(all.size() * st.m), b(all.size() * st.m);
  e->PQGet(all.data(), all.size(), a.data());
  ref->PQGet(all.data(), all.size(), b.data());
  CHECK(a == b);
  CHECK(e->PQFromIndex(segs).installed == 0);
  auto g = NodeEngine::Open(o);
  const PQPutResult r1 = g->PQFromIndex({seg(1)});
  CHECK(r1.installed > 0 && g->pq_stats().staged == r1.installed);
  CHECK(g->PQReleaseStaged() == r1.installed && g->pq_stats().resident == 0);
}

// A snapshot of the PQ codes (PQStore::Save, Restore): every code held -- live, staged or
// cached -- in ID order, installed again into an empty store as staged codes, through the
// mirror. Refused before anything is installed: a file of another codebook or code size, more
// codes than the capacity, a vector outside the ID space, a store that holds codes already, a
// truncated or damaged file, and no snapshot at all.
void TestPQSnapshot() {
  auto codes_of = [](const std::vector<uint32_t>& ids) {
    std::vector<uint8_t> c;
    for (uint32_t id : ids)
      for (uint32_t j = 0; j < 4; ++j) c.push_back(static_cast<uint8_t>(id * 7 + j));
    return c;
  };
  const std::string dir = TempDir(), path = dir + "/pq.codes";
  const uint32_t crc = 0x5eed;
  PQStore s(100, 4, 8);
  const std::vector<uint32_t> named = {3, 7, 42}, staged = {99, 0};
  CHECK(s.Put(named.data(), named.size(), codes_of(named).data(), PQOrigin::kIndex) == 3);
  std::vector<uint32_t> named_slots(3);
  s.Ref(named.data(), named.size(), named_slots.data());
  CHECK(s.ReleaseStaged() == 0);
  s.Unref(named_slots.data() + 1, 1);  // 7
  CHECK(s.Put(staged.data(), staged.size(), codes_of(staged).data(), PQOrigin::kReceived) == 2);
  PQStats st = s.Stats();
  CHECK(st.live == 2 && st.cached == 1 && st.staged == 2);
  CHECK(s.Save(path, crc) == 5 && s.Save(path, crc) == 5);  // the second replaces the first
  const std::vector<uint8_t> file = ReadFile(path);
  CHECK(file.size() == 40 + 5 * (4 + 4));
  bool tmp_left = false;
  for (const auto& e : std::filesystem::directory_iterator(dir))
    tmp_left |= e.path().filename().string() != "pq.codes";
  CHECK(!tmp_left);

  const std::vector<uint32_t> want = {0, 3, 7, 42, 99};
  PQStore t(100, 4, 8);
  std::vector<uint32_t> mirrored;
  t.SetMirror([&](const uint32_t* slots, uint32_t n, const uint8_t*) {
    mirrored.insert(mirrored.end(), slots, slots + n);
  });
  CHECK(t.Restore(path, crc) == 5 && mirrored.size() == 5);
  st = t.Stats();
  CHECK(st.resident == 5 && st.staged == 5 && st.restored == 5 && st.from_index == 0 && st.received == 0);
  std::vector<uint8_t> got(want.size() * 4);
  t.Get(want.data(), want.size(), got.data());
  CHECK(got == codes_of(want));
  // A partition that names them makes them live, as after Put.
  t.Ref(want.data(), want.size(), nullptr);
  CHECK(t.Stats().live == 5);

  auto refused = [&](uint64_t ids, uint32_t m, uint64_t cap, const std::string& p, uint32_t c) {
    PQStore u(ids, m, cap);
    const bool threw = Throws([&] { u.Restore(p, c); });
    return threw && u.Stats().resident == 0;
  };
  CHECK(refused(100, 4, 8, path, crc + 1));                // another codebook
  CHECK(refused(100, 2, 8, path, crc));                    // another code size
  CHECK(refused(50, 4, 8, path, crc));                     // vector 99 outside the ID space
  CHECK(refused(100, 4, 8, dir + "/none.codes", crc));     // no file
  CHECK(Throws([&] { t.Restore(path, crc); }));            // a store with codes
  bool capacity = false;
  try {
    PQStore u(100, 4, 4);
    u.Restore(path, crc);
  } catch (const PQCapacityError&) {
    capacity = true;
  }
  CHECK(capacity);
  const std::string bad = dir + "/bad.codes";
  WriteFile(bad, file.data(), file.size() - 1);            // truncated
  CHECK(refused(100, 4, 8, bad, crc));
  std::vector<uint8_t> swapped = file;                     // IDs out of order
  std::swap_ranges(swapped.begin() + 40, swapped.begin() + 44, swapped.begin() + 44);
  WriteFile(bad, swapped.data(), swapped.size());
  CHECK(refused(100, 4, 8, bad, crc));
  std::vector<uint8_t> other = file;                       // no snapshot
  other[0] = 'X';
  WriteFile(bad, other.data(), other.size());
  CHECK(refused(100, 4, 8, bad, crc));

  // An empty store saves an empty snapshot.
  PQStore none(100, 4, 8), none2(100, 4, 8);
  CHECK(none.Save(bad, crc) == 0 && none2.Restore(bad, crc) == 0 && none2.Stats().resident == 0);
}

// A store without a host copy (the GPU backend, U15 under test): its codes are where the mirror
// puts them -- here a stand-in for device memory -- and Get and Save read them back through the
// reader. Concurrent Puts with Gets alongside: every code read is its vector's. A snapshot it
// saves restores into a store with a host copy and into one without, with the same codes. With
// room for 3 codes, cached ones make room and their slots take the new codes. No mirror: a Put
// is refused and installs nothing; a mirror failure undoes the Put.
void TestPQStoreNoHostCopy() {
  static constexpr uint32_t kIds = 4000, kM = 4;
  auto code = [](uint32_t id, uint32_t j) { return static_cast<uint8_t>(id * 5 + j * 11 + 1); };
  auto codes_of = [&](const std::vector<uint32_t>& ids) {
    std::vector<uint8_t> c;
    for (uint32_t id : ids)
      for (uint32_t j = 0; j < kM; ++j) c.push_back(code(id, j));
    return c;
  };
  struct Device {  // kM bytes per slot, written by the mirror, read by the reader
    std::vector<uint8_t> bytes;
    std::atomic<uint64_t> written{0};
  };
  auto attach = [&](PQStore& s, Device& d) {
    d.bytes.assign(s.capacity() * kM, 0);
    s.SetMirror([&d](const uint32_t* slots, uint32_t n, const uint8_t* codes) {
      for (uint32_t k = 0; k < n; ++k)
        std::memcpy(&d.bytes[size_t{slots[k]} * kM], codes + size_t{k} * kM, kM);
      d.written += n;
    });
    s.SetReader([&d](const uint32_t* slots, uint32_t n, uint8_t* out) {
      for (uint32_t k = 0; k < n; ++k)
        std::memcpy(out + size_t{k} * kM, &d.bytes[size_t{slots[k]} * kM], kM);
    });
  };
  auto right = [&](PQStore& s, const std::vector<uint32_t>& ids) {
    std::vector<uint8_t> got(ids.size() * kM);
    s.Get(ids.data(), ids.size(), got.data());
    return got == codes_of(ids);
  };
  const std::vector<uint32_t> five = {5};
  auto throwing = [](const uint32_t*, uint32_t, const uint8_t*) { throw std::runtime_error("device copy failed"); };

  {  // No mirror, or a failing one: nothing installed.
    PQStore s(kIds, kM, 10, /*host_copy=*/false);
    CHECK(s.codes() == nullptr);
    CHECK(Throws([&] { s.Put(five.data(), 1, codes_of(five).data(), PQOrigin::kReceived); }));
    CHECK(s.Stats().resident == 0 && s.SlotOf(5) == PQStore::kNoSlot);
    s.SetMirror(throwing);
    CHECK(Throws([&] { s.Put(five.data(), 1, codes_of(five).data(), PQOrigin::kReceived); }));
    CHECK(s.Stats().resident == 0 && s.SlotOf(5) == PQStore::kNoSlot);
  }

  // Four writers put half the IDs each, in batches of 300, while a reader Gets random IDs.
  PQStore s(kIds, kM, kIds, /*host_copy=*/false);
  Device dev;
  attach(s, dev);
  std::vector<std::vector<uint32_t>> lists(4);
  std::mt19937 rng(11);
  for (auto& l : lists) {
    for (uint32_t id = 0; id < kIds; ++id)
      if (rng() % 2 == 0) l.push_back(id);
    std::shuffle(l.begin(), l.end(), rng);
  }
  std::set<uint32_t> distinct;
  for (const auto& l : lists) distinct.insert(l.begin(), l.end());
  std::atomic<bool> done{false};
  std::atomic<uint64_t> wrong{0};
  std::thread reader([&] {
    std::mt19937 r(3);
    std::vector<uint8_t> out(kM);
    while (!done) {
      const uint32_t id = static_cast<uint32_t>(r() % kIds);
      try {
        s.Get(&id, 1, out.data());
        for (uint32_t j = 0; j < kM; ++j)
          if (out[j] != code(id, j)) ++wrong;
      } catch (const PQMissingError&) {
      }
    }
  });
  std::vector<std::thread> writers;
  for (const auto& l : lists)
    writers.emplace_back([&] {
      for (size_t lo = 0; lo < l.size(); lo += 300) {
        const std::vector<uint32_t> part(l.begin() + lo, l.begin() + std::min(l.size(), lo + 300));
        s.Put(part.data(), part.size(), codes_of(part).data(), PQOrigin::kReceived);
      }
    });
  for (auto& t : writers) t.join();
  done = true;
  reader.join();
  const std::vector<uint32_t> all(distinct.begin(), distinct.end());
  CHECK(wrong == 0 && s.Stats().resident == all.size() && dev.written == all.size());
  CHECK(right(s, all));

  const std::string dir = TempDir(), path = dir + "/pq.codes";
  CHECK(s.Save(path, 7) == all.size());
  PQStore with(kIds, kM, kIds);
  CHECK(with.Restore(path, 7) == all.size() && right(with, all));
  PQStore without(kIds, kM, kIds, /*host_copy=*/false);
  Device dev2;
  attach(without, dev2);
  CHECK(without.Restore(path, 7) == all.size() && right(without, all) && dev2.written == all.size());

  // 10, 20, 30 take slots 0-2 and become cached; 40 and 50 evict 10 and 20 and take their slots.
  PQStore small(kIds, kM, 3, /*host_copy=*/false);
  Device dev3;
  attach(small, dev3);
  const std::vector<uint32_t> first = {10, 20, 30}, next = {40, 50}, kept = {30};
  CHECK(small.Put(first.data(), first.size(), codes_of(first).data(), PQOrigin::kReceived) == 3);
  std::vector<uint32_t> slots(3);
  small.Ref(first.data(), first.size(), slots.data());
  small.Unref(slots.data(), slots.size());
  CHECK(small.Put(next.data(), next.size(), codes_of(next).data(), PQOrigin::kReceived) == 2);
  CHECK(small.Stats().evicted == 2 && small.SlotOf(10) == PQStore::kNoSlot && small.SlotOf(20) == PQStore::kNoSlot);
  CHECK(right(small, next) && right(small, kept));
}

// The GPU filter's codes in device memory, the node's only copy (U15, under test): StoreCodes
// puts codes into slots and LoadCodes reads them back, in another order, across StoreCodes'
// batches of 64K codes; a slot past the buffer is refused. Skipped without a GPU.
void TestGpuCodes() {
  if (!GpuFilterAvailable()) {
    std::printf("    no GPU: skipped\n");
    return;
  }
  constexpr uint32_t kDim = 16, kM = 8;
  constexpr uint64_t kCap = 200000;
  const PQCodebook cb(kDim, kM);
  FilterConfig fc;
  fc.num_workers = 1;
  fc.max_candidates = 64;
  fc.max_topn = 8;
  fc.slot_addressed = true;
  auto f = CreateGpuFilter(cb, nullptr, kCap, fc);
  auto code = [](uint32_t slot, uint32_t j) { return static_cast<uint8_t>(slot * 3 + j * 7); };
  std::vector<uint32_t> slots;  // every other slot: 100K, in two calls
  for (uint32_t s = 0; s < kCap; s += 2) slots.push_back(s);
  std::vector<uint8_t> codes(slots.size() * kM);
  for (size_t k = 0; k < slots.size(); ++k)
    for (uint32_t j = 0; j < kM; ++j) codes[k * kM + j] = code(slots[k], j);
  const uint32_t half = static_cast<uint32_t>(slots.size() / 2);
  f->StoreCodes(slots.data(), half, codes.data());
  f->StoreCodes(slots.data() + half, static_cast<uint32_t>(slots.size()) - half, codes.data() + size_t{half} * kM);
  std::vector<uint32_t> ask(slots.rbegin(), slots.rend());
  ask.push_back(1);  // never written: zero
  std::vector<uint8_t> got(ask.size() * kM);
  f->LoadCodes(ask.data(), static_cast<uint32_t>(ask.size()), got.data());
  bool right = true;
  for (size_t k = 0; k + 1 < ask.size(); ++k)
    for (uint32_t j = 0; j < kM; ++j) right = right && got[k * kM + j] == code(ask[k], j);
  for (uint32_t j = 0; j < kM; ++j) right = right && got[(ask.size() - 1) * kM + j] == 0;
  CHECK(right);
  const uint32_t past = static_cast<uint32_t>(kCap);
  CHECK(Throws([&] { f->LoadCodes(&past, 1, got.data()); }));
  CHECK(Throws([&] { f->StoreCodes(&past, 1, codes.data()); }));
}

// A node started on a snapshot's PQ codes (NodeOptions::pq_file, PQSave) installs them at
// startup and never opens the index's pq_codes.bin -- here an index without one: a node opens
// it only when a bootstrap reads a code from it. Its PQFromIndex finds every code here, its
// partitions load with the codes of a node bootstrapped from the index, and it answers as that
// node does. More codes than its budget stop its start.
void TestNodePQSnapshot() {
  Fixture& f = GetFixture();
  auto seg = [&](uint32_t p) { return JoinPath(f.parts, partfiles::SegmentName(p)); };
  std::vector<std::string> segs;
  std::vector<uint32_t> all;
  for (uint32_t p = 0; p < f.num_parts; ++p) {
    segs.push_back(seg(p));
    const ListSegment s = ListSegment::Load(segs.back());
    all.insert(all.end(), s.ids.begin(), s.ids.end());
  }
  std::sort(all.begin(), all.end());
  all.erase(std::unique(all.begin(), all.end()), all.end());
  auto ref = OpenNode(f, {0, 1, 2, 3}, true);
  const std::string path = JoinPath(TempDir(), "pq.codes");
  CHECK(ref->PQSave(path) == all.size());

  // The index without its PQ codes.
  const std::string bare = TempDir();
  for (const auto& e : std::filesystem::directory_iterator(f.index))
    if (e.path().filename() != files::kPQCodes)
      CHECK(::symlink(e.path().c_str(), JoinPath(bare, e.path().filename().string()).c_str()) == 0);
  NodeOptions o = ref->options();
  o.index_dir = bare;
  {
    auto plain = NodeEngine::Open(o);  // starts: the file is opened at the first read
    CHECK(Throws([&] { plain->PQFromIndex(segs); }));
  }
  o.pq_file = path;
  NodeOptions small = o;
  small.pq_capacity = all.size() - 1;
  CHECK(Throws([&] { NodeEngine::Open(small); }));
  auto e = NodeEngine::Open(o);
  PQStats st = e->pq_stats();
  CHECK(st.restored == all.size() && st.resident == all.size() && st.staged == all.size() && st.from_index == 0);
  CHECK(e->PQFromIndex(segs).installed == 0);
  for (uint32_t p = 0; p < f.num_parts; ++p) e->LoadPartition(p, seg(p), PQSource::kIndex);
  e->LoadGraph(JoinPath(bare, files::kGraph));
  st = e->pq_stats();
  CHECK(st.live == all.size() && st.staged == 0 && st.from_index == 0);
  std::vector<uint8_t> a(all.size() * st.m), b(all.size() * st.m);
  e->PQGet(all.data(), all.size(), a.data());
  ref->PQGet(all.data(), all.size(), b.data());
  CHECK(a == b);
  bool same = true;
  for (uint32_t qi = 0; qi < f.nq; ++qi) {
    SearchParams sp;
    sp.k = 10;
    sp.nprobe = 16;
    sp.rerank = 400;
    sp.rr.heuristic = false;
    std::vector<uint32_t> ia(10), ib(10);
    std::vector<float> da(10), db(10);
    QueryStats qa, qb;
    const float* q = &f.queries[qi * f.dim];
    const uint32_t na = e->SearchLocal(0, q, sp, ia.data(), da.data(), &qa);
    const uint32_t nb = ref->SearchLocal(0, q, sp, ib.data(), db.data(), &qb);
    same = same && na == nb && na > 0 && ia == ib && da == db;
  }
  CHECK(same);
}

void TestPQEvictUnderLoad() {
  Fixture& f = GetFixture();
  auto seg = [&](uint32_t p) { return JoinPath(f.parts, partfiles::SegmentName(p)); };
  auto oracle = OpenNode(f, {0, 1, 2, 3}, true);
  std::vector<std::set<uint32_t>> ids_of(f.num_parts);
  for (uint32_t p = 0; p < f.num_parts; ++p) {
    const ListSegment s = ListSegment::Load(seg(p));
    ids_of[p].insert(s.ids.begin(), s.ids.end());
  }
  std::set<uint32_t> half = ids_of[0];
  half.insert(ids_of[1].begin(), ids_of[1].end());
  NodeOptions o;
  o.index_dir = f.index;
  o.partitions_dir = f.parts;
  o.num_workers = 2;
  o.max_nprobe = 64;
  o.max_rerank = 4096;
  o.direct_io = false;
  o.pq_capacity = half.size() + 200;  // about two of the four partitions fit
  auto node = NodeEngine::Open(o);
  LinkPeers(node.get(), 2, {{1, oracle.get()}});
  oracle->SetNodes(1, {});  // the source of the stagings below
  PartitionManifest man = PartitionManifest::Load(f.parts);
  std::vector<std::vector<uint32_t>> qlists(f.nq);
  for (uint32_t qi = 0; qi < f.nq; ++qi) {
    qlists[qi].resize(32);
    qlists[qi].resize(oracle->Navigate(&f.queries[qi * f.dim], 32, 0, qlists[qi].data()));
  }

  std::mutex oracle_mu;  // the oracle's worker 0 is shared by the query threads
  std::atomic<bool> stop{false};
  std::atomic<long> ok{0}, bad{0}, errors{0}, stagings{0};
  auto query_thread = [&](int wi) {
    std::mt19937 r(wi * 77 + 1);
    std::vector<uint32_t> ia(4096), ib(4096);
    std::vector<float> da(4096), db(4096);
    while (!stop.load()) {
      const uint32_t qi = r() % f.nq;
      const uint32_t mask = r() & 0xF;  // lists of a random subset of partitions
      std::vector<uint32_t> ls;
      for (uint32_t c : qlists[qi])
        if (mask & (1u << man.list_part[c])) ls.push_back(c);
      if (ls.empty()) continue;
      FilterStats fa, fb;
      uint32_t na = 0, nb = 0;
      try {
        na = node->Filter(wi, &f.queries[qi * f.dim], ls.data(), nullptr, static_cast<uint32_t>(ls.size()),
                          4096, ia.data(), da.data(), &fa);
      } catch (const NotResidentError&) {
        continue;
      } catch (const std::exception& e) {
        if (errors++ == 0) std::printf("    query error: %s\n", e.what());
        continue;
      }
      {
        std::lock_guard<std::mutex> l(oracle_mu);
        nb = oracle->Filter(0, &f.queries[qi * f.dim], ls.data(), nullptr, static_cast<uint32_t>(ls.size()),
                            4096, ib.data(), db.data(), &fb);
      }
      const bool same = na == nb && std::equal(ia.begin(), ia.begin() + na, ib.begin()) &&
                        std::equal(da.begin(), da.begin() + na, db.begin());
      (same ? ok : bad)++;
    }
  };
  std::vector<std::thread> threads;
  for (int w = 0; w < 2; ++w) threads.emplace_back(query_thread, w);

  std::mt19937 r(12345);
  const uint32_t m = oracle->pq_stats().m;
  long absent = 0;
  for (int op = 0; op < 400; ++op) {
    const uint32_t p = r() % f.num_parts;
    const int action = r() % 10;
    try {
      if (action < 4) {
        node->EvictPartition(p);
      } else if (action < 8) {  // agent-style staging, codes installed in reverse order
        MoveSegment(oracle.get(), node.get(), p);
        const auto miss = node->PQMissing({{{p, 0}}});
        std::vector<uint32_t> ids(miss[0].rbegin(), miss[0].rend());
        std::vector<uint8_t> codes(ids.size() * m);
        oracle->PQGet(ids.data(), ids.size(), codes.data());
        const size_t h = ids.size() / 2;
        node->PQPut(ids.data(), h, codes.data());
        node->PQPut(ids.data() + h, ids.size() - h, codes.data() + h * m);
        node->InstallSegment(p, 0);
        stagings++;
      } else if (action < 9) {
        node->LoadPartition(p, seg(p), PQSource::kIndex);
      } else {
        node->PQReleaseStaged();
      }
    } catch (const PQCapacityError&) {
      node->PQReleaseStaged();  // an aborted staging cleans up
    } catch (const PQMissingError& e) {
      // Cannot happen: the codes a staging counted as present are protected.
      if (absent++ == 0) std::printf("    %s\n", e.what());
    }
  }
  stop = true;
  for (auto& t : threads) t.join();

  node->PQReleaseStaged();
  std::set<uint32_t> want;
  for (uint32_t p : node->ResidentPartitions()) want.insert(ids_of[p].begin(), ids_of[p].end());
  const PQStats st = node->pq_stats();
  if (bad || errors || absent || st.live != want.size())
    std::printf("    %ld ok, %ld mismatches, %ld errors, %ld absent, %ld stagings; %llu live codes, "
                "want %zu\n", ok.load(), bad.load(), errors.load(), absent, stagings.load(),
                (unsigned long long)st.live, want.size());
  CHECK(bad == 0 && errors == 0 && absent == 0 && ok > 0 && stagings > 0);
  CHECK(st.live == want.size() && st.staged == 0 && st.resident == st.live + st.cached);
  CHECK(st.resident <= o.pq_capacity && st.evicted > 0);  // the budget forced cached codes out
}

// direct: installs write whole pages with O_DIRECT (reading back a page that already holds
// vectors); otherwise buffered writes of the vectors alone. cache_pages: a read cache of that many
// pages in front (fusion/raw_cache.h), which must change no answer: installs into pages it holds
// drop them, and with 2 pages it evicts as it goes.
void RawStoreCase(bool direct, uint32_t cache_pages = 0) {
  RawLayout L;
  L.vec_bytes = 1000;  // 4 per 4 KB page, 96 bytes unused at the end of each
  L.vectors_per_page = 4;
  L.num_pages = 5;  // 20 locations
  RawStore s("", L, direct);
  s.SetCache(static_cast<uint64_t>(cache_pages) * L.page_size);
  if (direct && !s.pages().direct()) std::printf("    no O_DIRECT in TMPDIR: buffered installs only\n");
  auto vec = [](uint32_t loc) {
    std::vector<uint8_t> v(1000);
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>(loc * 7 + i);
    return v;
  };
  auto vecs = [&](const std::vector<uint32_t>& locs) {
    std::vector<uint8_t> out;
    for (uint32_t l : locs) {
      const auto v = vec(l);
      out.insert(out.end(), v.begin(), v.end());
    }
    return out;
  };
  // A batch with a repeated location and a run across a page boundary (3 | 4 5).
  const std::vector<uint32_t> a = {9, 3, 9, 4, 5, 13};
  CHECK((s.Missing(a.data(), a.size()) == std::vector<uint32_t>{3, 4, 5, 9, 13}));
  CHECK(s.Put(a.data(), a.size(), vecs(a).data(), RawOrigin::kStreamed) == 5);
  RawStats st = s.Stats();
  CHECK(st.present == 5 && st.streamed == 5 && st.skipped == 1 && st.locations == 20 &&
        st.vec_bytes == 1000);
  CHECK(s.Missing(a.data(), a.size()).empty() && s.Present(13) && !s.Present(12));
  const std::vector<uint32_t> b = {4, 6};
  CHECK(s.Put(b.data(), b.size(), vecs(b).data(), RawOrigin::kFetched) == 1);
  CHECK(s.Stats().fetched == 1 && s.Stats().present == 6);
  // Get keeps the order asked for, repeats included.
  const std::vector<uint32_t> g = {13, 4, 13, 6, 3};
  std::vector<uint8_t> out(g.size() * 1000);
  s.Get(g.data(), g.size(), out.data());
  CHECK(out == vecs(g) && s.Stats().served == 5);
  bool threw = false;
  const std::vector<uint32_t> absent = {6, 7};
  try {
    s.Get(absent.data(), absent.size(), out.data());
  } catch (const RawMissingError&) {
    threw = true;
  }
  CHECK(threw && s.Stats().served == 5);
  threw = false;
  const std::vector<uint32_t> far = {20};
  try {
    s.Missing(far.data(), 1);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  // Re-ranking reads whole pages from the same file: page 1 holds locations 4, 5 and 6.
  auto reader = CachedPageReader(MakePageReader(s.pages(), IoBackend::kPread, 4), s.cache());
  AlignedBuffer page = AllocAligned(4096, 4096);
  const uint32_t one = 1;
  uint8_t* bufs[1] = {page.get()};
  reader->Read(&one, bufs, 1);
  for (uint32_t loc : {4u, 5u, 6u})
    CHECK(std::memcmp(page.get() + (loc - 4) * 1000, vec(loc).data(), 1000) == 0);
  // Installs one at a time into pages that already hold vectors keep those (a direct install
  // rewrites the whole page), and fill a page completely.
  for (uint32_t loc : {7u, 0u, 2u, 1u, 12u}) CHECK(s.Put(&loc, 1, vec(loc).data(), RawOrigin::kFetched) == 1);
  const std::vector<uint32_t> all = {0, 1, 2, 3, 4, 5, 6, 7, 9, 12, 13};
  std::vector<uint8_t> back(all.size() * 1000);
  s.Get(all.data(), all.size(), back.data());
  CHECK(back == vecs(all) && s.Stats().present == all.size());
  const uint32_t first = 0;
  reader->Read(&first, bufs, 1);
  for (uint32_t loc = 0; loc < 4; ++loc) CHECK(std::memcmp(page.get() + loc * 1000, vec(loc).data(), 1000) == 0);
  // CountAbsent: of 3, 7, 8, 11 and 19, the last three are not here.
  std::vector<uint64_t> mask(1, 0);
  for (uint32_t loc : {3u, 7u, 8u, 11u, 19u}) mask[0] |= uint64_t{1} << loc;
  CHECK(s.CountAbsent(mask) == 3);
  // With room for every page: the first Get read pages 0, 1 and 3 and kept them, re-ranking found
  // page 1 there; the installs dropped pages 1, 0 and 3, so the second Get read its 4 pages, and
  // re-ranking found page 0 there. Each install that dropped a page dropped it once.
  if (cache_pages >= L.num_pages) {
    const RawCacheStats cs = s.cache()->Stats();
    CHECK(cs.capacity == static_cast<uint64_t>(cache_pages) * L.page_size && cs.peer_misses == 7 &&
          cs.peer_hits == 0 && cs.hits == 2 && cs.misses == 0 && cs.dropped == 3 && cs.evicted == 0 &&
          cs.bytes == 4ull * L.page_size);
  } else if (cache_pages) {
    CHECK(s.cache()->Stats().bytes <= 2ull * L.page_size && s.cache()->Stats().evicted > 0);
  }
}

// A stream's installs write a page that holds nothing yet whole, and adjacent such pages in one
// write: runs longer than a write holds (256 pages), runs of pages named in part, single pages,
// and pages that hold a vector already (fetched before the stream, or streamed in an earlier
// request), which keep it. Every vector comes back, and a slot never installed stays empty.
void RawStoreRuns(bool direct) {
  RawLayout L;
  L.vec_bytes = 1000;
  L.vectors_per_page = 4;
  L.num_pages = 700;
  RawStore s("", L, direct);
  auto vec = [](uint32_t loc, uint8_t* out) {
    for (size_t i = 0; i < 1000; ++i) out[i] = static_cast<uint8_t>(loc * 11 + i * 3 + 1);
  };
  std::vector<uint32_t> here;
  auto put = [&](std::vector<uint32_t> locs, RawOrigin origin) {
    std::vector<uint8_t> vecs(locs.size() * 1000);
    for (size_t i = 0; i < locs.size(); ++i) vec(locs[i], vecs.data() + i * 1000);
    CHECK(s.Put(locs.data(), locs.size(), vecs.data(), origin) == locs.size());
    here.insert(here.end(), locs.begin(), locs.end());
  };
  auto right = [&] {
    std::sort(here.begin(), here.end());
    std::vector<uint8_t> out(here.size() * 1000), ref(1000);
    s.Get(here.data(), here.size(), out.data());
    bool same = s.Stats().present == here.size();
    for (size_t i = 0; i < here.size(); ++i) {
      vec(here[i], ref.data());
      same &= std::memcmp(out.data() + i * 1000, ref.data(), 1000) == 0;
    }
    for (uint32_t loc = 0; loc < L.locations(); ++loc)
      same &= s.Present(loc) == std::binary_search(here.begin(), here.end(), loc);
    return same;
  };
  put({10 * 4 + 1, 300 * 4 + 3}, RawOrigin::kFetched);  // on pages the stream will write
  std::vector<uint32_t> stream;
  for (uint32_t page = 5; page < 15; ++page) {  // a run of pages named in part; page 10 holds a vector
    stream.push_back(page * 4);
    stream.push_back(page * 4 + 2);
  }
  for (uint32_t page = 100; page < 420; ++page)  // a run of 320 whole pages; page 300 holds a vector
    for (uint32_t slot = 0; slot < 4; ++slot)
      if (page != 300 || slot != 3) stream.push_back(page * 4 + slot);
  for (uint32_t page : {500u, 502u, 504u, 699u}) stream.push_back(page * 4 + 1);  // single pages
  put(stream, RawOrigin::kStreamed);
  CHECK(right());
  // The file itself, as re-ranking reads it: page 10 with the fetched vector between the two
  // streamed ones and nothing in its last slot; page 11, written whole, with nothing in the
  // slots the stream did not name.
  auto reader = MakePageReader(s.pages(), IoBackend::kPread, 4);
  AlignedBuffer page = AllocAligned(4096, 4096);
  uint8_t* bufs[1] = {page.get()};
  std::vector<uint8_t> ref(1000), zeros(1000, 0);
  const uint32_t ten = 10, eleven = 11;
  reader->Read(&ten, bufs, 1);
  for (uint32_t slot = 0; slot < 3; ++slot) {
    vec(10 * 4 + slot, ref.data());
    CHECK(std::memcmp(page.get() + slot * 1000, ref.data(), 1000) == 0);
  }
  CHECK(std::memcmp(page.get() + 3 * 1000, zeros.data(), 1000) == 0);
  reader->Read(&eleven, bufs, 1);
  for (uint32_t slot = 0; slot < 4; ++slot) {
    vec(11 * 4 + slot, ref.data());
    CHECK(std::memcmp(page.get() + slot * 1000, slot % 2 ? zeros.data() : ref.data(), 1000) == 0);
  }
  // A later request fills what the first left of pages 5-14, but for page 10's last slot.
  stream.clear();
  for (uint32_t page = 5; page < 15; ++page) {
    if (page != 10) stream.push_back(page * 4 + 1);
    if (page != 10) stream.push_back(page * 4 + 3);
  }
  put(stream, RawOrigin::kStreamed);
  CHECK(right() && s.Stats().streamed == 20 + 320 * 4 - 1 + 4 + 18 && s.Stats().fetched == 2);
}

// A Get spread over many pages (600), with repeated locations, comes back complete and in order --
// also through a read cache, twice: one of 100 pages evicts as it goes, one of 700 serves the
// second Get without a miss -- and with the node's own reads first, where a Get admits its reads
// a batch of peer_batch() at a time (here one).
void RawStoreManyPages(bool direct, uint32_t cache_pages = 0, bool own_first = false) {
  RawLayout L;
  L.vec_bytes = 1000;
  L.vectors_per_page = 4;
  L.num_pages = 600;
  RawStore s("", L, direct);
  s.SetCache(static_cast<uint64_t>(cache_pages) * L.page_size);
  ReadBudget budget(0, ReadOrder::kOwnFirst, 8);
  if (own_first) s.SetReadBudget(&budget);
  std::vector<uint32_t> all(L.locations());
  std::iota(all.begin(), all.end(), 0u);
  auto vec = [](uint32_t loc, uint8_t* out) {
    for (size_t i = 0; i < 1000; ++i) out[i] = static_cast<uint8_t>(loc * 13 + i);
  };
  std::vector<uint8_t> vecs(all.size() * 1000);
  for (uint32_t l : all) vec(l, vecs.data() + static_cast<size_t>(l) * 1000);
  CHECK(s.Put(all.data(), all.size(), vecs.data(), RawOrigin::kStreamed) == all.size());
  std::vector<uint32_t> want;
  for (uint32_t i = 0; i < 1500; ++i) want.push_back((i * 7919u) % L.locations());  // spread, repeats
  std::vector<uint8_t> out(want.size() * 1000), ref(1000);
  RawCacheStats first;
  for (int round = 0; round < (cache_pages ? 2 : 1); ++round) {
    std::fill(out.begin(), out.end(), 0);
    s.Get(want.data(), want.size(), out.data());
    bool same = true;
    for (size_t i = 0; i < want.size(); ++i) {
      vec(want[i], ref.data());
      same = same && std::memcmp(out.data() + i * 1000, ref.data(), 1000) == 0;
    }
    CHECK(same);
    if (round == 0 && cache_pages) first = s.cache()->Stats();
  }
  if (cache_pages >= L.num_pages) {
    const RawCacheStats cs = s.cache()->Stats();
    CHECK(cs.peer_misses == first.peer_misses && cs.peer_hits > first.peer_hits && cs.evicted == 0);
  } else if (cache_pages) {
    const RawCacheStats cs = s.cache()->Stats();
    CHECK(cs.bytes == static_cast<uint64_t>(cache_pages) * L.page_size && cs.evicted > 0);
  }
}

// A store's snapshot (an experiment's warmup): SaveBitmap writes the presence bits next to the
// file, and a store opened with reuse on the file, or on a copy of both, holds the same vectors
// without writing them again, also with room for more pages. Refused, changing nothing: no bits,
// another page geometry, bits a smaller store has no room for, a file cut short, damaged bits. A
// store opened without reuse starts empty and removes the bits.
void RawStoreSnapshot(bool direct) {
  RawLayout L;
  L.vec_bytes = 1000;  // 4 per 4 KB page
  L.vectors_per_page = 4;
  L.num_pages = 5;  // 20 locations
  auto vecs = [](const std::vector<uint32_t>& locs) {
    std::vector<uint8_t> out;
    for (uint32_t l : locs)
      for (size_t i = 0; i < 1000; ++i) out.push_back(static_cast<uint8_t>(l * 7 + i));
    return out;
  };
  auto copy = [](const std::string& from, const std::string& to) {
    const std::vector<uint8_t> b = ReadFile(from);
    WriteFile(to, b.data(), b.size());
  };
  const std::string dir = TempDir(), path = dir + "/raw.pages", bits = RawStore::BitmapPath(path);
  const std::vector<uint32_t> held = {0, 3, 4, 5, 13, 19};
  {
    RawStore s(path, L, direct);
    // Bulk installs are buffered writes, fetched vectors whole pages (O_DIRECT): both are saved.
    CHECK(s.Put(held.data(), 4, vecs({0, 3, 4, 5}).data(), RawOrigin::kIndex) == 4);
    CHECK(s.Put(held.data() + 4, 2, vecs({13, 19}).data(), RawOrigin::kFetched) == 2);
    CHECK(s.SaveBitmap() == 6 && FileExists(bits) && !FileExists(bits + ".tmp"));
  }
  auto holds = [&](RawStore& s) {
    bool same = true;
    for (uint32_t loc = 0; loc < 20; ++loc)
      same &= s.Present(loc) == (std::find(held.begin(), held.end(), loc) != held.end());
    std::vector<uint8_t> out(held.size() * 1000);
    s.Get(held.data(), held.size(), out.data());
    return same && out == vecs(held);
  };
  {
    RawStore s(path, L, direct, true);
    const RawStats st = s.Stats();
    CHECK(holds(s) && st.present == 6 && st.restored == 6 && st.from_index == 0);
    // It goes on as any store; the saved bits stay as they were until saved again.
    const std::vector<uint32_t> more = {1, 6};
    CHECK(s.Put(more.data(), 2, vecs(more).data(), RawOrigin::kStreamed) == 2 && s.Stats().present == 8);
  }
  // A copy of both, as an experiment restores a snapshot, opened with room for more pages
  // (inserted vectors, U14): the vectors saved, not the two installed since.
  const std::string dir2 = TempDir(), path2 = dir2 + "/raw.pages", bits2 = RawStore::BitmapPath(path2);
  copy(path, path2);
  copy(bits, bits2);
  RawLayout big = L;
  big.num_pages = 8;
  {
    RawStore s(path2, big, direct, true);
    CHECK(holds(s) && !s.Present(1) && s.Stats().restored == 6 && s.Stats().locations == 32);
  }
  RawLayout other = L;  // another geometry
  other.vec_bytes = 500;
  other.vectors_per_page = 8;
  RawLayout small = L;  // no room for location 19
  small.num_pages = 4;
  CHECK(Throws([&] { RawStore s(dir2 + "/none.pages", L, direct, true); }));
  CHECK(Throws([&] { RawStore s(path2, other, direct, true); }));
  CHECK(Throws([&] { RawStore s(path2, small, direct, true); }));
  {
    RawStore s(path2, L, direct, true);  // the refusals changed nothing
    CHECK(holds(s));
  }
  CHECK(::truncate(path2.c_str(), 4 * 4096 + 3500) == 0);  // location 19 ends at 4 * 4096 + 4000
  CHECK(Throws([&] { RawStore s(path2, L, direct, true); }));
  copy(path, path2);
  std::vector<uint8_t> b = ReadFile(bits);
  b[b.size() - 5] ^= 1;  // a word of bits, under the checksum
  WriteFile(bits2, b.data(), b.size());
  CHECK(Throws([&] { RawStore s(path2, L, direct, true); }));
  // Opened without reuse: empty, and the bits saved for the vectors it dropped are gone.
  {
    RawStore s(path, L, direct);
    CHECK(s.Stats().present == 0 && s.Stats().restored == 0 && !FileExists(bits));
  }
  CHECK(Throws([&] { RawStore s(path, L, direct, true); }));
  {
    RawStore s("", L, direct);  // nothing to save an anonymous file's vectors with
    CHECK(Throws([&] { s.SaveBitmap(); }));
  }
  CHECK(Throws([&] { RawStore s("", L, direct, true); }));
}

// The read cache by itself (fusion/raw_cache.h): a kept page comes back as kept; CLOCK passes over
// the pages hit since it last came by, clearing their bits, and evicts the first one not hit; an
// install's Invalidate drops a page and voids the ticket of a read begun before it, not of one
// begun after; less than a page is no cache.
void TestRawCache() {
  const uint32_t ps = 4096;
  auto page = [&](uint32_t p, int seed) { return std::vector<uint8_t>(ps, static_cast<uint8_t>(p * 7 + seed)); };
  std::vector<uint8_t> out(ps);
  RawCache c(4 * ps + 100, ps);  // 4 pages, one shard
  CHECK(c.enabled() && c.Stats().capacity == 4ull * ps && !c.Lookup(1, out.data(), ReadClass::kOwn));
  for (uint32_t p = 1; p <= 4; ++p) {
    const uint64_t ticket = c.Version(p);
    c.Insert(p, page(p, 0).data(), ticket);
  }
  CHECK(c.Stats().bytes == 4ull * ps);
  CHECK(c.Lookup(1, out.data(), ReadClass::kOwn) && out == page(1, 0));
  CHECK(c.Lookup(2, out.data(), ReadClass::kPeer) && out == page(2, 0));
  c.Insert(5, page(5, 0).data(), c.Version(5));  // passes 1 and 2, evicts 3
  CHECK(!c.Lookup(3, out.data(), ReadClass::kOwn));
  CHECK(c.Lookup(1, out.data(), ReadClass::kOwn) && c.Lookup(2, out.data(), ReadClass::kOwn) &&
        c.Lookup(4, out.data(), ReadClass::kOwn) && c.Lookup(5, out.data(), ReadClass::kOwn) && out == page(5, 0));
  const uint64_t before = c.Version(4);
  c.Invalidate(4);
  CHECK(!c.Lookup(4, out.data(), ReadClass::kOwn) && c.Stats().bytes == 3ull * ps);
  c.Insert(4, page(4, 1).data(), before);  // read before the install: not kept
  CHECK(!c.Lookup(4, out.data(), ReadClass::kOwn));
  c.Insert(4, page(4, 2).data(), c.Version(4));  // read after it: kept, in the frame it emptied
  CHECK(c.Lookup(4, out.data(), ReadClass::kOwn) && out == page(4, 2));
  const RawCacheStats s = c.Stats();
  CHECK(s.bytes == 4ull * ps && s.hits == 6 && s.misses == 4 && s.peer_hits == 1 && s.peer_misses == 0 &&
        s.evicted == 1 && s.dropped == 1);
  RawCache off(ps - 1, ps);
  off.Insert(1, page(1, 0).data(), off.Version(1));
  off.Invalidate(1);
  CHECK(!off.enabled() && !off.Lookup(1, out.data(), ReadClass::kOwn) && off.Stats().capacity == 0 &&
        off.Stats().misses == 0);
}

// The read cache in a node (NodeOptions::raw_cache_bytes): re-ranking the same candidates again
// reads nothing from the device -- the read budget counts no more reads -- and the answers are a
// plain node's.
void TestNodeReadCache() {
  Fixture& f = GetFixture();
  auto plain = OpenNode(f, {0, 1, 2, 3}, true);
  NodeOptions o;
  o.index_dir = f.index;
  o.partitions_dir = f.parts;
  o.num_workers = 2;
  o.max_nprobe = 64;
  o.max_rerank = 4096;
  o.direct_io = false;
  o.raw_cache_bytes = 1 << 20;
  auto cached = NodeEngine::Open(o);
  cached->LoadGraph(JoinPath(f.index, files::kGraph));
  for (uint32_t p : {0u, 1u, 2u, 3u})
    cached->LoadPartition(p, JoinPath(f.parts, partfiles::SegmentName(p)), PQSource::kIndex);
  const std::vector<uint32_t> ids = Named(f, {2}).first;
  const std::vector<uint32_t> cand(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), 50));
  const std::vector<uint32_t> lists = ListsNaming(f, 2, cand);
  auto rerank = [&](NodeEngine* at) {
    std::vector<uint32_t> out_ids(5);
    std::vector<float> out_dists(5);
    RerankStats st;
    const uint32_t n = at->Rerank(0, &f.queries[0], cand.data(), static_cast<uint32_t>(cand.size()), 5, lists.data(),
                                  nullptr, static_cast<uint32_t>(lists.size()), out_ids.data(), out_dists.data(), &st);
    out_ids.resize(n);
    out_dists.resize(n);
    return std::make_pair(out_ids, out_dists);
  };
  const auto first = rerank(cached.get());
  const uint64_t reads = cached->read_budget_stats().charged;
  const auto again = rerank(cached.get());
  const RawCacheStats cs = cached->raw_cache_stats();
  CHECK(first == rerank(plain.get()) && again == first && reads > 0 && cached->read_budget_stats().charged == reads &&
        cs.hits > 0 && cs.misses > 0 && cs.capacity == (1u << 20) && plain->raw_cache_stats().capacity == 0);
}

void TestRawStore() {
  RawStoreCase(false);
  RawStoreCase(true);
  for (uint32_t pages : {2u, 64u}) {
    RawStoreCase(false, pages);
    RawStoreCase(true, pages);
  }
  RawStoreRuns(false);
  RawStoreRuns(true);
  RawStoreManyPages(false);
  RawStoreManyPages(true);
  for (uint32_t pages : {100u, 700u}) {
    RawStoreManyPages(false, pages);
    RawStoreManyPages(true, pages);
  }
  RawStoreManyPages(false, 0, true);
  RawStoreManyPages(true, 0, true);
  RawStoreManyPages(true, 100, true);
  RawStoreSnapshot(false);
  RawStoreSnapshot(true);
}

// Stages partitions on `to` the way an agent does after a migration: each comes from `from`'s
// memory (every posting with its current holder), `to` gets the PQ codes it lacks from `from`
// and installs them.
void StageFrom(const Fixture& f, NodeEngine* to, NodeEngine* from, const std::vector<uint32_t>& parts) {
  (void)f;
  std::vector<NodeEngine::SegmentKey> keys;
  for (uint32_t p : parts) {
    MoveSegment(from, to, p);
    keys.emplace_back(p, 0);
  }
  const auto miss = to->PQMissing({keys});
  std::vector<uint8_t> codes(miss[0].size() * from->pq_stats().m);
  from->PQGet(miss[0].data(), miss[0].size(), codes.data());
  to->PQPut(miss[0].data(), miss[0].size(), codes.data());
  for (uint32_t p : parts) to->InstallSegment(p, 0);
}

// Filters at `at` over the query's lists of `parts`, re-ranks the top 200 at `at` and at `ref`,
// and reports whether the answers agree.
bool SameRerank(const Fixture& f, uint32_t qi, NodeEngine* at, NodeEngine* ref,
                const std::vector<uint32_t>& parts) {
  static const PartitionManifest man = PartitionManifest::Load(GetFixture().parts);
  const float* q = &f.queries[qi * f.dim];
  std::vector<uint32_t> lists(16), mine;
  const uint32_t nl = ref->Navigate(q, 16, 0, lists.data());
  for (uint32_t i = 0; i < nl; ++i)
    if (std::find(parts.begin(), parts.end(), man.list_part[lists[i]]) != parts.end())
      mine.push_back(lists[i]);
  if (mine.empty()) return true;
  std::vector<uint32_t> cand(200), ia(10), ib(10);
  std::vector<float> pqd(200), da(10), db(10);
  FilterStats fs;
  const uint32_t nc = at->Filter(0, q, mine.data(), nullptr, static_cast<uint32_t>(mine.size()), 200,
                                 cand.data(), pqd.data(), &fs);
  RerankStats ra, rb;
  const uint32_t nm = static_cast<uint32_t>(mine.size());
  const uint32_t na = at->Rerank(0, q, cand.data(), nc, 10, mine.data(), nullptr, nm, ia.data(), da.data(), &ra);
  const uint32_t nb = ref->Rerank(0, q, cand.data(), nc, 10, mine.data(), nullptr, nm, ib.data(), db.data(), &rb);
  return na == nb && ia == ib && da == db;
}

// Raw vectors after a migration (U9): the new owner goes online without them, re-ranking fetches
// the ones it needs on demand -- from the holder a posting of the query's lists records, every
// holder at once -- and only those; a stream (the lazy-stream baseline) can install the rest; the
// answers are the old owner's throughout. The new nodes' index has no page file at all.
void TestRawMigration() {
  Fixture& f = GetFixture();
  auto seg = [&](uint32_t p) { return JoinPath(f.parts, partfiles::SegmentName(p)); };
  static const PartitionManifest man = PartitionManifest::Load(f.parts);
  // Node IDs: src 1, dst 2, third 3, pulled 4, fourth 5, after 6, whole 7, slow 8, src2 9, split 10.
  auto src = OpenNode(f, {0, 1, 2, 3}, true);
  src->SetNodes(1, {});
  const auto locs_all = Named(f, {0, 1, 2, 3}).second;
  CHECK(src->raw_stats(true).present == locs_all.size() &&
        src->raw_stats(true).from_index == locs_all.size());

  auto dst = OpenNode(f, {}, false, f.index_nopages);
  LinkPeers(dst.get(), 2, {{1, src.get()}});
  StageFrom(f, dst.get(), src.get(), {2, 3});
  const auto locs23 = Named(f, {2, 3}).second;
  RawStats rs = dst->raw_stats(true);
  CHECK(rs.present == 0 && rs.pending == locs23.size() && rs.from_index == 0);

  // Bootstrapping needs the index's pages, which this index does not have.
  bool threw = false;
  try {
    dst->LoadPartition(0, seg(0), PQSource::kIndex);
  } catch (const std::exception&) {
    threw = true;
  }
  dst->PQReleaseStaged();
  CHECK(threw && dst->ResidentPartitions().size() == 2);

  // Online at once: the answers are the old owner's, the vectors fetched as needed.
  bool same = true;
  for (uint32_t qi = 0; qi < f.nq / 2; ++qi) same = SameRerank(f, qi, dst.get(), src.get(), {2, 3}) && same;
  CHECK(same);
  rs = dst->raw_stats(true);
  CHECK(rs.fetched > 0 && rs.fetches > 0 && rs.present == rs.fetched &&
        rs.pending == locs23.size() - rs.present);

  // dst hands partition 3 on before it holds all of its vectors. The segment it writes says
  // where each one is -- dst for those it fetched, src for the others -- so third fetches each
  // straight from its holder, and dst fetches nothing on its behalf: no chain.
  auto third = OpenNode(f, {}, false, f.index_nopages);
  LinkPeers(third.get(), 3, {{1, src.get()}, {2, dst.get()}});
  StageFrom(f, third.get(), dst.get(), {3});
  const uint64_t dst_fetched = dst->raw_stats(true).fetched;
  const uint64_t served0 = src->raw_stats(true).served + dst->raw_stats(true).served;
  same = true;
  for (uint32_t qi = 0; qi < f.nq; ++qi) same = SameRerank(f, qi, third.get(), src.get(), {3}) && same;
  const uint64_t third_fetched = third->raw_stats(true).fetched;
  CHECK(same && third_fetched > 0 && dst->raw_stats(true).fetched == dst_fetched &&
        src->raw_stats(true).served + dst->raw_stats(true).served - served0 == third_fetched);

  // What nothing needed stays missing (the lazy protocol stops here); a stream brings the rest:
  // exactly the vectors still missing, once, by holder (all src's here), each with a list of
  // these partitions that names it.
  const auto miss = dst->RawMissing({2, 3});
  rs = dst->raw_stats(true);
  CHECK(rs.pending > 0);
  CHECK(miss.size() == 1 && miss[0].holder == 1 && miss[0].locs.size() == locs23.size() - rs.present &&
        miss[0].locs.size() == rs.pending);
  for (size_t i = 0; i < miss[0].locs.size(); ++i) {
    const uint32_t part = man.list_part[miss[0].lists[i]];
    CHECK((part == 2 || part == 3) && ListNamingLoc(f, part, miss[0].locs[i]) != kInvalidId);
  }
  std::vector<uint8_t> v(miss[0].locs.size() * dst->vec_bytes());
  src->RawGet(miss[0].locs.data(), miss[0].locs.size(), v.data());
  const RawPutResult pr = dst->RawPut(miss[0].locs.data(), miss[0].locs.size(), v.data());
  CHECK(pr.installed == miss[0].locs.size() && pr.skipped == 0);
  rs = dst->raw_stats(true);
  CHECK(rs.present == locs23.size() && rs.pending == 0 && rs.streamed == miss[0].locs.size());
  CHECK(dst->RawMissing({2, 3}).empty());
  same = true;
  for (uint32_t qi = 0; qi < f.nq; ++qi) same = SameRerank(f, qi, dst.get(), src.get(), {2, 3}) && same;
  CHECK(same && dst->raw_stats(true).fetched == rs.fetched);  // nothing left to fetch

  // The same stream pulled by the node itself (RawPull, data node to data node): exactly the
  // vectors it lacks, installed as streamed and not as fetched on demand; a second pull brings
  // nothing.
  auto pulled = OpenNode(f, {}, false, f.index_nopages);
  LinkPeers(pulled.get(), 4, {{1, src.get()}});
  StageFrom(f, pulled.get(), src.get(), {2, 3});
  const auto want = pulled->RawMissing({2, 3});
  uint64_t got = 0;
  for (const auto& m : want) {
    const RawPutResult r = pulled->RawPull(m.locs.data(), m.lists.data(), m.locs.size());
    CHECK(r.installed + r.skipped == m.locs.size());
    got += r.installed;
  }
  RawStats ps = pulled->raw_stats(true);
  CHECK(got == locs23.size() && ps.present == got && ps.streamed == got && ps.fetched == 0 &&
        ps.fetches == 0 && ps.pending == 0);
  // Counted as pulled from node 1, the holder the postings name; the second pull adds nothing.
  auto pulled_from_1 = [&] {
    const FetchStats fs = pulled->fetch_stats();
    return fs.from.size() == 1 && fs.from[0].node == 1 && fs.from[0].pull == got && fs.from[0].query == 0 &&
           fs.from[0].extra == 0;
  };
  CHECK(pulled_from_1());
  for (const auto& m : want) {
    const RawPutResult r = pulled->RawPull(m.locs.data(), m.lists.data(), m.locs.size());
    CHECK(r.installed == 0 && r.skipped == m.locs.size());
  }
  CHECK(pulled_from_1());
  same = true;
  for (uint32_t qi = 0; qi < f.nq; ++qi) same = SameRerank(f, qi, pulled.get(), src.get(), {2, 3}) && same;
  CHECK(same && pulled->raw_stats(true).fetched == 0);

  // Partition 3 moves on from third (src -> dst -> third -> fourth): third's segment records
  // third, dst or src for every posting, and fourth pulls each vector from that node; third
  // fetches nothing on the way.
  auto fourth = OpenNode(f, {}, false, f.index_nopages);
  LinkPeers(fourth.get(), 5, {{1, src.get()}, {2, dst.get()}, {3, third.get()}});
  StageFrom(f, fourth.get(), third.get(), {3});
  const auto want3 = fourth->RawMissing({3});
  std::set<uint16_t> holders;
  uint64_t need3 = 0, got3 = 0;
  for (const auto& m : want3) {
    holders.insert(m.holder);
    need3 += m.locs.size();
    got3 += fourth->RawPull(m.locs.data(), m.lists.data(), m.locs.size()).installed;
  }
  CHECK(holders.count(3) && holders.count(1) && got3 == need3 && fourth->RawMissing({3}).empty() &&
        third->raw_stats(true).fetched == third_fetched);
  uint64_t pulled3 = 0;  // by peer: each vector from the holder its posting names
  for (const FetchStats::From& from : fourth->fetch_stats().from) {
    CHECK(holders.count(from.node) && from.pull > 0 && from.query == 0 && from.extra == 0);
    pulled3 += from.pull;
  }
  CHECK(pulled3 == got3);

  // Before a node leaves, the nodes whose postings name it drain it. `after` takes partition 3
  // from third without fetching anything, so its postings name third for what third holds.
  // RawHeldBy(3) lists those; once they are pulled from third, a second call only repoints the
  // postings of other lists that name the same vectors, and then nothing names third: with
  // third gone, every answer still comes out the same.
  auto after = OpenNode(f, {}, false, f.index_nopages);
  LinkPeers(after.get(), 6, {{1, src.get()}, {2, dst.get()}, {3, third.get()}});
  StageFrom(f, after.get(), third.get(), {3});
  HeldBy hb = after->RawHeldBy(3);
  CHECK(hb.repointed == 0 && hb.missing.holder == 3 && hb.missing.locs.size() == third_fetched);
  CHECK(after->RawPull(hb.missing.locs.data(), hb.missing.lists.data(), hb.missing.locs.size()).installed ==
        third_fetched);
  hb = after->RawHeldBy(3);
  CHECK(hb.missing.locs.empty());
  CHECK(after->RawHeldBy(3).repointed == 0 && after->RawHeldBy(3).missing.locs.empty());
  LinkPeers(after.get(), 6, {{1, src.get()}, {2, dst.get()}});  // third is gone
  third.reset();
  same = true;
  for (uint32_t qi = 0; qi < f.nq; ++qi) same = SameRerank(f, qi, after.get(), src.get(), {3}) && same;
  CHECK(same);

  // A partition that moves away leaves its vectors (a cache, like its PQ codes): it comes back
  // with nothing to transfer, and no holder is needed.
  CHECK(dst->EvictPartition(2));
  CHECK(dst->raw_stats(true).present == locs23.size());
  dst->LoadPartition(2, seg(2), PQSource::kPresent);
  CHECK(dst->ResidentPartitions().size() == 2 && dst->raw_stats(true).pending == 0 &&
        dst->RawMissing({2}).empty());

  // The whole pipeline on a node that holds every partition but no vector yet: SearchLocal
  // fetches before re-ranking and returns the single-node answer.
  auto whole = OpenNode(f, {}, true, f.index_nopages);
  LinkPeers(whole.get(), 7, {{1, src.get()}});
  StageFrom(f, whole.get(), src.get(), {0, 1, 2, 3});
  same = true;
  for (uint32_t qi = 0; qi < f.nq; ++qi) {
    SearchParams sp;
    sp.k = 10;
    sp.nprobe = 16;
    sp.rerank = 400;
    sp.rr.heuristic = false;
    std::vector<uint32_t> ia(10), ib(10);
    std::vector<float> da(10), db(10);
    QueryStats qa, qb;
    const float* q = &f.queries[qi * f.dim];
    const uint32_t na = whole->SearchLocal(1, q, sp, ia.data(), da.data(), &qa);
    const uint32_t nb = src->SearchLocal(1, q, sp, ib.data(), db.data(), &qb);
    same = same && na == nb && ia == ib && da == db;
  }
  CHECK(same && whole->raw_stats(true).fetched > 0 && whole->raw_stats(true).fetched == whole->raw_stats(true).present);

  // Two queries that miss the same vectors at once: one fetches them, the other waits for that
  // fetch, and the holder serves each vector once.
  auto slow = OpenNode(f, {}, false, f.index_nopages);
  slow->SetNodes(8, {{1, "node-1"}});
  slow->SetRawFetcher([&](const std::string&, const uint32_t* locs, size_t n, uint8_t* out) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    src->RawGet(locs, n, out);
  });
  StageFrom(f, slow.get(), src.get(), {2, 3});
  const float* q = &f.queries[0];
  std::vector<uint32_t> lists(16), mine;
  const uint32_t nl = src->Navigate(q, 16, 0, lists.data());
  for (uint32_t i = 0; i < nl; ++i)
    if (man.list_part[lists[i]] >= 2) mine.push_back(lists[i]);
  std::vector<uint32_t> cand(200);
  std::vector<float> pqd(200);
  FilterStats fs;
  const uint32_t nc = slow->Filter(0, q, mine.data(), nullptr, static_cast<uint32_t>(mine.size()), 200,
                                   cand.data(), pqd.data(), &fs);
  CHECK(nc > 0);
  const uint64_t served1 = src->raw_stats(true).served;
  std::vector<uint32_t> ra(10), rb(10);
  std::vector<float> da(10), db(10);
  RerankStats sa, sb;
  std::thread other([&] {
    slow->Rerank(1, q, cand.data(), nc, 10, mine.data(), nullptr, static_cast<uint32_t>(mine.size()),
                 rb.data(), db.data(), &sb);
  });
  slow->Rerank(0, q, cand.data(), nc, 10, mine.data(), nullptr, static_cast<uint32_t>(mine.size()), ra.data(),
               da.data(), &sa);
  other.join();
  CHECK(ra == rb && da == db && slow->fetch_stats().coalesced > 0 &&
        src->raw_stats(true).served - served1 == slow->raw_stats(true).fetched);

  // A query and a pull (a stream's, a drain's) that need the same vectors at once, whichever
  // starts first: one fetches each vector, the other waits for that fetch, and the holder is asked
  // for each vector once. The first fetch is held until the other call waits for it (its
  // coalesced count), so that the two meet whatever the timing.
  for (const bool query_first : {true, false}) {
    auto both = OpenNode(f, {}, false, f.index_nopages);
    both->SetNodes(query_first ? 11 : 12, {{1, "node-1"}});
    std::atomic<int> calls{0};
    std::atomic<uint64_t> asked{0};
    both->SetRawFetcher([&](const std::string&, const uint32_t* locs, size_t n, uint8_t* out) {
      asked += n;
      if (calls++ == 0)
        for (int i = 0; i < 500 && both->fetch_stats().coalesced == 0; ++i)
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
      src->RawGet(locs, n, out);
    });
    StageFrom(f, both.get(), src.get(), {2, 3});
    const auto missing = both->RawMissing({2, 3});
    uint64_t total = 0;
    for (const auto& m : missing) total += m.locs.size();
    std::vector<uint32_t> ids(10);
    std::vector<float> ds(10);
    RerankStats rs;
    const std::function<void()> query = [&] {
      both->Rerank(0, q, cand.data(), nc, 10, mine.data(), nullptr, static_cast<uint32_t>(mine.size()),
                   ids.data(), ds.data(), &rs);
    };
    const std::function<void()> pull = [&] {
      for (const auto& m : missing) both->RawPull(m.locs.data(), m.lists.data(), m.locs.size());
    };
    std::thread first(query_first ? query : pull);
    while (calls.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    (query_first ? pull : query)();
    first.join();
    CHECK(both->fetch_stats().coalesced > 0 && asked.load() == total && ids == ra && ds == da &&
          both->raw_stats(true).present == total);
  }

  // A query whose missing vectors lie at two holders fetches from both at once, one request
  // each: `split` takes partition 2 from src and partition 3 from src2, as a new node takes
  // partitions from several donors. Until one query has needed both, each fetch waits (up to
  // 1 s) for one from the other holder to begin: they meet only if they run in parallel.
  auto src2 = OpenNode(f, {2, 3}, false);
  src2->SetNodes(9, {});
  auto split = OpenNode(f, {}, false, f.index_nopages);
  split->SetNodes(10, {{1, "node-1"}, {9, "node-9"}});
  std::mutex mu;
  std::condition_variable cv;
  std::set<std::string> busy, asked;
  bool probing = true, met = false;
  split->SetRawFetcher([&](const std::string& peer, const uint32_t* locs, size_t n, uint8_t* out) {
    {
      std::unique_lock<std::mutex> l(mu);
      asked.insert(peer);
      busy.insert(peer);
      cv.notify_all();
      if (probing && cv.wait_for(l, std::chrono::seconds(1), [&] { return busy.size() > 1; })) met = true;
    }
    (peer == "node-1" ? src : src2)->RawGet(locs, n, out);
    std::lock_guard<std::mutex> l(mu);
    busy.erase(peer);
  });
  StageFrom(f, split.get(), src.get(), {2});
  StageFrom(f, split.get(), src2.get(), {3});
  same = true;
  bool both = false;
  for (uint32_t qi = 0; qi < f.nq; ++qi) {
    {
      std::lock_guard<std::mutex> l(mu);
      asked.clear();
    }
    same = SameRerank(f, qi, split.get(), src.get(), {2, 3}) && same;
    std::lock_guard<std::mutex> l(mu);
    if (probing && asked.size() == 2) {
      both = true;
      probing = false;
    }
  }
  // One request per holder: more requests than fetching calls.
  const RawStats ss = split->raw_stats(true);
  CHECK(same && both && met && ss.fetched > 0 && ss.fetches > split->fetch_stats().fetch_calls);
  // By peer: some from each holder, all by queries' fetches.
  const FetchStats sf = split->fetch_stats();
  CHECK(sf.from.size() == 2 && sf.from[0].node == 1 && sf.from[1].node == 9 && sf.from[0].query > 0 &&
        sf.from[1].query > 0 && sf.from[0].query + sf.from[1].query == sf.fetched &&
        sf.from[0].pull + sf.from[1].pull + sf.from[0].extra + sf.from[1].extra == 0);
}

// The choice of holder (protocol lazy-balanced): `bal` takes partition 2 from src (node 1), so its
// postings name src; src2 (node 9) holds those vectors too, and bal reads its bitmap. While one
// query's fetch from src is held, another query's misses go to src2, which has none in flight --
// and give answers the same as src's. A drain of src2 (RawHeldBy) drops its bitmap, and waits for
// a fetch that went to src2 through it.
void TestHolderChoice() {
  Fixture& f = GetFixture();
  auto src = OpenNode(f, {0, 1, 2, 3}, true);
  src->SetNodes(1, {});
  auto src2 = OpenNode(f, {2, 3}, false);
  src2->SetNodes(9, {});
  auto bal = OpenNode(f, {}, false, f.index_nopages, 0, 4);
  bal->SetNodes(13, {{1, "node-1"}, {9, "node-9"}});
  std::mutex mu;
  std::condition_variable cv;
  std::map<std::string, bool> closed;     // a peer's fetches wait while it is closed
  std::map<std::string, size_t> arrived;  // fetch requests that reached a peer
  bal->SetRawFetcher([&](const std::string& peer, const uint32_t* locs, size_t n, uint8_t* out) {
    {
      std::unique_lock<std::mutex> l(mu);
      ++arrived[peer];
      cv.notify_all();
      cv.wait(l, [&] { return !closed[peer]; });
    }
    (peer == "node-1" ? src : src2)->RawGet(locs, n, out);
  });
  bal->SetBitmapFetcher([&](const std::string& peer) { return (peer == "node-1" ? src : src2)->RawBitmap(); });
  auto gate = [&](const std::string& peer, bool close) {
    std::lock_guard<std::mutex> l(mu);
    closed[peer] = close;
    cv.notify_all();
  };
  auto wait_arrived = [&](const std::string& peer, size_t n) {
    std::unique_lock<std::mutex> l(mu);
    return cv.wait_for(l, std::chrono::seconds(10), [&] { return arrived[peer] >= n; });
  };
  StageFrom(f, bal.get(), src.get(), {2});
  const size_t words = (bal->raw_stats(false).locations + 63) / 64;
  CHECK(bal->LoadHolderBitmaps({9}) == words * 8 && bal->fetch_stats().holder_bitmaps == 1);

  // Candidates of partition 2 in disjoint sets, re-ranked as they are (a fixed n), each with the
  // lists naming it.
  const std::vector<uint32_t> ids = Named(f, {2}).first;
  CHECK(ids.size() >= 70);
  auto slice = [&](size_t from, size_t n) { return std::vector<uint32_t>(ids.begin() + from, ids.begin() + from + n); };
  const float* q = &f.queries[0];
  struct Out {
    std::vector<uint32_t> ids = std::vector<uint32_t>(5);
    std::vector<float> dists = std::vector<float>(5);
  };
  auto rerank = [&](NodeEngine* at, int w, const std::vector<uint32_t>& cand) {
    const std::vector<uint32_t> lists = ListsNaming(f, 2, cand);
    Out o;
    RerankStats st;
    const uint32_t n = at->Rerank(w, q, cand.data(), static_cast<uint32_t>(cand.size()), 5, lists.data(), nullptr,
                                  static_cast<uint32_t>(lists.size()), o.ids.data(), o.dists.data(), &st);
    o.ids.resize(n);
    o.dists.resize(n);
    return o;
  };
  auto same = [&](const Out& a, const std::vector<uint32_t>& cand) {
    const Out b = rerank(src.get(), 0, cand);
    return a.ids == b.ids && a.dists == b.dists;
  };

  // Nothing in flight anywhere: the recorded holder.
  const std::vector<uint32_t> a0 = slice(0, 10);
  CHECK(same(rerank(bal.get(), 0, a0), a0) && bal->fetch_stats().rerouted == 0 &&
        src2->raw_stats(true).served == 0);

  // 20 vectors held at src; then 10 more misses go to src2, which has none in flight.
  const std::vector<uint32_t> a = slice(10, 20), b = slice(30, 10);
  gate("node-1", true);
  Out ra;
  std::thread held([&] { ra = rerank(bal.get(), 0, a); });
  CHECK(wait_arrived("node-1", 2));
  Out rb;
  std::atomic<bool> b_done{false};
  std::thread other([&] {
    rb = rerank(bal.get(), 1, b);
    b_done = true;
  });
  for (int i = 0; i < 1000 && !b_done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  CHECK(b_done.load());  // without waiting for src
  gate("node-1", false);
  other.join();
  held.join();
  CHECK(same(rb, b) && bal->fetch_stats().rerouted == b.size() && src2->raw_stats(true).served == b.size());
  CHECK(same(ra, a) && bal->fetch_stats().rerouted == b.size());

  // src2 leaves while a fetch chosen through its bitmap is held: its drain waits for that fetch.
  const std::vector<uint32_t> c = slice(40, 20), d = slice(60, 10);
  gate("node-1", true);
  gate("node-9", true);
  Out rc, rd;
  std::thread held1([&] { rc = rerank(bal.get(), 0, c); });
  CHECK(wait_arrived("node-1", 3));
  std::thread held9([&] { rd = rerank(bal.get(), 1, d); });
  CHECK(wait_arrived("node-9", 2));
  std::atomic<bool> drained{false};
  HeldBy hb;
  std::thread drain([&] {
    hb = bal->RawHeldBy(9);
    drained = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  CHECK(!drained.load() && bal->fetch_stats().holder_bitmaps == 0);
  gate("node-9", false);
  drain.join();
  gate("node-1", false);
  held9.join();
  held1.join();
  // No posting here names src2: nothing to pull from it.
  CHECK(drained.load() && hb.repointed == 0 && hb.missing.locs.empty() && same(rc, c) && same(rd, d) &&
        bal->fetch_stats().rerouted == b.size() + d.size());
}

// lazy-balanced's bitmaps come from all the holders at once: each read here waits until the
// three have started, which reads one after another would never see. A read that fails throws,
// and the bitmaps read before stay.
void TestHolderBitmapsAtOnce() {
  Fixture& f = GetFixture();
  auto bal = OpenNode(f, {}, false, f.index_nopages, 0, 4);
  bal->SetNodes(13, {{1, "node-1"}, {9, "node-9"}, {10, "node-10"}});
  const size_t words = (bal->raw_stats(false).locations + 63) / 64;
  std::mutex mu;
  std::condition_variable cv;
  size_t started = 0;
  bool apart = false;   // a read gave up waiting for the others
  std::string failing;  // the peer whose read fails
  bal->SetBitmapFetcher([&](const std::string& peer) {
    std::unique_lock<std::mutex> l(mu);
    ++started;
    cv.notify_all();
    if (!cv.wait_for(l, std::chrono::seconds(10), [&] { return started % 3 == 0; })) apart = true;
    if (peer == failing) throw std::runtime_error("RAW_BITMAP to " + peer + ": refused");
    return std::vector<uint64_t>(words, peer == "node-1" ? 1 : 2);
  });
  CHECK(bal->LoadHolderBitmaps({1, 9, 10}) == 3 * words * 8 && !apart && bal->fetch_stats().holder_bitmaps == 3);
  failing = "node-9";
  bool threw = false;
  try {
    bal->LoadHolderBitmaps({1, 9, 10});
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw && !apart && bal->fetch_stats().holder_bitmaps == 3);
}

// The choice by load (protocol lazy-balanced-global): as in TestHolderChoice, `bal` takes partition
// 2 from src (node 1), whose postings it names, and src2 (node 9) holds those vectors too. bal
// polls both while it fetches -- here a stand-in HOLDER_LOAD reports each one's reads in flight as
// the test sets them -- and sends a fetch to src2 only when src has more than twice src2's reads in
// flight, and one more: even with nothing in flight, where the fewest in flight would keep src, and
// never when the two are about as busy or src is the less busy. Without a recent poll the fewest
// in flight decides; the poller stops ten intervals after bal's last fetch and starts again with
// the next one.
void TestHolderChoiceByLoad() {
  Fixture& f = GetFixture();
  auto src = OpenNode(f, {0, 1, 2, 3}, true);
  src->SetNodes(1, {});
  auto src2 = OpenNode(f, {2, 3}, false);
  src2->SetNodes(9, {});
  constexpr uint32_t kInterval = 50;  // ms: a poll is fresh for 100 ms, the poller stops after 500 ms
  auto bal = OpenNode(f, {}, false, f.index_nopages, 0, 4, kInterval);
  bal->SetNodes(13, {{1, "node-1"}, {9, "node-9"}});
  bal->SetRawFetcher([&](const std::string& peer, const uint32_t* locs, size_t n, uint8_t* out) {
    (peer == "node-1" ? src : src2)->RawGet(locs, n, out);
  });
  bal->SetBitmapFetcher([&](const std::string& peer) { return (peer == "node-1" ? src : src2)->RawBitmap(); });
  std::mutex mu;
  std::condition_variable cv;
  std::map<std::string, double> busy;  // each peer's reads in flight, as the test sets them
  std::map<std::string, uint64_t> read_ns, at_ns, polls;
  bal->SetLoadFetcher([&](const std::string& peer) {
    std::lock_guard<std::mutex> l(mu);
    const uint64_t now = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
    if (at_ns[peer]) read_ns[peer] += static_cast<uint64_t>(busy[peer] * static_cast<double>(now - at_ns[peer]));
    at_ns[peer] = now;
    ++polls[peer];
    cv.notify_all();
    HolderLoad h;
    h.at_ns = now;
    h.read_ns = read_ns[peer];
    return h;
  });
  auto set_busy = [&](double at1, double at9) {
    std::lock_guard<std::mutex> l(mu);
    busy["node-1"] = at1;
    busy["node-9"] = at9;
  };
  auto polled = [&] {
    std::lock_guard<std::mutex> l(mu);
    return std::min(polls["node-1"], polls["node-9"]);
  };
  auto wait_polls = [&](uint64_t n) {  // n more polls of each, so that the last two show set_busy's
    std::unique_lock<std::mutex> l(mu);
    const uint64_t to = std::min(polls["node-1"], polls["node-9"]) + n;
    return cv.wait_for(l, std::chrono::seconds(10),
                       [&] { return std::min(polls["node-1"], polls["node-9"]) >= to; });
  };
  StageFrom(f, bal.get(), src.get(), {2});
  const size_t words = (bal->raw_stats(false).locations + 63) / 64;
  // Both bitmaps, as a scale-out's destinations read those of every node that stays: the poller
  // polls the holders whose bitmaps it holds, so it needs src's too.
  CHECK(bal->LoadHolderBitmaps({1, 9}, true) == 2 * words * 8 && bal->fetch_stats().holder_bitmaps == 2);

  const std::vector<uint32_t> ids = Named(f, {2}).first;
  CHECK(ids.size() >= 60);
  auto slice = [&](size_t from, size_t n) { return std::vector<uint32_t>(ids.begin() + from, ids.begin() + from + n); };
  const float* q = &f.queries[0];
  auto rerank = [&](NodeEngine* at, const std::vector<uint32_t>& cand) {
    const std::vector<uint32_t> lists = ListsNaming(f, 2, cand);
    std::vector<uint32_t> out_ids(5);
    std::vector<float> out_dists(5);
    RerankStats st;
    const uint32_t n = at->Rerank(0, q, cand.data(), static_cast<uint32_t>(cand.size()), 5, lists.data(), nullptr,
                                  static_cast<uint32_t>(lists.size()), out_ids.data(), out_dists.data(), &st);
    out_ids.resize(n);
    out_dists.resize(n);
    return std::make_pair(out_ids, out_dists);
  };
  auto exact = [&](const std::vector<uint32_t>& cand) { return rerank(bal.get(), cand) == rerank(src.get(), cand); };
  auto served2 = [&] { return src2->raw_stats(true).served; };

  // No poll yet: the fewest in flight, none anywhere, keeps src although it is the busy one. The
  // fetch wakes the poller.
  set_busy(50, 0);
  CHECK(exact(slice(0, 10)) && bal->fetch_stats().rerouted == 0 && served2() == 0);
  // Polled: src has over twice src2's reads in flight, and one more: src2.
  CHECK(wait_polls(2) && exact(slice(10, 10)) && bal->fetch_stats().rerouted == 10 && served2() == 10);
  // About as busy (3 against 2): the recorded holder, so that the call stays whole.
  set_busy(3, 2);
  CHECK(wait_polls(2) && exact(slice(20, 10)) && bal->fetch_stats().rerouted == 10 && served2() == 10);
  // src the less busy: src.
  set_busy(0, 50);
  CHECK(wait_polls(2) && exact(slice(30, 10)) && bal->fetch_stats().rerouted == 10 && served2() == 10);
  // No fetch for ten intervals: the poller stops.
  std::this_thread::sleep_for(std::chrono::milliseconds(12 * kInterval));
  const uint64_t asleep = polled();
  std::this_thread::sleep_for(std::chrono::milliseconds(6 * kInterval));
  CHECK(polled() == asleep);
  // Its polls are stale then: the fewest in flight decides again (src), and the poller wakes.
  set_busy(50, 0);
  CHECK(exact(slice(40, 10)) && bal->fetch_stats().rerouted == 10 && served2() == 10);
  CHECK(wait_polls(2) && exact(slice(50, 10)) && bal->fetch_stats().rerouted == 20 && served2() == 20);
  const FetchStats fs = bal->fetch_stats();
  CHECK(fs.load_calls >= 4 && fs.load_polls >= 2 * polled() && fs.from.size() == 2 && fs.from[1].node == 9 &&
        fs.from[1].query == 20);
}

// FetchExtra (U9): with n on for a holder, each request a query's fetch sends to it is followed,
// in the background, by one of up to n more vectors of the lists the query fetched through whose
// postings name that holder -- the first ones in list order that are not here. The query does not
// wait for it; a query that misses one of its vectors meanwhile waits for it, as for any fetch.
// Nothing for other holders, nothing with n = 0, nothing while the fetch cache is half full; the
// answers stay the same.
void TestFetchExtra() {
  Fixture& f = GetFixture();
  auto src = OpenNode(f, {0, 1, 2, 3}, true);  // holder 1, of partition 2's postings
  src->SetNodes(1, {});
  auto src2 = OpenNode(f, {0, 1, 2, 3}, false);  // holder 9, of partition 3's
  src2->SetNodes(9, {});
  auto dst = OpenNode(f, {}, false, f.index_nopages);
  dst->SetNodes(2, {{1, "node-1"}, {9, "node-9"}});
  std::mutex mu;
  std::condition_variable cv;
  bool gated = false;           // the extras' requests wait while gated
  std::set<uint32_t> cand_locs;  // the locations of every query's candidates (cand)
  struct Asked {
    std::string peer;
    std::vector<uint32_t> locs;
  };
  std::vector<Asked> extras;  // the extras' requests -- not only candidates -- as they reached a holder
  dst->SetRawFetcher([&](const std::string& peer, const uint32_t* locs, size_t n, uint8_t* out) {
    {
      std::unique_lock<std::mutex> l(mu);
      bool extra = false;
      for (size_t i = 0; i < n; ++i) extra = extra || !cand_locs.count(locs[i]);
      if (extra) {
        extras.push_back({peer, std::vector<uint32_t>(locs, locs + n)});
        cv.notify_all();
        cv.wait(l, [&] { return !gated; });
      }
    }
    (peer == "node-1" ? src : src2)->RawGet(locs, n, out);
  });
  auto gate = [&](bool on) {
    std::lock_guard<std::mutex> l(mu);
    gated = on;
    cv.notify_all();
  };
  struct Open {  // whatever happens, the worker is not left waiting at the gate
    std::function<void(bool)> gate;
    ~Open() { gate(false); }
  } open{gate};
  StageFrom(f, dst.get(), src.get(), {2});
  StageFrom(f, dst.get(), src2.get(), {3});

  const ListSegment s2 = ListSegment::Load(JoinPath(f.parts, partfiles::SegmentName(2)));
  const ListSegment s3 = ListSegment::Load(JoinPath(f.parts, partfiles::SegmentName(3)));
  std::map<uint32_t, uint32_t> id_of, loc_of;  // location -> vector ID, and back
  for (const ListSegment* s : {&s2, &s3})
    for (size_t j = 0; j < s->ids.size(); ++j) {
      id_of[s->locs[j]] = s->ids[j];
      loc_of[s->ids[j]] = s->locs[j];
    }
  const std::vector<uint32_t> ids3 = Named(f, {3}).first, ids2 = Named(f, {2}).first;
  CHECK(ids3.size() >= 40 && ids2.size() >= 10);
  const float* q = &f.queries[0];
  struct Out {
    std::vector<uint32_t> ids;
    std::vector<float> dists;
    bool operator==(const Out& o) const { return ids == o.ids && dists == o.dists; }
  };
  auto rerank = [&](NodeEngine* at, int w, const std::vector<uint32_t>& cand, const std::vector<uint32_t>& lists) {
    const uint32_t k = static_cast<uint32_t>(std::min<size_t>(5, cand.size()));
    Out o{std::vector<uint32_t>(k), std::vector<float>(k)};
    RerankStats st;
    const uint32_t n = at->Rerank(w, q, cand.data(), static_cast<uint32_t>(cand.size()), k, lists.data(), nullptr,
                                  static_cast<uint32_t>(lists.size()), o.ids.data(), o.dists.data(), &st);
    o.ids.resize(n);
    o.dists.resize(n);
    return o;
  };
  // Re-ranks cand at dst through lists, and checks the answer.
  auto check = [&](const std::vector<uint32_t>& cand, const std::vector<uint32_t>& lists, int w = 0) {
    {
      std::lock_guard<std::mutex> l(mu);
      for (uint32_t id : cand) cand_locs.insert(loc_of.at(id));
    }
    return rerank(dst.get(), w, cand, lists) == rerank(src.get(), 0, cand, lists);
  };
  auto slice = [](const std::vector<uint32_t>& v, size_t from, size_t n) {
    return std::vector<uint32_t>(v.begin() + from, v.begin() + from + n);
  };
  auto wait_stats = [&](const std::function<bool(const FetchStats&)>& done) {
    for (int i = 0; i < 1000; ++i) {
      if (done(dst->fetch_stats())) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  };
  // The vectors an extra request of up to n asks for: of these lists of s in ascending order,
  // postings in order, the first n distinct locations not here.
  auto expected = [&](const ListSegment& s, std::vector<uint32_t> lists, size_t n) {
    std::vector<uint32_t> all(s.locs.begin(), s.locs.end()), out;
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end()), all.end());
    const std::vector<uint32_t> absent = dst->RawAbsent(all.data(), all.size());
    std::sort(lists.begin(), lists.end());
    lists.erase(std::unique(lists.begin(), lists.end()), lists.end());
    for (uint32_t l : lists) {
      const size_t k = static_cast<size_t>(std::lower_bound(s.list_ids.begin(), s.list_ids.end(), l) - s.list_ids.begin());
      for (uint64_t j = s.offsets[k]; j < s.offsets[k + 1] && out.size() < n; ++j)
        if (std::binary_search(absent.begin(), absent.end(), s.locs[j]) &&
            std::find(out.begin(), out.end(), s.locs[j]) == out.end())
          out.push_back(s.locs[j]);
    }
    std::sort(out.begin(), out.end());
    return out;
  };

  // Off by default.
  const std::vector<uint32_t> a1 = slice(ids3, 0, 5), l1 = ListsNaming(f, 3, a1);
  CHECK(check(a1, l1));
  CHECK(dst->fetch_stats().extra_queued == 0 && dst->fetch_stats().extra == 0);

  // On for holder 1 only: a fetch from holder 9 brings nothing more.
  dst->SetFetchExtra(8, {1}, 0);
  const std::vector<uint32_t> a2 = slice(ids3, 5, 5), l2 = ListsNaming(f, 3, a2);
  CHECK(check(a2, l2));
  CHECK(dst->fetch_stats().extra_queued == 0 && dst->fetch_stats().extra == 8);

  // On for holder 9: the query's answer comes while its extra request is held at the holder.
  dst->SetFetchExtra(8, {9}, 0);
  gate(true);
  const std::vector<uint32_t> a3 = slice(ids3, 10, 10), l3 = ListsNaming(f, 3, a3);
  std::atomic<bool> a3_done{false};
  bool a3_same = false;
  std::thread t3([&] {
    a3_same = check(a3, l3);
    a3_done = true;
  });
  bool asked = false;
  {
    std::unique_lock<std::mutex> l(mu);
    asked = cv.wait_for(l, std::chrono::seconds(10), [&] { return !extras.empty(); });
  }
  CHECK(asked && wait_stats([&](const FetchStats&) { return a3_done.load(); }));  // not waiting for it
  std::vector<uint32_t> held;
  {
    std::lock_guard<std::mutex> l(mu);
    if (!extras.empty()) held = extras[0].locs;
    CHECK(extras.size() == 1 && extras[0].peer == "node-9");
  }
  CHECK(held == expected(s3, l3, 8) && held.size() == 8);
  // A query that misses three of them waits for that request, and then has them.
  std::vector<uint32_t> b;
  for (size_t i = 0; i < 3 && i < held.size(); ++i) b.push_back(id_of[held[i]]);
  std::sort(b.begin(), b.end());
  const std::vector<uint32_t> lb = ListsNaming(f, 3, b);
  const uint64_t coalesced = dst->fetch_stats().coalesced;
  std::atomic<bool> b_done{false};
  bool b_same = false;
  std::thread tb([&] {
    b_same = check(b, lb, 1);
    b_done = true;
  });
  CHECK(wait_stats([&](const FetchStats& fs) { return fs.coalesced >= coalesced + 3; }) && !b_done.load());
  gate(false);
  tb.join();
  t3.join();
  CHECK(a3_same && b_same && b_done.load());
  CHECK(wait_stats([](const FetchStats& fs) { return fs.extra_fetched == 8; }));
  FetchStats fs = dst->fetch_stats();
  CHECK(fs.extra_queued == 1 && fs.extra_requests == 1 && fs.extra_dropped == 0 && fs.extra_failed == 0);
  // By peer: the extra request's 8 from node 9, every other vector by a query's fetch.
  uint64_t by_query = 0, by_extra = 0;
  for (const FetchStats::From& from : fs.from) {
    CHECK(from.pull == 0 && (from.node == 9 || from.extra == 0));
    by_query += from.query;
    by_extra += from.extra;
  }
  CHECK(by_extra == 8 && by_query + by_extra == fs.fetched);
  // The others came with it: no fetch for them.
  const uint64_t fetches = dst->raw_stats(true).fetches;
  std::vector<uint32_t> rest;
  for (size_t i = 3; i < held.size(); ++i) rest.push_back(id_of[held[i]]);
  std::sort(rest.begin(), rest.end());
  CHECK(check(rest, ListsNaming(f, 3, rest)) && dst->raw_stats(true).fetches == fetches);
  CHECK(dst->RawAbsent(held.data(), held.size()).empty());

  // Per request: a query whose misses lie at two holders is followed by one extra request to each.
  dst->SetFetchExtra(4, {}, 0);
  const std::vector<uint32_t> c2 = slice(ids2, 0, 5);
  std::vector<uint32_t> c3;  // not here yet
  for (size_t i = ids3.size(); i-- > 0 && c3.size() < 5;) {
    const uint32_t loc = loc_of.at(ids3[i]);
    if (!dst->RawAbsent(&loc, 1).empty()) c3.push_back(ids3[i]);
  }
  std::sort(c3.begin(), c3.end());
  std::vector<uint32_t> c = c2, lc = ListsNaming(f, 2, c2);
  c.insert(c.end(), c3.begin(), c3.end());
  const std::vector<uint32_t> lc3 = ListsNaming(f, 3, c3);
  lc.insert(lc.end(), lc3.begin(), lc3.end());
  std::sort(c.begin(), c.end());
  std::sort(lc.begin(), lc.end());
  const size_t before = extras.size();
  CHECK(check(c, lc));
  CHECK(wait_stats([](const FetchStats& fs) { return fs.extra_requests == 3; }));
  fs = dst->fetch_stats();
  CHECK(fs.extra_queued == 3 && fs.extra_fetched == 16);
  {
    std::lock_guard<std::mutex> l(mu);
    std::set<std::string> peers;
    for (size_t i = before; i < extras.size(); ++i) {
      peers.insert(extras[i].peer);
      CHECK(extras[i].locs.size() == 4);
    }
    CHECK(extras.size() == before + 2 && peers == std::set<std::string>({"node-1", "node-9"}));
  }

  // Off: the call returns with nothing in flight, and fetches bring only what they need.
  dst->SetFetchExtra(0, {}, 0);
  const std::vector<uint32_t> d = slice(ids3, 20, 5), ld = ListsNaming(f, 3, d);
  CHECK(check(d, ld));
  fs = dst->fetch_stats();
  CHECK(fs.extra == 0 && fs.extra_queued == 3 && fs.extra_requests == 3);

  // A fetch cache half full holds every extra request back (here: less room than one).
  const uint32_t vb = src->raw_stats(false).vec_bytes;
  NodeOptions o;
  o.index_dir = f.index_nopages;
  o.partitions_dir = f.parts;
  o.max_nprobe = 64;
  o.max_rerank = 4096;
  o.direct_io = false;
  o.fetch_cache_bytes = 8ull * vb;
  auto small = NodeEngine::Open(o);
  LinkPeers(small.get(), 3, {{9, src2.get()}});
  StageFrom(f, small.get(), src2.get(), {3});
  small->SetFetchExtra(8, {}, 0);
  CHECK(rerank(small.get(), 0, a3, l3) == rerank(src.get(), 0, a3, l3));
  small->SetFetchExtra(0, {}, 0);
  fs = small->fetch_stats();
  CHECK(fs.extra_queued == 1 && fs.extra_dropped == 1 && fs.extra_requests == 0 && fs.extra_fetched == 0);
}

// FetchExtra with a refill (a task migration, U9): every vector still at the holder comes in the
// background, without a query -- the worker's own requests take the postings in order -- each
// once, and then no posting names the holder; queries alongside get the same answers; a fetch
// cache too small for a request makes the worker wait for the writer, not drop it; off stops it.
void TestFetchExtraMigrate() {
  Fixture& f = GetFixture();
  auto src = OpenNode(f, {0, 1, 2, 3}, true);  // holder 1: the migration's source, which stays
  src->SetNodes(1, {});
  const uint32_t vb = src->raw_stats(false).vec_bytes;
  std::atomic<int> delay_ms{0};  // per fetch from the source
  auto open_dst = [&](uint64_t cache_bytes) {
    NodeOptions o;
    o.index_dir = f.index_nopages;
    o.partitions_dir = f.parts;
    o.num_workers = 2;
    o.max_nprobe = 64;
    o.max_rerank = 4096;
    o.direct_io = false;
    if (cache_bytes) o.fetch_cache_bytes = cache_bytes;
    auto e = NodeEngine::Open(o);
    e->SetNodes(2, {{1, "node-1"}});
    e->SetRawFetcher([&](const std::string&, const uint32_t* locs, size_t n, uint8_t* out) {
      if (const int d = delay_ms.load()) std::this_thread::sleep_for(std::chrono::milliseconds(d));
      src->RawGet(locs, n, out);
    });
    StageFrom(f, e.get(), src.get(), {2, 3});
    return e;
  };
  const std::vector<uint32_t> locs = Named(f, {2, 3}).second;
  auto wait_done = [](NodeEngine* e) {
    for (int i = 0; i < 3000; ++i) {
      if (e->fetch_stats().extra_done) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  };

  // No query: the worker's own requests bring every vector, each once, and stop.
  auto dst = open_dst(0);
  CHECK(dst->RawAbsent(locs.data(), locs.size()).size() == locs.size());
  dst->SetFetchExtra(4, {1}, 16);
  CHECK(wait_done(dst.get()));
  FetchStats fs = dst->fetch_stats();
  CHECK(dst->RawAbsent(locs.data(), locs.size()).empty());
  CHECK(fs.extra_fetched == locs.size() && fs.extra_dropped == 0 && fs.extra_failed == 0);
  CHECK(fs.extra_refill == 16 && fs.extra_refills >= (locs.size() + 15) / 16);
  // No posting names the holder any more: nothing to repoint, nothing to pull.
  const HeldBy hb = dst->RawHeldBy(1);
  CHECK(hb.repointed == 0 && hb.missing.locs.empty());
  // Queries need no fetch, and no request follows.
  const uint64_t requests = fs.extra_requests, fetches = dst->raw_stats(true).fetches;
  for (uint32_t qi = 0; qi < 5; ++qi) CHECK(SameRerank(f, qi, dst.get(), src.get(), {2, 3}));
  CHECK(dst->raw_stats(true).fetches == fetches && dst->fetch_stats().extra_requests == requests);
  dst->SetFetchExtra(0, {}, 0);
  fs = dst->fetch_stats();
  CHECK(fs.extra_done == 0 && fs.extra_refill == 0);

  // Queries alongside: the same answers while the vectors come, and then all are here.
  auto dst2 = open_dst(0);
  dst2->SetFetchExtra(4, {1}, 8);
  for (uint32_t qi = 0; qi < 10; ++qi) CHECK(SameRerank(f, qi, dst2.get(), src.get(), {2, 3}));
  CHECK(wait_done(dst2.get()));
  CHECK(dst2->RawAbsent(locs.data(), locs.size()).empty() && dst2->fetch_stats().extra_failed == 0);
  dst2->SetFetchExtra(0, {}, 0);

  // A fetch cache of 8 vectors: requests shrink to 4, half of it, and wait for the writer.
  auto small = open_dst(8ull * vb);
  small->SetFetchExtra(4, {1}, 16);
  CHECK(wait_done(small.get()));
  fs = small->fetch_stats();
  CHECK(small->RawAbsent(locs.data(), locs.size()).empty() && fs.extra_dropped == 0 && fs.extra_failed == 0);
  small->SetFetchExtra(0, {}, 0);

  // Off before it is done: the call returns with no request in flight, and none follows.
  delay_ms = 2;
  auto off = open_dst(0);
  off->SetFetchExtra(4, {1}, 4);
  for (int i = 0; i < 1000 && off->fetch_stats().extra_requests < 3; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  off->SetFetchExtra(0, {}, 0);
  const uint64_t sent = off->fetch_stats().extra_requests;
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  fs = off->fetch_stats();
  CHECK(sent >= 3 && fs.extra_requests == sent && fs.extra_done == 0);
  CHECK(!off->RawAbsent(locs.data(), locs.size()).empty());
  delay_ms = 0;
}

// Drops a file's pages from the page cache; false where that is not possible (tmpfs keeps a
// file in its pages).
bool EvictFromCache(const std::string& path) {
  struct statfs sf;
  if (::statfs(path.c_str(), &sf) != 0 || sf.f_type == TMPFS_MAGIC) return false;
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  const bool ok = ::fdatasync(fd) == 0 && ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
  ::close(fd);
  return ok;
}

// The read budget (rtier_node --read-iops): reads are spaced to the rate once a burst is used
// up, a raw store charges only the reads that reach the device, and a node whose budget binds
// returns the answers of one without.
void TestReadBudget() {
  using Clock = std::chrono::steady_clock;
  auto since = [](Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); };
  {
    const double burst = 1000 * ReadBudget::kBurstSeconds;  // reads an idle budget lets through
    ReadBudget b(1000);
    auto t0 = Clock::now();
    b.Charge(static_cast<uint64_t>(burst / 2));
    CHECK(since(t0) < 0.01);
    t0 = Clock::now();
    b.Charge(static_cast<uint64_t>(burst / 2) + 200);  // 200 reads past the burst: 200 ms
    CHECK(since(t0) >= 0.19);
  }
  {
    ReadBudget b(20000);  // 12000 reads from 4 threads: (12000 - burst) / 20000 s at least
    const double least = (12000 - 20000 * ReadBudget::kBurstSeconds) / 20000;
    const auto t0 = Clock::now();
    std::vector<std::thread> ts;
    for (int i = 0; i < 4; ++i)
      ts.emplace_back([&b] {
        for (int j = 0; j < 3000; ++j) b.Charge(1);
      });
    for (auto& t : ts) t.join();
    const double s = since(t0);
    const ReadBudgetStats st = b.Stats();
    CHECK(s >= least - 0.01 && s < least + 3.0 && st.charged == 12000 && st.wait_us > 0 &&
          st.reads_per_sec == 20000);
  }
  // Peers first (--peer-reads-first): a peer's reads do not wait behind the own reads queued
  // before them, which they do in arrival order; among themselves they keep the rate.
  for (const bool first : {false, true}) {
    ReadBudget b(1000, first ? ReadOrder::kPeersFirst : ReadOrder::kArrival);
    b.Charge(static_cast<uint64_t>(1000 * ReadBudget::kBurstSeconds));  // the idle burst, used up
    std::thread own([&b] { b.Charge(400); });                           // 400 ms of own reads
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto t0 = Clock::now();
    b.Charge(50, ReadClass::kPeer);
    const double s = since(t0);
    own.join();
    CHECK(first ? s < 0.1 : s >= 0.35);
  }
  {
    ReadBudget b(1000, ReadOrder::kPeersFirst);
    const auto t0 = Clock::now();
    b.Charge(100, ReadClass::kPeer);  // the burst
    b.Charge(200, ReadClass::kPeer);  // 200 ms past it
    CHECK(since(t0) >= 0.19);
  }
  {
    // No rate, no order: the reads are counted, by class, and nothing waits.
    ReadBudget b(0, ReadOrder::kArrival, 1);
    const ReadBudget::Admission x = b.Admit(5);
    const auto t0 = Clock::now();
    const ReadBudget::Admission y = b.Admit(3, ReadClass::kPeer);
    b.Charge(2);
    const ReadBudgetStats st = b.Stats();
    CHECK(since(t0) < 0.05 && st.reads_per_sec == 0 && st.depth == 0 && st.charged == 10 && st.peer == 3 &&
          st.wait_us == 0);
  }
  {
    // How busy the device is (HOLDER_LOAD): the reads in flight, and their time summed -- over the
    // time between two samples, the mean number in flight. 6 reads for 50 ms between them.
    ReadBudget b(0);
    const ReadBudgetStats s0 = b.Stats();
    {
      const ReadBudget::Admission x = b.Admit(4);
      const ReadBudget::Admission y = b.Admit(2, ReadClass::kPeer);
      CHECK(b.Stats().in_flight == 6);
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const ReadBudgetStats s1 = b.Stats();
    const double mean = static_cast<double>(s1.read_ns - s0.read_ns) / static_cast<double>(s1.at_ns - s0.at_ns);
    CHECK(s1.in_flight == 0 && s1.read_ns >= 6ull * 50000000 && mean > 4 && mean <= 6);
  }
  {
    // Peers first with no rate: one read at the device at once (depth 1), and a peer's read goes in
    // ahead of an own read that waited longer. The own read goes in once the peer's is done.
    ReadBudget b(0, ReadOrder::kPeersFirst, 1);
    std::atomic<int> seq{0};
    int own_at = 0, peer_at = 0;
    auto held = std::make_unique<ReadBudget::Admission>(b.Admit(4));  // more than the depth: all of it
    std::thread own([&] {
      const ReadBudget::Admission a = b.Admit(1);
      own_at = ++seq;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::thread peer([&] {
      const ReadBudget::Admission a = b.Admit(1, ReadClass::kPeer);
      peer_at = ++seq;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));  // at the device a while
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool both_waited = seq.load() == 0;
    held.reset();
    own.join();
    peer.join();
    const ReadBudgetStats st = b.Stats();
    CHECK(both_waited && peer_at == 1 && own_at == 2 && st.depth == 1 && st.charged == 6 && st.peer == 1 &&
          st.wait_us >= 100000);
  }
  {
    // Own first, the other way round: an own read goes in ahead of a peer's read that waited
    // longer, and the peer's once the own one is done. A peer's request is then cut into batches
    // of depth / 8 reads (at least one).
    ReadBudget b(0, ReadOrder::kOwnFirst, 1);
    std::atomic<int> seq{0};
    int own_at = 0, peer_at = 0;
    auto held = std::make_unique<ReadBudget::Admission>(b.Admit(4));
    std::thread peer([&] {
      const ReadBudget::Admission a = b.Admit(1, ReadClass::kPeer);
      peer_at = ++seq;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::thread own([&] {
      const ReadBudget::Admission a = b.Admit(1);
      own_at = ++seq;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));  // at the device a while
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool both_waited = seq.load() == 0;
    held.reset();
    own.join();
    peer.join();
    const ReadBudgetStats st = b.Stats();
    CHECK(both_waited && own_at == 1 && peer_at == 2 && st.depth == 1 && st.charged == 6 && st.peer == 1 &&
          b.peer_batch() == 1 && ReadBudget(0, ReadOrder::kOwnFirst, 64).peer_batch() == 8 &&
          ReadBudget(0, ReadOrder::kPeersFirst, 64).peer_batch() == UINT32_MAX &&
          ReadBudget(0).peer_batch() == UINT32_MAX);
  }
  {
    RawLayout L;
    L.vec_bytes = 1000;
    L.vectors_per_page = 4;
    L.num_pages = 4;
    const std::string path = TempDir() + "/raw.pages";
    RawStore s(path, L, true);
    ReadBudget b(1000000);
    s.SetReadBudget(&b);
    std::vector<uint8_t> v(3 * 1000, 7), out(3 * 1000);
    const std::vector<uint32_t> three = {0, 1, 2};
    CHECK(s.Put(three.data(), 2, v.data(), RawOrigin::kStreamed) == 2);  // buffered: cached
    s.Get(three.data(), 2, out.data());
    CHECK(b.Stats().charged == 0);
    if (s.pages().direct()) {
      CHECK(s.Put(&three[2], 1, v.data(), RawOrigin::kFetched) == 1);  // page 0 is read back
      CHECK(b.Stats().charged == 1);
    } else {
      std::printf("    no O_DIRECT in TMPDIR: no read-back to charge\n");
      CHECK(s.Put(&three[2], 1, v.data(), RawOrigin::kFetched) == 1);
    }
    const uint64_t before = b.Stats().charged;
    if (EvictFromCache(path)) {
      s.Get(three.data(), 3, out.data());  // one run on one page: one read
      CHECK(b.Stats().charged == before + 1 && out == v);
    } else {
      std::printf("    TMPDIR cannot drop cached pages: cache misses not checked\n");
    }
  }
  {
    // A Get puts its reads in flight together, a window at a time: the vectors come back in the
    // order asked for, repeats included, over more pages than one window holds, and a budget
    // charges one read per page the cache lacks, however many runs the page holds (two vectors
    // apart on each page: two runs, one read). The odd pages: the kernel reads ahead at the start
    // of a file and after sequential reads, so no page asked for arrives before its read.
    RawLayout L;
    L.vec_bytes = 1000;
    L.vectors_per_page = 4;
    L.num_pages = 1000;
    const std::string path = TempDir() + "/raw-many.pages";
    RawStore s(path, L, true);
    std::vector<uint32_t> all(L.locations());
    std::vector<uint8_t> vecs(all.size() * L.vec_bytes);
    for (uint32_t loc = 0; loc < all.size(); ++loc) {
      all[loc] = loc;
      for (uint32_t k = 0; k < L.vec_bytes; ++k) vecs[loc * L.vec_bytes + k] = static_cast<uint8_t>(loc * 31 + k * 7);
    }
    CHECK(s.Put(all.data(), all.size(), vecs.data(), RawOrigin::kStreamed) == all.size());
    std::vector<uint32_t> ask;  // two vectors on each of 500 pages, every tenth asked twice
    for (uint32_t p = 0; p < 500; ++p) {
      ask.push_back((2 * p + 1) * L.vectors_per_page + p % 2);
      ask.push_back((2 * p + 1) * L.vectors_per_page + p % 2 + 2);
    }
    for (size_t i = 0; i < 500; i += 10) ask.push_back(ask[i]);
    std::shuffle(ask.begin(), ask.end(), std::mt19937(7));
    auto right = [&](const std::vector<uint8_t>& out) {
      for (size_t i = 0; i < ask.size(); ++i)
        if (std::memcmp(&out[i * L.vec_bytes], &vecs[ask[i] * L.vec_bytes], L.vec_bytes) != 0) return false;
      return true;
    };
    std::vector<uint8_t> out(ask.size() * L.vec_bytes);
    s.Get(ask.data(), ask.size(), out.data());
    CHECK(right(out));
    ReadBudget b(1000000);
    s.SetReadBudget(&b);
    if (EvictFromCache(path)) {
      std::fill(out.begin(), out.end(), 0);
      s.Get(ask.data(), ask.size(), out.data());
      CHECK(right(out) && b.Stats().charged == 500);
    } else {
      std::printf("    TMPDIR cannot drop cached pages: cache misses not checked\n");
    }
  }
  {
    Fixture& f = GetFixture();
    auto ref = OpenNode(f, {0, 1, 2, 3}, true);
    auto node = OpenNode(f, {0, 1, 2, 3}, true, "", 2000);  // a burst of 200 reads
    bool same = true;
    for (uint32_t qi = 0; qi < f.nq; ++qi) {
      SearchParams sp;
      sp.k = 10;
      sp.nprobe = 16;
      sp.rerank = 400;
      sp.rr.heuristic = false;
      std::vector<uint32_t> ia(10), ib(10);
      std::vector<float> da(10), db(10);
      QueryStats qa, qb;
      const float* q = &f.queries[qi * f.dim];
      const uint32_t na = node->SearchLocal(0, q, sp, ia.data(), da.data(), &qa);
      const uint32_t nb = ref->SearchLocal(0, q, sp, ib.data(), db.data(), &qb);
      same = same && na == nb && ia == ib && da == db;
    }
    // A node with no rate counts its reads too: the same reads, none of them waited for.
    const ReadBudgetStats rs = node->read_budget_stats(), rr = ref->read_budget_stats();
    CHECK(same && rs.reads_per_sec == 2000 && rs.charged > 400 && rs.wait_us > 0 && rr.reads_per_sec == 0 &&
          rr.charged == rs.charged && rr.wait_us == 0);
  }
}

// Minimal blocking client for the wire test.
rtier::Frame Call(int fd, rtier::Op op, const rtier::BodyWriter& w, uint64_t id) {
  rtier::Frame req;
  req.type = op;
  req.req_id = id;
  req.epoch = 7;
  req.body = w.buf;
  rtier::WriteFrame(fd, req);
  rtier::Frame resp;
  if (!rtier::ReadFrame(fd, &resp)) throw std::runtime_error("server closed the connection");
  return resp;
}

// A streamed reply (wire.h): its frames, up to the first that is not flagged more.
std::vector<rtier::Frame> CallStream(int fd, rtier::Op op, const rtier::BodyWriter& w, uint64_t id) {
  std::vector<rtier::Frame> frames{Call(fd, op, w, id)};
  while (frames.back().status == rtier::kOk && (frames.back().flags & rtier::kFlagMore)) {
    rtier::Frame f;
    if (!rtier::ReadFrame(fd, &f)) throw std::runtime_error("server closed the connection");
    CHECK(f.req_id == id && f.type == op && (f.flags & rtier::kFlagResponse));
    frames.push_back(std::move(f));
  }
  return frames;
}

int Connect(int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (fd < 0 || ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
    throw std::runtime_error("cannot connect to the test server");
  return fd;
}

// A streamed reply's frames (wire.h): one goes when it is full, one whose first entry has waited
// kStreamLingerMs goes on its own, and the last is the reply; every one but the last is flagged
// more. A write that fails ends the listing; without a writer everything is in the last one.
void TestStreamer() {
  struct Count {  // a batch that counts its entries
    uint32_t n = 0;
    size_t size() const { return n; }
    void Encode(rtier::BodyWriter* w, bool last) const {
      w->Put<uint32_t>(n);
      w->Put<uint8_t>(last ? 1 : 0);
    }
    void Clear() { n = 0; }
  };
  auto one = [](Count& c) { ++c.n; };
  auto entries = [](const std::vector<uint8_t>& body) {
    rtier::BodyReader r(body.data(), body.size());
    return r.Get<uint32_t>();
  };
  rtier::Frame req;
  req.type = rtier::kRawMissing;
  req.req_id = 9;
  req.epoch = 4;
  std::mutex mu;
  std::vector<rtier::Frame> sent;
  auto count = [&] {
    std::lock_guard<std::mutex> l(mu);
    return sent.size();
  };
  {
    rtier::Streamer<Count> s(req, [&](const rtier::Frame& f) {
      std::lock_guard<std::mutex> l(mu);
      sent.push_back(f);
    }, 10);
    for (int i = 0; i < 25; ++i) s.Add(one);  // two full frames; five entries wait
    CHECK(count() == 2);
    for (int i = 0; i < 100 && count() < 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    CHECK(count() == 3);  // they went after kStreamLingerMs
    s.Add(one);
    const std::vector<uint8_t> last = s.Last();
    rtier::BodyReader r(last.data(), last.size());
    CHECK(r.Get<uint32_t>() == 1 && r.Get<uint8_t>() == 1);
  }
  CHECK(entries(sent[0].body) == 10 && entries(sent[1].body) == 10 && entries(sent[2].body) == 5);
  for (const rtier::Frame& f : sent)
    CHECK(f.type == rtier::kRawMissing && f.req_id == 9 && f.epoch == 4 &&
          f.flags == (rtier::kFlagResponse | rtier::kFlagMore));
  {
    rtier::Streamer<Count> s(req, [](const rtier::Frame&) { throw std::runtime_error("gone"); }, 2);
    bool stopped = false;
    try {
      for (int i = 0; i < 4; ++i) s.Add(one);
    } catch (const std::runtime_error&) {
      stopped = true;
    }
    CHECK(stopped);
  }
  {
    rtier::Streamer<Count> s(req, {}, 2);
    for (int i = 0; i < 5; ++i) s.Add(one);
    CHECK(entries(s.Last()) == 5);
  }
}

void TestWire() {
  Fixture& f = GetFixture();
  auto e = OpenNode(f, {0, 1, 2, 3}, true);
  rtier::NodeServer server(e.get());
  const int port = server.ListenTcp("127.0.0.1", 0);
  std::thread serve([&] { server.Serve(); });

  const int fd = Connect(port);

  rtier::BodyWriter empty;
  rtier::Frame r = Call(fd, rtier::kPing, empty, 1);
  CHECK(r.status == rtier::kOk && r.req_id == 1 && r.epoch == 7 && (r.flags & rtier::kFlagResponse));
  r = Call(fd, rtier::kInfo, empty, 2);
  const std::string info(r.body.begin(), r.body.end());
  CHECK(info.find("\"dim\":16") != std::string::npos);
  CHECK(info.find("\"graph_loaded\":true") != std::string::npos);
  // HOLDER_LOAD (lazy-balanced-global polls it): asked here, and through a peer pool as another
  // node asks; nothing is reading.
  r = Call(fd, rtier::kHolderLoad, empty, 99);
  CHECK(r.status == rtier::kOk && r.body.size() == 3 * sizeof(uint64_t));
  {
    rtier::PeerPool pool;
    const fusion::HolderLoad h1 = pool.HolderLoad("127.0.0.1:" + std::to_string(port));
    const fusion::HolderLoad h2 = pool.HolderLoad("127.0.0.1:" + std::to_string(port));
    CHECK(h1.at_ns > 0 && h2.at_ns > h1.at_ns && h2.read_ns >= h1.read_ns && h2.in_flight == 0);
  }

  rtier::BodyWriter nav;
  nav.Put<uint32_t>(8);
  nav.Put<uint32_t>(0);
  nav.Put<uint32_t>(0xFFFFFFFFu);  // the newest graph
  nav.PutBytes(&f.queries[0], f.dim * sizeof(float));
  r = Call(fd, rtier::kNavigate, nav, 3);
  CHECK(r.status == rtier::kOk);
  rtier::BodyReader br(r.body.data(), r.body.size());
  const uint32_t n = br.Get<uint32_t>();
  CHECK(n == 8 && br.remaining() == 8 * 4);

  rtier::BodyWriter bad;  // query of the wrong length
  bad.Put<uint32_t>(8);
  bad.Put<uint32_t>(0);
  bad.PutBytes(&f.queries[0], 3);
  r = Call(fd, rtier::kNavigate, bad, 4);
  CHECK(r.status == rtier::kBadRequest);

  rtier::BodyWriter ev;
  ev.Put<uint32_t>(0);
  r = Call(fd, rtier::kEvictPartition, ev, 5);
  CHECK(r.status == rtier::kOk && r.body.size() == 1 && r.body[0] == 1);
  for (uint32_t p = 1; p < f.num_parts; ++p) {  // evict the rest: the codes stay, cached
    rtier::BodyWriter evp;
    evp.Put<uint32_t>(p);
    r = Call(fd, rtier::kEvictPartition, evp, 50 + p);
    CHECK(r.status == rtier::kOk && r.body.size() == 1 && r.body[0] == 1);
  }
  PQStats st = e->pq_stats();
  CHECK(st.live == 0 && st.resident > 0 && st.cached == st.resident);
  const std::string seg0 = JoinPath(f.parts, partfiles::SegmentName(0));
  std::vector<uint32_t> ids0 = ListSegment::Load(seg0).ids;
  std::sort(ids0.begin(), ids0.end());
  ids0.erase(std::unique(ids0.begin(), ids0.end()), ids0.end());
  auto load0 = [&](uint8_t pq_source, const std::string& path) {
    rtier::BodyWriter w;
    w.Put<uint32_t>(0);  // partition
    w.Put<uint32_t>(0);  // version
    w.Put<uint8_t>(pq_source);
    w.PutBytes(path.data(), path.size());
    return w;
  };
  auto set_nodes = [](uint16_t self, const std::vector<std::pair<uint16_t, std::string>>& peers) {
    rtier::BodyWriter w;
    w.Put<uint16_t>(self);
    w.Put<uint16_t>(0);
    w.Put<uint32_t>(static_cast<uint32_t>(peers.size()));
    for (const auto& kv : peers) {
      w.Put<uint16_t>(kv.first);
      w.Put<uint16_t>(0);
      w.Put<uint32_t>(static_cast<uint32_t>(kv.second.size()));
      w.PutBytes(kv.second.data(), kv.second.size());
    }
    return w;
  };
  // The codes and vectors are still here: partition 0 loads again without any transfer.
  r = Call(fd, rtier::kLoadPartition, load0(0, seg0), 6);
  CHECK(r.status == rtier::kOk && e->pq_stats().live == ids0.size());

  // The hand-off: this node is node 1 (SET_NODES) and serves partition 0 from memory as a
  // segment image, in chunks (SEGMENT_GET), every posting naming the node holding its vector --
  // itself.
  r = Call(fd, rtier::kSetNodes, set_nodes(1, {}), 58);
  CHECK(r.status == rtier::kOk);
  std::vector<uint8_t> image0;
  uint64_t size0 = 0, stamp0 = 0;
  for (uint64_t id = 100; size0 == 0 || image0.size() < size0; ++id) {
    rtier::BodyWriter get;
    get.Put<uint32_t>(0);  // partition
    get.Put<uint32_t>(0);  // version
    get.Put<uint64_t>(image0.size());
    get.Put<uint32_t>(4093);
    r = Call(fd, rtier::kSegmentGet, get, id);
    CHECK(r.status == rtier::kOk && r.body.size() > 16);
    if (r.status != rtier::kOk || r.body.size() <= 16) break;
    rtier::BodyReader gr(r.body.data(), r.body.size());
    const uint64_t size = gr.Get<uint64_t>(), stamp = gr.Get<uint64_t>();
    CHECK(size0 == 0 || (size == size0 && stamp == stamp0));
    size0 = size;
    stamp0 = stamp;
    const size_t k = gr.remaining();
    const uint8_t* b = gr.Bytes(k);
    image0.insert(image0.end(), b, b + k);
  }
  const ListSegment file0 = ListSegment::Load(seg0);
  SegmentLoader l0(0, UINT32_MAX, UINT32_MAX);
  l0.Append(image0.data(), image0.size());
  const ListSegment& s0 = l0.segment();
  CHECK(l0.complete() && image0.size() == size0 && s0.list_ids == file0.list_ids && s0.offsets == file0.offsets &&
        s0.ids == file0.ids && s0.locs == file0.locs &&
        std::all_of(s0.holders.begin(), s0.holders.end(), [](uint16_t h) { return h == 1; }));
  rtier::BodyWriter get9;  // a version that is not here
  get9.Put<uint32_t>(0);
  get9.Put<uint32_t>(9);
  get9.Put<uint64_t>(0);
  get9.Put<uint32_t>(4093);
  CHECK(Call(fd, rtier::kSegmentGet, get9, 57).status == rtier::kNotResident);

  // A node without the codes or vectors (and without the index's pages): the build's segment,
  // which records no holder, is refused (the vectors could not be fetched). The one received
  // from node 1 (SEGMENT_PUT, in two pieces) reports the codes absent at SEGMENT_INSTALL;
  // PQ_MISSING lists them and PQ_PUT installs them (as a peer would send them); then the
  // install succeeds.
  const std::string peer1 = "127.0.0.1:" + std::to_string(port);
  auto fresh = OpenNode(f, {}, false, f.index_nopages);
  rtier::NodeServer server2(fresh.get());
  const int port2 = server2.ListenTcp("127.0.0.1", 0);
  std::thread serve2([&] { server2.Serve(); });
  const int fd2 = Connect(port2);
  r = Call(fd2, rtier::kSetNodes, set_nodes(2, {{1, peer1}}), 56);
  CHECK(r.status == rtier::kOk);
  // HOLDER_BITMAPS: node 2 reads node 1's bitmap itself (RAW_BITMAP over its peer pool); one of
  // a node it does not know is refused.
  auto holders = [](std::vector<uint16_t> ids) {
    rtier::BodyWriter w;
    w.Put<uint32_t>(static_cast<uint32_t>(ids.size()));
    for (uint16_t id : ids) {
      w.Put<uint16_t>(id);
      w.Put<uint16_t>(0);
    }
    return w;
  };
  r = Call(fd2, rtier::kHolderBitmaps, holders({1}), 156);
  {
    rtier::BodyReader hr(r.body.data(), r.body.size());
    const uint64_t words = (fresh->raw_stats(false).locations + 63) / 64;
    CHECK(r.status == rtier::kOk && hr.Get<uint64_t>() == words * 8 && fresh->fetch_stats().holder_bitmaps == 1);
  }
  CHECK(Call(fd2, rtier::kHolderBitmaps, holders({7}), 157).status != rtier::kOk);
  r = Call(fd2, rtier::kLoadPartition, load0(0, seg0), 59);
  CHECK(r.status == rtier::kRawAbsent);
  auto put0 = [&](uint64_t off, size_t n) {
    rtier::BodyWriter w;
    w.Put<uint32_t>(0);  // partition
    w.Put<uint32_t>(0);  // version
    w.Put<uint64_t>(off);
    w.PutBytes(image0.data() + off, n);
    return w;
  };
  const size_t piece = image0.size() / 2 + 1;
  r = Call(fd2, rtier::kSegmentPut, put0(0, piece), 60);
  CHECK(r.status == rtier::kOk && r.body.size() == 8);
  rtier::BodyWriter install0;
  install0.Put<uint32_t>(0);
  install0.Put<uint32_t>(0);
  CHECK(Call(fd2, rtier::kSegmentInstall, install0, 65).status != rtier::kOk);  // not whole yet
  CHECK(Call(fd2, rtier::kSegmentPut, put0(piece + 1, 8), 66).status != rtier::kOk);  // not the next byte
  r = Call(fd2, rtier::kSegmentPut, put0(piece, image0.size() - piece), 67);
  CHECK(r.status == rtier::kOk && r.body.size() == 8);
  uint64_t in0 = 0;
  std::memcpy(&in0, r.body.data(), 8);
  CHECK(in0 == image0.size());
  r = Call(fd2, rtier::kSegmentInstall, install0, 68);
  CHECK(r.status == rtier::kPQAbsent);
  rtier::BodyWriter miss;
  miss.Put<uint32_t>(1);  // groups
  miss.Put<uint32_t>(1);  // segments in the group
  miss.Put<uint32_t>(0);  // partition
  miss.Put<uint32_t>(0);  // version
  // The listings stream (wire.h): here in frames of about 100 entries, each entry once.
  server2.SetStreamBatch(100);
  const auto mframes = CallStream(fd2, rtier::kPQMissing, miss, 61);
  std::vector<uint32_t> missing;
  for (const rtier::Frame& mf : mframes) {
    CHECK(mf.status == rtier::kOk);
    rtier::BodyReader mr(mf.body.data(), mf.body.size());
    size_t in_frame = 0;
    for (uint32_t runs = mr.Get<uint32_t>(); runs > 0; --runs) {
      CHECK(mr.Get<uint32_t>() == 0);  // the only group
      const uint32_t n = mr.Get<uint32_t>();
      const size_t at = missing.size();
      missing.resize(at + n);
      std::memcpy(missing.data() + at, mr.Bytes(n * 4u), n * 4u);
      in_frame += n;
    }
    CHECK(mr.remaining() == 0 && in_frame < 125);
  }
  const uint32_t nmiss = static_cast<uint32_t>(missing.size());
  std::sort(missing.begin(), missing.end());
  CHECK(mframes.size() > 1 && missing == ids0);
  const uint32_t m = e->pq_stats().m;
  std::vector<uint8_t> codes(nmiss * m);
  e->PQGet(missing.data(), nmiss, codes.data());
  rtier::BodyWriter put;
  put.Put<uint32_t>(nmiss);
  put.Put<uint32_t>(m);
  put.PutBytes(missing.data(), nmiss * 4u);
  put.PutBytes(codes.data(), codes.size());
  r = Call(fd2, rtier::kPQPut, put, 62);
  CHECK(r.status == rtier::kOk && r.body.size() == 8);
  rtier::BodyReader pr(r.body.data(), r.body.size());
  CHECK(pr.Get<uint32_t>() == nmiss && pr.Get<uint32_t>() == 0);
  rtier::BodyWriter get;  // PQ_GET returns what was installed
  get.Put<uint32_t>(nmiss);
  get.PutBytes(missing.data(), nmiss * 4u);
  r = Call(fd2, rtier::kPQGet, get, 63);
  CHECK(r.status == rtier::kOk && r.body.size() == 4 + codes.size());
  CHECK(std::memcmp(r.body.data() + 4, codes.data(), codes.size()) == 0);
  r = Call(fd2, rtier::kSegmentInstall, install0, 64);
  CHECK(r.status == rtier::kOk);
  st = fresh->pq_stats();
  CHECK(st.live == ids0.size() && st.staged == 0 && st.received == ids0.size());

  // RERANK on the new node fetches the vectors it lacks from the first node over the wire
  // (the node server's peer pool) and answers like the first node.
  const std::vector<uint32_t> first64(ids0.begin(), ids0.begin() + 64);
  const std::vector<uint32_t> lists64 = ListsNaming(f, 0, first64);
  auto rerank = [&](int conn, uint64_t id, uint32_t* fetched) {
    rtier::BodyWriter w;
    w.Put<uint32_t>(10);
    w.Put<uint32_t>(64);
    w.PutBytes(ids0.data(), 64 * 4);
    w.Put<uint32_t>(static_cast<uint32_t>(lists64.size()));
    w.PutBytes(lists64.data(), lists64.size() * 4);
    const std::vector<uint32_t> versions64(lists64.size(), 0);
    w.PutBytes(versions64.data(), versions64.size() * 4);
    w.PutBytes(&f.queries[0], f.dim * sizeof(float));
    rtier::Frame resp = Call(conn, rtier::kRerank, w, id);
    CHECK(resp.status == rtier::kOk && resp.body.size() == 4 + 10 * 8 + 8);
    *fetched = 0;
    if (resp.body.size() >= 8) std::memcpy(fetched, resp.body.data() + resp.body.size() - 4, 4);
    resp.body.resize(resp.body.size() - 8);  // the counters
    return resp.body;
  };
  uint32_t fetched1 = 0, fetched2 = 0, fetched3 = 0;
  const auto want = rerank(fd, 70, &fetched1);
  const auto got = rerank(fd2, 71, &fetched2);
  CHECK(want == got && fetched1 == 0 && fetched2 > 0 && fetched2 <= 64);
  CHECK(fresh->raw_stats(true).fetches == 1 && e->raw_stats(true).served >= fetched2);
  CHECK(rerank(fd2, 72, &fetched3) == want && fetched3 == 0);

  // The stream: RAW_MISSING lists what is still missing, by holder (node 1 here), RAW_GET
  // reads it from the first node, RAW_PUT installs it.
  const std::vector<uint32_t> locs0 = Named(f, {0}).second;
  rtier::BodyWriter rmiss;
  rmiss.Put<uint32_t>(1);
  rmiss.Put<uint32_t>(0);  // partition 0
  const auto rframes = CallStream(fd2, rtier::kRawMissing, rmiss, 73);
  std::vector<uint32_t> rlocs, rlists;
  for (const rtier::Frame& rf : rframes) {
    CHECK(rf.status == rtier::kOk);
    rtier::BodyReader rr(rf.body.data(), rf.body.size());
    for (uint32_t groups = rr.Get<uint32_t>(); groups > 0; --groups) {
      CHECK(rr.Get<uint16_t>() == 1);  // node 1 holds them all
      rr.Get<uint16_t>();
      const uint32_t n = rr.Get<uint32_t>();
      const size_t at = rlocs.size();
      rlocs.resize(at + n);
      rlists.resize(at + n);
      std::memcpy(rlocs.data() + at, rr.Bytes(n * 4u), n * 4u);
      std::memcpy(rlists.data() + at, rr.Bytes(n * 4u), n * 4u);
    }
    CHECK(rr.remaining() == 0);
  }
  const uint32_t nraw = static_cast<uint32_t>(rlocs.size());
  std::vector<uint32_t> once(rlocs);
  std::sort(once.begin(), once.end());
  CHECK(rframes.size() > 1 && nraw == locs0.size() - fetched2 &&
        std::adjacent_find(once.begin(), once.end()) == once.end());
  for (uint32_t i = 0; i < nraw; i += 97) CHECK(ListNamingLoc(f, 0, rlocs[i]) != kInvalidId);
  // Both ways of streaming: RAW_PULL has this node fetch the first half itself (from the first
  // node, through its peer pool); RAW_GET from the first node and RAW_PUT bring the rest.
  const uint32_t half = nraw / 2, rest = nraw - half;
  rtier::BodyWriter rpull;
  rpull.Put<uint32_t>(half);
  rpull.PutBytes(rlocs.data(), half * 4u);
  rpull.PutBytes(rlists.data(), half * 4u);
  r = Call(fd2, rtier::kRawPull, rpull, 78);
  CHECK(r.status == rtier::kOk && r.body.size() == 8);
  rtier::BodyReader pl(r.body.data(), r.body.size());
  CHECK(pl.Get<uint32_t>() == half && pl.Get<uint32_t>() == 0);
  rtier::BodyWriter rget;
  rget.Put<uint32_t>(rest);
  rget.PutBytes(rlocs.data() + half, rest * 4u);
  r = Call(fd, rtier::kRawGet, rget, 74);
  const uint32_t vb = fresh->vec_bytes();
  CHECK(r.status == rtier::kOk && r.body.size() == 4 + static_cast<size_t>(rest) * vb);
  rtier::BodyWriter rput;
  rput.Put<uint32_t>(rest);
  rput.Put<uint32_t>(vb);
  rput.PutBytes(rlocs.data() + half, rest * 4u);
  rput.PutBytes(r.body.data() + 4, static_cast<size_t>(rest) * vb);
  r = Call(fd2, rtier::kRawPut, rput, 75);
  CHECK(r.status == rtier::kOk && r.body.size() == 8);
  rtier::BodyReader pr2(r.body.data(), r.body.size());
  CHECK(pr2.Get<uint32_t>() == rest && pr2.Get<uint32_t>() == 0);
  const RawStats raw = fresh->raw_stats(true);
  CHECK(raw.present == locs0.size() && raw.pending == 0 && raw.streamed == nraw &&
        raw.fetches == 1);  // what RAW_PULL brought counts as streamed, not as fetched on demand
  r = Call(fd2, rtier::kRawPull, rpull, 79);  // nothing left to pull
  CHECK(r.status == rtier::kOk && r.body.size() == 8);
  rtier::BodyReader pl2(r.body.data(), r.body.size());
  CHECK(pl2.Get<uint32_t>() == 0 && pl2.Get<uint32_t>() == half);
  // A vector nobody told this node about cannot be had here.
  const std::vector<uint32_t> locs3 = Named(f, {3}).second;
  uint32_t other = kInvalidId;
  for (uint32_t l : locs3)
    if (!std::binary_search(locs0.begin(), locs0.end(), l)) other = l;
  rtier::BodyWriter rget2;  // RAW_GET serves only what is here: there is no chain to follow
  rget2.Put<uint32_t>(1);
  rget2.Put<uint32_t>(other);
  r = Call(fd2, rtier::kRawGet, rget2, 76);
  CHECK(other != kInvalidId && r.status == rtier::kRawAbsent);
  rtier::BodyWriter rpull2;  // nor pulled: its list's partition is not here
  rpull2.Put<uint32_t>(1);
  rpull2.Put<uint32_t>(other);
  rpull2.Put<uint32_t>(ListNamingLoc(f, 3, other));
  r = Call(fd2, rtier::kRawPull, rpull2, 80);
  CHECK(r.status == rtier::kNotResident);
  // RAW_HELD_BY before node 1 leaves: every posting naming it has its vector here now.
  rtier::BodyWriter held;
  held.Put<uint16_t>(1);
  held.Put<uint16_t>(0);
  const auto hframes = CallStream(fd2, rtier::kRawHeldBy, held, 81);
  CHECK(hframes.size() == 1 && hframes[0].status == rtier::kOk && hframes[0].body.size() == 12);
  rtier::BodyReader hr(hframes[0].body.data(), hframes[0].body.size());
  CHECK(hr.Get<uint64_t>() > 0 && hr.Get<uint32_t>() == 0);
  // RAW_CHECK: of these, the ones not here.
  rtier::BodyWriter check;
  check.Put<uint32_t>(3);
  check.Put<uint32_t>(other);
  check.Put<uint32_t>(locs0[0]);
  check.Put<uint32_t>(other);
  r = Call(fd2, rtier::kRawCheck, check, 77);
  CHECK(r.status == rtier::kOk && r.body.size() == 8);
  rtier::BodyReader cr(r.body.data(), r.body.size());
  CHECK(cr.Get<uint32_t>() == 1 && cr.Get<uint32_t>() == other);
  // RAW_TRAFFIC: what node 1 served (the RERANK's fetch, the pull, the RAW_GET) all went to
  // node 2 (fetched, pulled, put), and the refused RAW_GET moved nothing.
  auto traffic = [](int conn, uint64_t id) {
    rtier::BodyWriter none;
    rtier::Frame t = Call(conn, rtier::kRawTraffic, none, id);
    CHECK(t.status == rtier::kOk && t.body.size() == 16);
    rtier::BodyReader tr(t.body.data(), t.body.size());
    const uint64_t sent = tr.Get<uint64_t>();
    return std::make_pair(sent, tr.Get<uint64_t>());
  };
  const uint64_t moved = e->raw_stats(false).served * vb;
  CHECK(moved >= static_cast<uint64_t>(fetched2 + nraw) * vb);
  CHECK(traffic(fd, 82) == std::make_pair(moved, uint64_t{0}));
  CHECK(traffic(fd2, 83) == std::make_pair(uint64_t{0}, moved));
  r = Call(fd2, rtier::kPQRelease, empty, 65);
  CHECK(r.status == rtier::kOk && r.body.size() == 8);
  r = Call(fd2, rtier::kInfo, empty, 66);
  const std::string info2(r.body.begin(), r.body.end());
  CHECK(info2.find("\"pq\":{\"m\":8,") != std::string::npos);
  CHECK(info2.find("\"staged\":0,") != std::string::npos);
  CHECK(info2.find("\"raw\":{\"vec_bytes\":64,") != std::string::npos);
  CHECK(info2.find("\"payload\":\"lists+locations\"") != std::string::npos);
  ::close(fd2);
  server2.Stop();
  serve2.join();

  // Bootstrap over the wire: PQ_FROM_INDEX stages the codes partition 0's segment names, its
  // load copies none, and RAW_SAVE saves the presence bits of its vectors next to the raw file
  // -- of a node that has one: the first node's is anonymous.
  NodeOptions bo = e->options();
  bo.raw_file = JoinPath(TempDir(), "raw.pages");
  auto boot = NodeEngine::Open(bo);
  rtier::NodeServer server3(boot.get());
  const int port3 = server3.ListenTcp("127.0.0.1", 0);
  std::thread serve3([&] { server3.Serve(); });
  const int fd3 = Connect(port3);
  rtier::BodyWriter pfi;
  pfi.Put<uint32_t>(1);
  pfi.Put<uint32_t>(static_cast<uint32_t>(seg0.size()));
  pfi.PutBytes(seg0.data(), seg0.size());
  r = Call(fd3, rtier::kPQFromIndex, pfi, 90);
  rtier::BodyReader fr(r.body.data(), r.body.size());
  CHECK(r.status == rtier::kOk && r.body.size() == 8 && fr.Get<uint64_t>() == ids0.size());
  r = Call(fd3, rtier::kLoadPartition, load0(1, seg0), 91);
  CHECK(r.status == rtier::kOk && boot->pq_stats().from_index == ids0.size());
  r = Call(fd3, rtier::kRawSave, empty, 92);
  rtier::BodyReader sr(r.body.data(), r.body.size());
  CHECK(r.status == rtier::kOk && r.body.size() == 8 && sr.Get<uint64_t>() == boot->raw_stats(false).present &&
        FileExists(RawStore::BitmapPath(bo.raw_file)));
  r = Call(fd, rtier::kRawSave, empty, 93);
  CHECK(r.status == rtier::kInternal);
  // PQ_SAVE writes the codes where the request says; a directory that is not there fails.
  auto pq_save = [&](const std::string& p, uint64_t id) {
    rtier::BodyWriter ps;
    ps.Put<uint32_t>(static_cast<uint32_t>(p.size()));
    ps.PutBytes(p.data(), p.size());
    return Call(fd3, rtier::kPQSave, ps, id);
  };
  const std::string pq_path = JoinPath(TempDir(), "pq.codes");
  r = pq_save(pq_path, 95);
  rtier::BodyReader saved(r.body.data(), r.body.size());
  CHECK(r.status == rtier::kOk && r.body.size() == 8 && saved.Get<uint64_t>() == ids0.size() && FileExists(pq_path));
  CHECK(pq_save(JoinPath(TempDir(), "none/pq.codes"), 96).status == rtier::kInternal);
  r = Call(fd3, rtier::kInfo, empty, 94);
  CHECK(std::string(r.body.begin(), r.body.end()).find("\"restored\":0}") != std::string::npos);
  CHECK(std::string(r.body.begin(), r.body.end()).find("\"from_index\":" + std::to_string(ids0.size()) +
                                                      ",\"restored\":0,") != std::string::npos);
  ::close(fd3);
  server3.Stop();
  serve3.join();

  r = Call(fd, static_cast<rtier::Op>(0x7f), empty, 7);
  CHECK(r.status == rtier::kBadRequest);

  ::close(fd);
  server.Stop();
  serve.join();
}

// A RERANK fetches the raw vectors it lacks before it takes an engine worker: on a node with one
// worker, a FILTER completes while a RERANK waits at the holder. Holding the worker, the RERANK
// would keep it until the holder answered.
void TestFetchHoldsNoWorker() {
  Fixture& f = GetFixture();
  static const PartitionManifest man = PartitionManifest::Load(f.parts);
  auto src = OpenNode(f, {0, 1, 2, 3}, true);
  src->SetNodes(1, {});
  auto dst = OpenNode(f, {}, false, f.index_nopages, 0, 1);
  dst->SetNodes(2, {{1, "node-1"}});
  StageFrom(f, dst.get(), src.get(), {2, 3});
  // A query's lists in the moved partitions, its candidates from dst's FILTER and the old
  // owner's answer, before the server shares dst's only worker.
  const float* q = &f.queries[0];
  std::vector<uint32_t> lists(16), mine;
  const uint32_t nl = src->Navigate(q, 16, 0, lists.data());
  for (uint32_t i = 0; i < nl; ++i)
    if (man.list_part[lists[i]] >= 2) mine.push_back(lists[i]);
  const uint32_t nm = static_cast<uint32_t>(mine.size());
  const std::vector<uint32_t> versions(nm, 0);
  std::vector<uint32_t> cand(200), want_ids(10);
  std::vector<float> pqd(200), want_d(10);
  FilterStats fs;
  const uint32_t nc = dst->Filter(0, q, mine.data(), nullptr, nm, 200, cand.data(), pqd.data(), &fs);
  RerankStats rs;
  const uint32_t nw =
      src->Rerank(0, q, cand.data(), nc, 10, mine.data(), nullptr, nm, want_ids.data(), want_d.data(), &rs);
  CHECK(nm > 0 && nc > 0 && nw == 10);

  rtier::NodeServer server(dst.get());
  // The holder answers only when let go. (This fetcher replaces the server's.)
  std::mutex mu;
  std::condition_variable cv;
  bool waiting = false, go = false;
  dst->SetRawFetcher([&](const std::string&, const uint32_t* locs, size_t n, uint8_t* out) {
    {
      std::unique_lock<std::mutex> l(mu);
      waiting = true;
      cv.notify_all();
      cv.wait(l, [&] { return go; });
    }
    src->RawGet(locs, n, out);
  });
  const int port = server.ListenTcp("127.0.0.1", 0);
  std::thread serve([&] { server.Serve(); });
  const int a = Connect(port), b = Connect(port);

  rtier::BodyWriter rr;
  rr.Put<uint32_t>(10);
  rr.Put<uint32_t>(nc);
  rr.PutBytes(cand.data(), nc * 4);
  rr.Put<uint32_t>(nm);
  rr.PutBytes(mine.data(), nm * 4);
  rr.PutBytes(versions.data(), nm * 4);
  rr.PutBytes(q, f.dim * sizeof(float));
  rtier::Frame reranked;
  std::thread first([&] { reranked = Call(a, rtier::kRerank, rr, 1); });
  {
    std::unique_lock<std::mutex> l(mu);
    CHECK(cv.wait_for(l, std::chrono::seconds(30), [&] { return waiting; }));
  }
  rtier::BodyWriter fr;
  fr.Put<uint32_t>(200);
  fr.Put<uint32_t>(nm);
  fr.PutBytes(mine.data(), nm * 4);
  fr.PutBytes(versions.data(), nm * 4);
  fr.PutBytes(q, f.dim * sizeof(float));
  std::promise<rtier::Frame> filtered;
  std::future<rtier::Frame> done = filtered.get_future();
  std::thread second([&] { filtered.set_value(Call(b, rtier::kFilter, fr, 2)); });
  const bool worker_free = done.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  {
    std::lock_guard<std::mutex> l(mu);
    go = true;
  }
  cv.notify_all();
  first.join();
  second.join();
  CHECK(worker_free && done.get().status == rtier::kOk);

  // The RERANK answers as the old owner does, and counts what it fetched before the worker.
  CHECK(reranked.status == rtier::kOk);
  rtier::BodyReader br(reranked.body.data(), reranked.body.size());
  const uint32_t cnt = br.Get<uint32_t>();
  std::vector<uint32_t> got_ids(cnt);
  std::vector<float> got_d(cnt);
  std::memcpy(got_ids.data(), br.Bytes(cnt * 4), cnt * 4);
  std::memcpy(got_d.data(), br.Bytes(cnt * 4), cnt * 4);
  br.Get<uint32_t>();  // pages read
  const uint32_t fetched = br.Get<uint32_t>();
  CHECK(cnt == nw && got_ids == want_ids && got_d == want_d && fetched > 0 &&
        fetched == dst->raw_stats(true).fetched);
  ::close(a);
  ::close(b);
  server.Stop();
  serve.join();
}

// The navigation graph's lists for every query at `graph`.
std::vector<std::vector<uint32_t>> NavigateAll(const Fixture& f, NodeEngine& e, uint32_t graph) {
  std::vector<std::vector<uint32_t>> out;
  for (uint32_t q = 0; q < f.nq; ++q) {
    std::vector<uint32_t> lists(16);
    const uint32_t n = e.Navigate(&f.queries[q * f.dim], 16, 40, lists.data(), graph);
    lists.resize(n);
    out.push_back(lists);
  }
  return out;
}

// A graph transfer between two nodes as the agents relay it (U16): GRAPH_GET's chunks from the
// source's memory, each GRAPH_PUT into the destination's as it comes, then GRAPH_INSTALL. Every
// chunk comes from one graph (the stamp).
void TransferGraph(const NodeEngine& from, NodeEngine& to, uint32_t version, size_t chunk) {
  std::vector<uint8_t> buf;
  uint64_t off = 0, size = 0, first = 0;
  do {
    uint64_t stamp = 0;
    size = from.ReadGraph(version, off, chunk, &buf, &stamp);
    if (off == 0) first = stamp;
    CHECK(stamp == first && !buf.empty());
    CHECK(to.PutGraph(off, buf.data(), buf.size()) == off + buf.size());
    off += buf.size();
  } while (off < size);
  to.InstallGraph(version, size);
}

std::vector<std::pair<float, size_t>> Knn(const HnswIndex& g, const float* q, size_t k) {
  auto pq = g.searchKnn(q, k);
  std::vector<std::pair<float, size_t>> out;
  for (; !pq.empty(); pq.pop()) out.emplace_back(pq.top().first, pq.top().second);
  return out;
}

// The graph from memory to memory (U16, fusion/graph_image.h): the image read from a loaded graph
// is, at every offset, what saveIndex writes; a graph built from it in pieces of any size is the
// one loadIndex builds from the file; and a node that gets its graph that way from another, chunk
// by chunk, navigates as the other does.
void TestGraphTransfer() {
  Fixture& f = GetFixture();
  const std::string file = JoinPath(f.index, files::kGraph);
  const auto space = MakeL2Space(DType::kFloat, f.dim);
  HnswIndex g(space.get(), file, false, 0);
  const GraphImage img(g);
  std::vector<uint8_t> all(img.size());
  img.Read(g, 0, all.size(), all.data());
  const std::string saved = JoinPath(TempDir(), "graph-saved.hnsw");
  g.saveIndex(saved);
  CHECK(ReadFile(saved) == all && ReadFile(file) == all);
  for (size_t chunk : {size_t{1}, size_t{7}, size_t{4093}, size_t{1} << 16}) {
    std::vector<uint8_t> got, piece;
    for (uint64_t off = 0; off < all.size(); off += chunk) {
      piece.resize(std::min<uint64_t>(chunk, all.size() - off));
      img.Read(g, off, piece.size(), piece.data());
      got.insert(got.end(), piece.begin(), piece.end());
    }
    CHECK(got == all);
  }
  CHECK(Throws([&] {
    uint8_t b;
    img.Read(g, all.size(), 1, &b);
  }));

  const size_t count = g.cur_element_count;
  size_t upper = 0;
  for (size_t i = 0; i < count; ++i) upper += g.element_levels_[i] > 0;
  CHECK(upper > 0);  // the fixture's graph has upper levels: link records of both kinds
  g.setEf(40);
  for (size_t piece : {size_t{1}, size_t{13}, size_t{4096}, all.size()}) {
    GraphLoader ld(space.get(), count + 100);
    for (uint64_t off = 0; off < all.size(); off += piece) {
      CHECK(!ld.complete());
      ld.Append(all.data() + off, static_cast<size_t>(std::min<uint64_t>(piece, all.size() - off)));
    }
    CHECK(ld.complete() && ld.received() == all.size());
    const std::unique_ptr<HnswIndex> h = ld.Take();
    CHECK(h->cur_element_count == count && h->max_elements_ == count + 100 && h->maxlevel_ == g.maxlevel_ &&
          h->enterpoint_node_ == g.enterpoint_node_ && h->num_deleted_ == g.num_deleted_ &&
          h->label_lookup_ == g.label_lookup_);
    CHECK(std::memcmp(h->data_level0_memory_, g.data_level0_memory_, count * g.size_data_per_element_) == 0);
    bool same = true;
    for (size_t i = 0; i < count && same; ++i) {
      same = h->element_levels_[i] == g.element_levels_[i];
      if (same && g.element_levels_[i] > 0)
        same = std::memcmp(h->linkLists_[i], g.linkLists_[i], g.size_links_per_element_ * g.element_levels_[i]) == 0;
    }
    CHECK(same);
    h->setEf(40);
    for (uint32_t q = 0; q < f.nq; ++q) CHECK(Knn(*h, &f.queries[q * f.dim], 10) == Knn(g, &f.queries[q * f.dim], 10));
  }
  {
    // The room loadIndex gives: the graph's own when the one asked is smaller than its count.
    GraphLoader ld(space.get(), 0);
    ld.Append(all.data(), all.size());
    CHECK(ld.Take()->max_elements_ == g.max_elements_);
  }
  // Refused: a byte past the end, a graph not complete (given up, it frees what it holds), the
  // graph of vectors of another size.
  {
    GraphLoader ld(space.get(), count);
    ld.Append(all.data(), all.size());
    const uint8_t extra = 0;
    CHECK(Throws([&] { ld.Append(&extra, 1); }));
  }
  {
    GraphLoader ld(space.get(), count);
    ld.Append(all.data(), all.size() - 9);
    CHECK(!ld.complete() && Throws([&] { ld.Take(); }));
  }
  {
    const auto wide = MakeL2Space(DType::kFloat, f.dim * 2);
    GraphLoader ld(wide.get(), count);
    CHECK(Throws([&] { ld.Append(all.data(), all.size()); }));
  }

  // Between nodes: one with no graph gets the entry's.
  auto entry = OpenNode(f, {}, true);
  auto fresh = OpenNode(f, {}, false);
  CHECK(!fresh->has_graph());
  const auto want = NavigateAll(f, *entry, 0);
  TransferGraph(*entry, *fresh, 0, 1000);
  const GraphState gs = fresh->graph_state();
  CHECK(gs.loaded && gs.version == 0 && gs.patch == 0 && gs.count == entry->graph_state().count &&
        gs.capacity == entry->graph_state().capacity);
  CHECK(NavigateAll(f, *fresh, 0) == want);
  // A version the source does not have; bytes out of order; an install before the graph is whole,
  // and after a partial one was dropped.
  std::vector<uint8_t> b;
  uint64_t s0 = 0, s1 = 0;
  CHECK(Throws([&] { entry->ReadGraph(1, 0, 64, &b, &s0); }));
  const uint64_t size = entry->ReadGraph(0, 0, 64, &b, &s0);
  CHECK(b.size() == 64 && size == fresh->ReadGraph(0, 0, 1, &b, &s1));
  entry->ReadGraph(0, 0, 64, &b, &s0);
  auto third = OpenNode(f, {}, false);
  CHECK(third->PutGraph(0, b.data(), b.size()) == 64);
  CHECK(Throws([&] { third->PutGraph(1000, b.data(), b.size()); }));
  CHECK(Throws([&] { third->InstallGraph(0, size); }));
  CHECK(third->PutGraph(0, nullptr, 0) == 0);
  CHECK(Throws([&] { third->InstallGraph(0, size); }));
  CHECK(!third->has_graph());
  // The stamp changes with the graph: a transfer across a reload would see it.
  entry->LoadGraph(file);
  entry->ReadGraph(0, 0, 64, &b, &s1);
  CHECK(s1 != s0);
}

// Graph patches (U14 major epochs): the router edits its own graph and exports a patch; an entry
// stages it next to its graph -- its own version still searches the graph alone, the next one
// searches through the patch, exactly as the router's edited graph -- and merges it in place
// while queries search through it.
void TestGraphPatches() {
  Fixture& f = GetFixture();
  auto router = OpenNode(f, {}, true);
  auto entry = OpenNode(f, {}, true);
  auto later = OpenNode(f, {}, false);  // joins after the merge: the graph from the entry's memory
  const uint32_t nl = router->num_lists();
  const GraphState g0 = router->graph_state();
  CHECK(g0.loaded && g0.version == 0 && g0.patch == 0 && g0.count == nl && g0.deleted == 0);
  CHECK(g0.capacity >= nl + nl / 5);  // the default headroom, 20%

  const auto before = NavigateAll(f, *entry, 0);
  // Three new heads at queries (so that queries find them) and two heads queries probe first.
  const std::vector<uint32_t> labels = {nl, nl + 1, nl + 2};
  const std::vector<float> vecs(f.queries.begin(), f.queries.begin() + 3 * f.dim);
  std::vector<uint32_t> dead = {before[5][0], before[7][0]};
  if (dead[0] == dead[1]) dead[1] = before[7][1];
  const std::vector<uint8_t> patch = router->EditGraph(1, labels.data(), vecs.data(), 3, dead.data(), 2);
  const GraphState g1 = router->graph_state();
  CHECK(g1.version == 1 && g1.count == nl + 3 && g1.deleted == 2 && g1.patch == 0);
  const auto want = NavigateAll(f, *router, kNewestGraph);
  bool fresh = false;
  for (const auto& ls : want)
    for (uint32_t c : ls) {
      fresh = fresh || c >= nl;
      CHECK(c != dead[0] && c != dead[1]);
    }
  CHECK(fresh);
  CHECK(want != before);

  // Staged: the graph's version searches the graph alone, the patch's version through it.
  entry->StageGraphPatch(patch.data(), patch.size());
  CHECK(entry->graph_state().version == 0 && entry->graph_state().patch == 1);
  CHECK(NavigateAll(f, *entry, 0) == before);
  CHECK(NavigateAll(f, *entry, 1) == want);
  CHECK(NavigateAll(f, *entry, kNewestGraph) == want);
  CHECK(Throws([&] { NavigateAll(f, *entry, 2); }));
  // A transfer sends a merged graph: the staged version is not sent, the graph's own is.
  std::vector<uint8_t> bytes;
  uint64_t stamp = 0;
  CHECK(Throws([&] { entry->ReadGraph(1, 0, 64, &bytes, &stamp); }));
  entry->ReadGraph(0, 0, 64, &bytes, &stamp);

  // Merged in place while queries search through the patch: none sees anything else.
  std::atomic<bool> stop{false};
  std::atomic<int> wrong{0}, rounds{0};
  std::vector<std::thread> ts;
  for (int t = 0; t < 4; ++t)
    ts.emplace_back([&] {
      while (!stop) {
        if (NavigateAll(f, *entry, 1) != want) ++wrong;
        ++rounds;
      }
    });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  entry->MergeGraphPatch(1);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  stop = true;
  for (auto& t : ts) t.join();
  CHECK(wrong == 0 && rounds > 4);
  const GraphState ge = entry->graph_state();
  CHECK(ge.version == 1 && ge.patch == 0 && ge.count == nl + 3 && ge.deleted == 2);
  CHECK(NavigateAll(f, *entry, 1) == want);
  CHECK(Throws([&] { NavigateAll(f, *entry, 0); }));  // the old version is gone
  entry->MergeGraphPatch(1);  // merged already: nothing to do

  // A later entry: the graph at version 1 from the entry's memory, the patch in it.
  TransferGraph(*entry, *later, 1, 777);
  const GraphState gl = later->graph_state();
  CHECK(gl.version == 1 && gl.patch == 0 && gl.count == nl + 3 && gl.deleted == 2);
  CHECK(NavigateAll(f, *later, 1) == want);

  // Refused, with nothing changed: a patch for another version, a damaged one.
  CHECK(Throws([&] { later->StageGraphPatch(patch.data(), patch.size()); }));
  std::vector<uint8_t> broken = patch;
  broken[broken.size() / 2] ^= 1;
  auto other = OpenNode(f, {}, true);
  CHECK(Throws([&] { other->StageGraphPatch(broken.data(), broken.size()); }));
  CHECK(other->graph_state().patch == 0);

  // An edit beyond the headroom, or one deleting a deleted head, changes nothing.
  std::vector<uint32_t> many(g1.capacity - g1.count + 1);
  for (size_t i = 0; i < many.size(); ++i) many[i] = nl + 3 + static_cast<uint32_t>(i);
  const std::vector<float> mv(many.size() * f.dim, 0.5f);
  CHECK(Throws([&] { router->EditGraph(2, many.data(), mv.data(), static_cast<uint32_t>(many.size()), nullptr, 0); }));
  CHECK(Throws([&] { router->EditGraph(2, nullptr, nullptr, 0, dead.data(), 1); }));
  CHECK(Throws([&] { router->EditGraph(3, nullptr, nullptr, 0, &before[9][0], 1); }));  // not the next version
  CHECK(router->graph_state().count == g1.count && router->graph_state().version == 1);

  // A second edit on top of the first; a patch staged and dropped.
  const std::vector<uint32_t> l2 = {nl + 3};
  const std::vector<float> v2(f.queries.begin() + 10 * f.dim, f.queries.begin() + 11 * f.dim);
  const std::vector<uint8_t> p2 = router->EditGraph(2, l2.data(), v2.data(), 1, nullptr, 0);
  entry->StageGraphPatch(p2.data(), p2.size());
  CHECK(entry->DropGraphPatch(2) && !entry->DropGraphPatch(2) && entry->graph_state().patch == 0);
  entry->StageGraphPatch(p2.data(), p2.size());
  entry->MergeGraphPatch(2);
  CHECK(NavigateAll(f, *entry, 2) == NavigateAll(f, *router, kNewestGraph));

  // The router's decisions, on the PQ codes of a list's members.
  auto owner = OpenNode(f, {0}, false);
  owner->SetNodes(1, {});
  const ListSegment s0 = ListSegment::Load(JoinPath(f.parts, partfiles::SegmentName(0)));
  size_t longest = 0;
  for (size_t i = 1; i < s0.list_ids.size(); ++i)
    if (s0.offsets[i + 1] - s0.offsets[i] > s0.offsets[longest + 1] - s0.offsets[longest]) longest = i;
  const ListPostings lp = owner->GetList(s0.list_ids[longest], 0);
  const uint32_t n = static_cast<uint32_t>(lp.ids.size());
  CHECK(n >= 4);
  const uint32_t m = owner->pq_m();
  std::vector<uint8_t> codes(static_cast<size_t>(n) * m);
  owner->PQGet(lp.ids.data(), n, codes.data());
  std::vector<uint8_t> side(n), side2(n);
  uint32_t heads[2], heads2[2];
  router->SplitCodes(codes.data(), n, side.data(), heads);
  router->SplitCodes(codes.data(), n, side2.data(), heads2);
  const uint32_t ones = static_cast<uint32_t>(std::count(side.begin(), side.end(), 1));
  CHECK(ones == n / 2 && side == side2 && heads[0] == heads2[0] && heads[1] == heads2[1]);
  CHECK(heads[0] < n && heads[1] < n && side[heads[0]] == 0 && side[heads[1]] == 1);
  std::vector<uint32_t> nearest(n);
  router->NearestHeads(codes.data(), n, 32, nearest.data());
  for (uint32_t c : nearest) CHECK(c < nl + 4 && c != dead[0] && c != dead[1]);
}

// List edits (U14 major epochs): a list split inside its partition, a list merged into a list
// another node owns -- its postings name the node that holds their vectors, fetched from there
// when a query needs them -- and a later owner that learns the new lists from the segment.
void TestListEdits() {
  Fixture& f = GetFixture();
  auto x = OpenNode(f, {0, 1}, true);
  auto y = OpenNode(f, {2, 3}, true);
  LinkPeers(x.get(), 1, {{2, y.get()}});
  LinkPeers(y.get(), 2, {{1, x.get()}});
  const uint32_t nl = x->num_lists();
  const uint32_t m = x->pq_m();
  auto longest_of = [&](uint32_t part) {
    const ListSegment s = ListSegment::Load(JoinPath(f.parts, partfiles::SegmentName(part)));
    size_t best = 0;
    for (size_t i = 1; i < s.list_ids.size(); ++i)
      if (s.offsets[i + 1] - s.offsets[i] > s.offsets[best + 1] - s.offsets[best]) best = i;
    return s.list_ids[best];
  };
  auto shortest_of = [&](uint32_t part) {
    const ListSegment s = ListSegment::Load(JoinPath(f.parts, partfiles::SegmentName(part)));
    size_t best = s.list_ids.size();
    for (size_t i = 0; i < s.list_ids.size(); ++i)
      if (s.offsets[i + 1] > s.offsets[i] &&
          (best == s.list_ids.size() || s.offsets[i + 1] - s.offsets[i] < s.offsets[best + 1] - s.offsets[best]))
        best = i;
    return s.list_ids[best];
  };
  auto filter = [&](NodeEngine& e, uint32_t qi, const std::vector<uint32_t>& lists, const std::vector<uint32_t>& vers) {
    std::vector<uint32_t> ids(4096);
    std::vector<float> d(4096);
    FilterStats st;
    const uint32_t k = e.Filter(0, &f.queries[qi * f.dim], lists.data(), vers.data(),
                                static_cast<uint32_t>(lists.size()), 4096, ids.data(), d.data(), &st);
    ids.resize(k);
    return ids;
  };

  // Split L (partition 0) into nl and nl + 1, inside the partition: every posting stays held here.
  const uint32_t L = longest_of(0);
  const ListPostings lp = x->GetList(L, 0);
  const uint32_t n = static_cast<uint32_t>(lp.ids.size());
  for (uint16_t h : lp.holders) CHECK(h == 1);
  std::vector<uint8_t> codes(static_cast<size_t>(n) * m), side(n);
  x->PQGet(lp.ids.data(), n, codes.data());
  uint32_t heads[2];
  x->SplitCodes(codes.data(), n, side.data(), heads);
  std::vector<uint32_t> lists(n);
  for (uint32_t i = 0; i < n; ++i) lists[i] = nl + side[i];
  const std::vector<uint32_t> created = {nl, nl + 1}, created_parts = {0, 0};
  VersionEdits e;
  e.lists = lists.data();
  e.ids = lp.ids.data();
  e.locs = lp.locs.data();
  e.holders = lp.holders.data();
  e.nadds = n;
  e.created = created.data();
  e.created_parts = created_parts.data();
  e.ncreated = 2;
  e.removed = &L;
  e.nremoved = 1;
  const auto res = x->StageVersions({{0, 0, 1}}, e);
  CHECK(res.size() == 1 && res[0].changed && res[0].added == n && res[0].removed == n);
  std::map<uint32_t, uint32_t> lens(res[0].lengths.begin(), res[0].lengths.end());
  const uint32_t ones = static_cast<uint32_t>(std::count(side.begin(), side.end(), 1));
  CHECK(lens.size() == 2 && lens[nl] == n - ones && lens[nl + 1] == ones);
  // The children name exactly L's postings: the same FILTER answer, at version 1 against 0.
  for (uint32_t qi = 0; qi < 5; ++qi) CHECK(filter(*x, qi, {nl, nl + 1}, {1, 1}) == filter(*x, qi, {L}, {0}));
  CHECK(Throws([&] { x->GetList(L, 1); }));
  CHECK(x->GetList(nl + 1, 1).ids.size() == ones);

  // A later owner gets partition 0 at version 1 and learns the new lists from its segment.
  auto z = OpenNode(f, {}, false);
  LinkPeers(z.get(), 3, {{1, x.get()}});
  MoveSegment(x.get(), z.get(), 0, 1);
  const auto miss = z->PQMissing({{{0, 1}}});
  std::vector<uint8_t> mc(miss[0].size() * m);
  x->PQGet(miss[0].data(), miss[0].size(), mc.data());
  z->PQPut(miss[0].data(), miss[0].size(), mc.data());
  z->InstallSegment(0, 1);
  for (uint32_t qi = 0; qi < 5; ++qi) CHECK(filter(*z, qi, {nl, nl + 1}, {1, 1}) == filter(*x, qi, {nl, nl + 1}, {1, 1}));
  for (uint16_t h : z->GetList(nl, 1).holders) CHECK(h == 1);  // z holds none of them

  // Merge S (partition 1, on x) into N (partition 2, on y): its postings move to another owner,
  // with their codes, and name x as their vectors' holder.
  const uint32_t S = shortest_of(1), N = shortest_of(2);
  const ListPostings sp = x->GetList(S, 0);
  const uint32_t ns = static_cast<uint32_t>(sp.ids.size());
  std::vector<uint8_t> sc(static_cast<size_t>(ns) * m);
  x->PQGet(sp.ids.data(), ns, sc.data());
  y->PQPut(sp.ids.data(), ns, sc.data());
  const std::vector<uint32_t> to_n(ns, N);
  VersionEdits me;
  me.lists = to_n.data();
  me.ids = sp.ids.data();
  me.locs = sp.locs.data();
  me.holders = sp.holders.data();
  me.nadds = ns;
  const auto ry = y->StageVersions({{2, 0, 1}}, me);
  CHECK(ry.size() == 1 && ry[0].changed && ry[0].added > 0 && ry[0].lengths.size() == 1 && ry[0].lengths[0].first == N);
  VersionEdits rm;
  rm.removed = &S;
  rm.nremoved = 1;
  const auto rx = x->StageVersions({{1, 0, 1}}, rm);
  CHECK(rx.size() == 1 && rx[0].changed && rx[0].removed == ns);
  // A vector of S that y lacks: re-ranked on y through N at version 1, fetched from x in one hop.
  uint32_t v = ns;
  for (uint32_t i = 0; i < ns && v == ns; ++i)
    if (!y->RawAbsent(&sp.locs[i], 1).empty()) v = i;
  CHECK(v < ns);
  if (v < ns) {
    const float* q = &f.queries[0];
    uint32_t oy = 0, ox = 0;
    float dy = 0, dx = 0;
    RerankStats sty, stx;
    const uint32_t vers1 = 1, vers0 = 0;
    CHECK(y->Rerank(0, q, &sp.ids[v], 1, 1, &N, &vers1, 1, &oy, &dy, &sty) == 1);
    CHECK(x->Rerank(0, q, &sp.ids[v], 1, 1, &S, &vers0, 1, &ox, &dx, &stx) == 1);
    CHECK(oy == ox && dy == dx && sty.fetched == 1);
    CHECK(y->RawAbsent(&sp.locs[v], 1).empty());
  }

  // Refused, with nothing changed.
  const auto vy = y->ResidentVersions();
  const auto vx = x->ResidentVersions();
  VersionEdits again;  // a list that exists already
  again.created = created.data();
  again.created_parts = created_parts.data();
  again.ncreated = 1;
  CHECK(Throws([&] { x->StageVersions({{0, 1, 2}}, again); }));
  VersionEdits to_gone;  // a posting for a list the base version no longer has
  to_gone.lists = &S;
  to_gone.ids = &sp.ids[0];
  to_gone.locs = &sp.locs[0];
  to_gone.nadds = 1;
  CHECK(Throws([&] { x->StageVersions({{1, 1, 2}}, to_gone); }));
  VersionEdits nowhere;  // a vector y lacks, with no holder
  const uint32_t N3 = longest_of(3);
  uint32_t absent = ns;
  for (uint32_t i = 0; i < ns && absent == ns; ++i)
    if (!y->RawAbsent(&sp.locs[i], 1).empty()) absent = i;
  if (absent < ns) {
    nowhere.lists = &N3;
    nowhere.ids = &sp.ids[absent];
    nowhere.locs = &sp.locs[absent];
    nowhere.nadds = 1;
    bool raw_missing = false;
    try {
      y->StageVersions({{3, 0, 1}}, nowhere);
    } catch (const RawMissingError&) {
      raw_missing = true;
    }
    CHECK(raw_missing);
  }
  VersionEdits beyond;  // a list beyond the room for lists
  const uint32_t far = x->graph_state().capacity;
  beyond.created = &far;
  beyond.created_parts = created_parts.data();
  beyond.ncreated = 1;
  CHECK(Throws([&] { x->StageVersions({{0, 1, 2}}, beyond); }));
  CHECK(y->ResidentVersions() == vy && x->ResidentVersions() == vx);
}

// A second generation of the fixture's index (U14 full rebuild): re-clustered with another seed
// into 3 partitions, with the first generation's codebook, codes and page layout -- what
// fusion_build reuses when those files are already in its output directory.
struct Generation {
  std::string index, parts;
};

const Generation& GetGeneration2() {
  static Generation g = [] {
    const Fixture& f = GetFixture();
    const std::string dir = f.index.substr(0, f.index.rfind('/'));
    Generation x;
    x.index = dir + "/index-g2";
    MakeDirs(x.index);
    for (const std::string& name : {std::string(files::kPQCodebook), std::string(files::kPQCodes),
                                    files::LayoutMap("bucket"), files::LayoutVectors("bucket")})
      CHECK(::symlink(JoinPath(f.index, name).c_str(), JoinPath(x.index, name).c_str()) == 0);
    BuildParams bp;
    bp.base_path = dir + "/base.fbin";
    bp.out_dir = x.index;
    bp.pq_m = 8;
    bp.pq_train_n = 4000;
    bp.seed = 7;
    bp.clustering.seed = 7;
    BuildIndex(bp);
    PostingLists pl = PostingLists::Load(JoinPath(x.index, files::kPostings));
    std::vector<uint32_t> assign(pl.num_lists());
    for (uint32_t c = 0; c < pl.num_lists(); ++c) assign[c] = static_cast<uint32_t>(uint64_t(c) * 3 / pl.num_lists());
    x.parts = dir + "/parts-g2";
    WritePartitions(pl, assign, 3, x.parts, LayoutMap::Load(JoinPath(x.index, files::LayoutMap("bucket"))), "bucket");
    return x;
  }();
  return g;
}

std::unique_ptr<NodeEngine> OpenOn(const std::string& index, const std::string& parts) {
  NodeOptions o;
  o.index_dir = index;
  o.partitions_dir = parts;
  o.num_workers = 2;
  o.max_nprobe = 64;
  o.max_rerank = 4096;
  o.max_list_len = 4096;  // room for either generation's lists
  o.direct_io = false;
  return NodeEngine::Open(o);
}

// Full rebuild (U14): two nodes that served the first generation move to the second without a
// restart. They keep their PQ codes and raw vectors -- the new partitions' codes come from the
// generation's index, a vector that only the other node holds is fetched from it, as after a
// migration -- and answer as a node built on the second generation does.
void TestGenerations() {
  const Fixture& f = GetFixture();
  const Generation& g2 = GetGeneration2();
  const PartitionManifest man2 = PartitionManifest::Load(g2.parts);
  CHECK(man2.num_partitions == 3);

  // The second generation's oracle: one node built on it.
  auto oracle = OpenOn(g2.index, g2.parts);
  oracle->LoadGraph(JoinPath(g2.index, files::kGraph));
  for (uint32_t p = 0; p < 3; ++p)
    oracle->LoadPartition(p, JoinPath(g2.parts, partfiles::SegmentName(p)), PQSource::kIndex);

  // Generation 0 on two nodes: a holds partitions 0-1, b 2-3, each with their raw vectors.
  auto a = OpenOn(f.index, f.parts), b = OpenOn(f.index, f.parts);
  for (uint32_t p = 0; p < 4; ++p)
    (p < 2 ? a : b)->LoadPartition(p, JoinPath(f.parts, partfiles::SegmentName(p)), PQSource::kIndex);
  a->LoadGraph(JoinPath(f.index, files::kGraph));
  LinkPeers(a.get(), 1, {{2, b.get()}});
  LinkPeers(b.get(), 2, {{1, a.get()}});
  // The bitmap: what the node holds.
  const std::vector<uint64_t> bits_a = a->RawBitmap(), bits_b = b->RawBitmap();
  auto popcount = [](const std::vector<uint64_t>& v) {
    uint64_t n = 0;
    for (uint64_t w : v) n += static_cast<uint64_t>(__builtin_popcountll(w));
    return n;
  };
  CHECK(popcount(bits_a) == a->raw_stats(true).present && popcount(bits_b) == b->raw_stats(true).present);
  auto has = [](const std::vector<uint64_t>& v, uint32_t loc) { return (v[loc >> 6] >> (loc & 63)) & 1; };
  for (uint32_t loc : Named(f, {0, 1}).second) CHECK(has(bits_a, loc));

  // Refused while a partition is resident; refused for another codebook. Nothing changes.
  CHECK(Throws([&] { a->SwitchGeneration(1, g2.index, g2.parts); }));
  CHECK(a->generation() == 0 && a->num_partitions() == 4 && a->has_graph());
  for (uint32_t p = 0; p < 4; ++p) (p < 2 ? a : b)->EvictPartition(p);
  const std::string other = TempDir() + "/index-other";
  MakeDirs(other);
  for (const char* name : {files::kMeta, files::kGraph, files::kPQCodes})
    CHECK(::symlink(JoinPath(g2.index, name).c_str(), JoinPath(other, name).c_str()) == 0);
  std::vector<uint8_t> cb = ReadFile(JoinPath(g2.index, files::kPQCodebook));
  cb[cb.size() - 1] ^= 0x40;  // one centroid differs
  WriteFile(JoinPath(other, files::kPQCodebook), cb.data(), cb.size());
  CHECK(Throws([&] { a->SwitchGeneration(1, other, g2.parts); }));
  CHECK(a->generation() == 0 && a->num_partitions() == 4 && a->has_graph());

  // The switch: the graph goes, the codes and raw vectors stay.
  const uint64_t codes_a = a->pq_stats().resident, present_a = a->raw_stats(true).present;
  a->SwitchGeneration(1, g2.index, g2.parts);
  b->SwitchGeneration(1, g2.index, g2.parts);
  CHECK(a->generation() == 1 && a->num_partitions() == 3 && a->num_lists() == man2.num_lists && !a->has_graph());
  CHECK(a->pq_stats().resident == codes_a && a->raw_stats(true).present == present_a);
  a->LoadGraph(JoinPath(g2.index, files::kGraph));

  // The second generation's partitions: 0-1 on a, 2 on b. A posting whose vector its owner
  // lacks names the other node, which holds it: one hop.
  const std::string staged = TempDir();
  auto stage = [&](NodeEngine* owner, const std::vector<uint64_t>& mine, uint16_t other_id, uint32_t p) {
    ListSegment s = ListSegment::Load(JoinPath(g2.parts, partfiles::SegmentName(p)));
    s.holders.assign(s.ids.size(), kNoHolder);
    for (size_t j = 0; j < s.ids.size(); ++j)
      if (!has(mine, s.locs[j])) s.holders[j] = other_id;
    const std::string path = JoinPath(staged, partfiles::SegmentName(p));
    s.Save(path);
    owner->LoadPartition(p, path, PQSource::kGenIndex);
  };
  // Without holders, a vector that is not here is refused before anything changes.
  CHECK(Throws([&] { b->LoadPartition(2, JoinPath(g2.parts, partfiles::SegmentName(2)), PQSource::kGenIndex); }));
  CHECK(b->ResidentPartitions().empty());
  stage(a.get(), bits_a, 2, 0);
  stage(a.get(), bits_a, 2, 1);
  stage(b.get(), bits_b, 1, 2);
  CHECK(a->ResidentPartitions() == std::vector<uint32_t>({0, 1}) && b->ResidentPartitions() == std::vector<uint32_t>({2}));

  // Every answer is the second generation's: navigate on a, filter and re-rank at each owner.
  const uint32_t k = 10, nprobe = 16;
  bool same = true;
  for (uint32_t qi = 0; qi < f.nq; ++qi) {
    const float* q = &f.queries[qi * f.dim];
    SearchParams sp;
    sp.k = k;
    sp.nprobe = nprobe;
    sp.rerank = 4096;
    sp.rr.heuristic = false;
    std::vector<uint32_t> ids(k);
    std::vector<float> d(k);
    QueryStats qs;
    const uint32_t n0 = oracle->SearchLocal(0, q, sp, ids.data(), d.data(), &qs);
    Result want;
    for (uint32_t i = 0; i < n0; ++i) want.emplace_back(d[i], ids[i]);
    std::vector<uint32_t> lists(nprobe);
    const uint32_t nl = a->Navigate(q, nprobe, 0, lists.data());
    std::map<int, std::vector<uint32_t>> by_node;
    for (uint32_t i = 0; i < nl; ++i) by_node[man2.list_part[lists[i]] < 2 ? 0 : 1].push_back(lists[i]);
    std::map<uint32_t, float> merged;
    for (auto& [node, ls] : by_node) {
      NodeEngine* e = node == 0 ? a.get() : b.get();
      std::vector<uint32_t> cand(4096), rid(k);
      std::vector<float> pqd(4096), rd(k);
      FilterStats fs;
      const uint32_t nc = e->Filter(0, q, ls.data(), nullptr, static_cast<uint32_t>(ls.size()), 4096,
                                    cand.data(), pqd.data(), &fs);
      RerankStats rs;
      const uint32_t nr = e->Rerank(1, q, cand.data(), nc, k, ls.data(), nullptr, static_cast<uint32_t>(ls.size()),
                                    rid.data(), rd.data(), &rs);
      for (uint32_t i = 0; i < nr; ++i) merged[rid[i]] = rd[i];
    }
    Result got;
    for (const auto& [id, dist] : merged) got.emplace_back(dist, id);
    std::sort(got.begin(), got.end());
    if (got.size() > k) got.resize(k);
    same = same && got == want;
  }
  CHECK(same);
  // Some vectors came from the other node, and only on demand.
  CHECK(a->raw_stats(true).fetched + b->raw_stats(true).fetched > 0);
}

}  // namespace

// The fetch cache's bound (NodeOptions::fetch_cache_bytes, rtier_node --fetch-cache-share): with
// room for 4 vectors, the queries install what they fetch past it themselves, and answer as the
// old owner does; the stats report each node's bound. MemoryLimitBytes, which the share is of,
// reads this process's.
void TestFetchCacheBound() {
  Fixture& f = GetFixture();
  auto src = OpenNode(f, {2, 3}, true);  // SameRerank navigates here
  src->SetNodes(1, {});
  const uint32_t vb = src->raw_stats(false).vec_bytes;
  NodeOptions o;
  o.index_dir = f.index_nopages;
  o.partitions_dir = f.parts;
  o.max_nprobe = 64;
  o.max_rerank = 4096;
  o.direct_io = false;
  o.fetch_cache_bytes = 4ull * vb;
  auto small = NodeEngine::Open(o);
  LinkPeers(small.get(), 2, {{1, src.get()}});
  StageFrom(f, small.get(), src.get(), {2, 3});
  bool same = true;
  for (uint32_t qi = 0; qi < f.nq / 2; ++qi) same = SameRerank(f, qi, small.get(), src.get(), {2, 3}) && same;
  const FetchStats fs = small->fetch_stats();
  CHECK(same && small->raw_stats(true).fetched > 0 && fs.sync_installed > 0 && fs.cache_bound == 4ull * vb &&
        src->fetch_stats().cache_bound == (2ull << 30));
  CHECK(MemoryLimitBytes() > (64ull << 20));
}

// The m longest lists of an index's posting lists, longest first, and their postings.
std::pair<std::vector<uint32_t>, uint32_t> LongestLists(const std::string& index, uint32_t m) {
  const PostingLists pl = PostingLists::Load(JoinPath(index, files::kPostings));
  std::vector<uint32_t> order(pl.num_lists());
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return pl.Size(a) > pl.Size(b); });
  order.resize(m);
  uint32_t sum = 0;
  for (uint32_t c : order) sum += pl.Size(c);
  CHECK(pl.Size(order.front()) > pl.Size(order.back()));  // so that m x the longest is more
  return {order, sum};
}

// Candidate buffers sized for the lists (NodeOptions::max_candidates): a request of the
// max_nprobe longest lists fits them exactly; one that names the longest list max_nprobe times
// -- which no query does -- is refused before anything is gathered past them. A node so sized
// takes no update batch, and switches generations only when told what the new lists need, if
// that fits.
void TestCandidateBuffers() {
  const Fixture& f = GetFixture();
  const Generation& g2 = GetGeneration2();
  const uint32_t m = 4;
  const auto [longest, bound] = LongestLists(f.index, m);
  const uint32_t bound2 = LongestLists(g2.index, m).second;
  auto node_with = [&](uint32_t max_candidates) {
    NodeOptions o;
    o.index_dir = f.index;
    o.partitions_dir = f.parts;
    o.num_workers = 1;
    o.max_nprobe = m;
    o.max_rerank = 4096;
    o.max_list_len = 4096;  // room for the second generation's lists
    o.max_candidates = max_candidates;
    o.direct_io = false;
    return NodeEngine::Open(o);
  };

  auto e = node_with(bound);
  for (uint32_t p = 0; p < f.num_parts; ++p)
    e->LoadPartition(p, JoinPath(f.parts, partfiles::SegmentName(p)), PQSource::kIndex);
  std::vector<uint32_t> ids(4096);
  std::vector<float> d(4096);
  FilterStats fs;
  const float* q = &f.queries[0];
  CHECK(e->Filter(0, q, longest.data(), nullptr, m, 10, ids.data(), d.data(), &fs) > 0);
  CHECK(fs.gathered == bound);
  const std::vector<uint32_t> same(m, longest[0]);
  CHECK(Throws([&] { e->Filter(0, q, same.data(), nullptr, m, 10, ids.data(), d.data(), &fs); }));
  CHECK(e->Filter(0, q, longest.data(), nullptr, m, 10, ids.data(), d.data(), &fs) > 0);  // the worker is fine
  CHECK(Throws([&] { e->StageVersions({VersionStage{0, 0, 1}}, nullptr, nullptr, nullptr, 0, nullptr, 0); }));

  // Buffers for both generations' lists: the switch needs to be told the second's, and what it
  // is told must fit.
  auto s = node_with(std::max(bound, bound2));
  CHECK(Throws([&] { s->SwitchGeneration(1, g2.index, g2.parts); }));
  CHECK(Throws([&] { s->SwitchGeneration(1, g2.index, g2.parts, std::max(bound, bound2) + 1); }));
  CHECK(s->generation() == 0);
  s->SwitchGeneration(1, g2.index, g2.parts, bound2);
  CHECK(s->generation() == 1);
}

// The number after the first "key": in a JSON text (0 if none).
uint64_t JsonNumber(const std::string& json, const std::string& key) {
  const size_t at = json.find("\"" + key + "\":");
  return at == std::string::npos ? 0 : std::stoull(json.substr(at + key.size() + 3));
}

// The Remote baseline (NodeOptions::raw_remote): nodes that hold no raw vector re-rank from the
// remote raw-vector tier -- two nodes of it here, in process, each serving the vectors on its shard
// of the index's page file over TCP (RAW_GET) -- keep none of them, and answer as a node holding
// the vectors does, bit for bit, whether the engine runs both steps (Rerank) or the server does
// (RERANK). A partition moves between two such nodes and back with no holder to name.
void TestRemoteRawTier() {
  Fixture& f = GetFixture();
  static const PartitionManifest man = PartitionManifest::Load(f.parts);
  const RawLayout& L = man.raw;
  const std::string page_file = JoinPath(f.index, files::LayoutVectors(man.layout));
  std::vector<std::unique_ptr<rtier::RawServer>> tier;
  std::vector<std::string> addrs;
  for (uint32_t i = 0; i < 2; ++i) {
    rtier::RawServerOptions ro;
    ro.pages = page_file;
    ro.layout = L;
    ro.node = i;
    ro.nodes = 2;
    ro.direct = false;
    ro.cache_bytes = 8ull * L.page_size;  // a few pages: most reads reach the file
    tier.push_back(std::make_unique<rtier::RawServer>(ro));
    addrs.push_back("127.0.0.1:" + std::to_string(tier.back()->ListenTcp("127.0.0.1", 0)));
  }
  std::vector<std::thread> serving;
  for (auto& s : tier) serving.emplace_back([srv = s.get()] { srv->Serve(); });
  struct StopTier {  // also when a step throws
    std::vector<std::unique_ptr<rtier::RawServer>>& tier;
    std::vector<std::thread>& serving;
    ~StopTier() {
      for (auto& s : tier) s->Stop();
      for (auto& t : serving) t.join();
    }
  } stop_tier{tier, serving};

  auto open = [&](uint64_t cache_pages) {
    NodeOptions o;
    o.index_dir = f.index_nopages;  // no page file: only the tier can give a raw vector
    o.partitions_dir = f.parts;
    o.num_workers = 2;
    o.max_nprobe = 64;
    o.max_rerank = 4096;
    o.direct_io = false;
    o.raw_cache_bytes = cache_pages * L.page_size;  // not for a node on the tier: it keeps nothing
    o.raw_remote = addrs;
    return NodeEngine::Open(o);
  };
  auto local = OpenNode(f, {0, 1, 2, 3}, true);  // the reference: holds every raw vector
  auto remote = open(4096);
  remote->LoadGraph(JoinPath(f.index, files::kGraph));
  for (uint32_t p = 0; p < f.num_parts; ++p)  // the bootstrap reads PQ codes, and no raw vector
    remote->LoadPartition(p, JoinPath(f.parts, partfiles::SegmentName(p)), PQSource::kIndex);
  CHECK(remote->raw_remote() && !local->raw_remote());
  const RawStats rs0 = remote->raw_stats(true);
  CHECK(rs0.present == 0 && rs0.from_index == 0 && rs0.pending == 0);
  CHECK(remote->raw_cache_stats().capacity == 0);

  // Without a remote fetcher (no server), a re-ranking fails rather than answer without its vectors.
  const std::vector<uint32_t> all = {0, 1, 2, 3};
  CHECK(Throws([&] { SameRerank(f, 0, remote.get(), local.get(), all); }));
  CHECK(remote->remote_stats().failed == 1);
  {
    rtier::NodeServer server(remote.get());  // its remote fetcher: RAW_GET over TCP
    bool same = true;
    for (uint32_t qi = 0; qi < f.nq; ++qi) same = SameRerank(f, qi, remote.get(), local.get(), all) && same;
    CHECK(same);
    const RemoteStats first = remote->remote_stats();
    CHECK(first.nodes == 2 && first.calls > 0 && first.vectors > 0 && first.failed == 1);
    CHECK(first.requests >= first.calls && first.requests <= 2 * first.calls);  // one per tier node asked
    // Again: nothing was kept, so the tier is asked for every vector again.
    same = true;
    for (uint32_t qi = 0; qi < f.nq; ++qi) same = SameRerank(f, qi, remote.get(), local.get(), all) && same;
    CHECK(same);
    const RemoteStats second = remote->remote_stats();
    CHECK(second.calls == 2 * first.calls && second.vectors == 2 * first.vectors &&
          second.requests == 2 * first.requests);
    CHECK(remote->raw_stats(true).present == 0 && remote->raw_cache_stats().bytes == 0);  // nothing kept

    // The server's RERANK: the read before it takes a worker, the distances on one.
    const float* q = &f.queries[0];
    std::vector<uint32_t> lists(16);
    const uint32_t nl = local->Navigate(q, 16, 0, lists.data());
    std::vector<uint32_t> cand(200), want_ids(10);
    std::vector<float> pqd(200), want_d(10);
    FilterStats fs;
    const uint32_t nc = local->Filter(0, q, lists.data(), nullptr, nl, 200, cand.data(), pqd.data(), &fs);
    RerankStats rst;
    const uint32_t nw =
        local->Rerank(0, q, cand.data(), nc, 10, lists.data(), nullptr, nl, want_ids.data(), want_d.data(), &rst);
    rtier::BodyWriter w;
    w.Put<uint32_t>(10);
    w.Put<uint32_t>(nc);
    w.PutBytes(cand.data(), nc * 4);
    w.Put<uint32_t>(nl);
    w.PutBytes(lists.data(), nl * 4);
    const std::vector<uint32_t> versions(nl, 0);
    w.PutBytes(versions.data(), nl * 4);
    w.PutBytes(q, f.dim * sizeof(float));
    rtier::Frame req;
    req.type = rtier::kRerank;
    req.req_id = 1;
    req.body = w.buf;
    const rtier::Frame resp = server.Handle(req);
    CHECK(resp.status == rtier::kOk);
    if (resp.status == rtier::kOk) {
      rtier::BodyReader br(resp.body.data(), resp.body.size());
      const uint32_t cnt = br.Get<uint32_t>();
      std::vector<uint32_t> got_ids(cnt);
      std::vector<float> got_d(cnt);
      std::memcpy(got_ids.data(), br.Bytes(cnt * 4), cnt * 4);
      std::memcpy(got_d.data(), br.Bytes(cnt * 4), cnt * 4);
      want_ids.resize(nw);
      want_d.resize(nw);
      CHECK(cnt == nw && got_ids == want_ids && got_d == want_d);
      CHECK(br.Get<uint32_t>() == 0 && br.Get<uint32_t>() == 0);  // no page read here; nothing fetched
    }
    const std::string info = [&] {
      rtier::Frame r2;
      r2.type = rtier::kInfo;
      const rtier::Frame got = server.Handle(r2);
      return std::string(got.body.begin(), got.body.end());
    }();
    CHECK(info.find("\"remote\":{\"nodes\":2,") != std::string::npos);
    const RemoteStats third = remote->remote_stats();
    CHECK(third.vectors == second.vectors + nc);
    CHECK(JsonNumber(info.substr(info.find("\"remote\":")), "bytes") == third.vectors * L.vec_bytes);

    // SEARCH_LOCAL re-ranks every candidate: the answer of the node holding the vectors.
    SearchParams sp;
    sp.k = 10;
    sp.nprobe = 16;
    sp.rerank = 200;
    sp.rr.heuristic = false;
    std::vector<uint32_t> a(10), b(10);
    std::vector<float> da(10), db(10);
    QueryStats qa, qb;
    const uint32_t na = remote->SearchLocal(0, q, sp, a.data(), da.data(), &qa);
    const uint32_t nb = local->SearchLocal(0, q, sp, b.data(), db.data(), &qb);
    CHECK(na == nb && a == b && da == db);
    sp.rr.heuristic = true;  // its early stop reads a mini-batch at a time: refused
    CHECK(Throws([&] { remote->SearchLocal(0, q, sp, a.data(), da.data(), &qa); }));

    // A partition moves to another node of the baseline and back: the first owner's postings name
    // it when they come back, and it holds none of their vectors -- and needs none.
    remote->SetNodes(1, {});
    auto other = open(64);
    other->SetNodes(2, {});
    rtier::NodeServer other_server(other.get());
    StageFrom(f, other.get(), remote.get(), {2});
    same = true;
    for (uint32_t qi = 0; qi < f.nq; ++qi) same = SameRerank(f, qi, other.get(), local.get(), {2}) && same;
    CHECK(same);
    CHECK(remote->EvictPartition(2));
    StageFrom(f, remote.get(), other.get(), {2});
    same = true;
    for (uint32_t qi = 0; qi < f.nq; ++qi) same = SameRerank(f, qi, remote.get(), local.get(), {2}) && same;
    CHECK(same);
    CHECK(other->raw_stats(true).present == 0 && remote->raw_stats(true).present == 0);
  }

  // What such a node refuses: anything that would bring it raw vectors.
  std::vector<uint8_t> vec(L.vec_bytes);
  const uint32_t loc0 = 0, list0 = 0;
  CHECK(Throws([&] { remote->RawPut(&loc0, 1, vec.data()); }));
  CHECK(Throws([&] { remote->RawAdd(&loc0, 1, vec.data()); }));
  CHECK(Throws([&] { remote->RawPull(&loc0, &list0, 1); }));
  CHECK(Throws([&] { remote->RawMissing({0}); }));
  CHECK(Throws([&] { remote->RawHeldBy(1); }));
  CHECK(Throws([&] { remote->SetFetchExtra(4, {}, 0); }));
  remote->SetFetchExtra(0, {}, 0);  // turning it off is harmless

  // The tier: each node served vectors, a page read at most once per request for those on it.
  for (uint32_t i = 0; i < 2; ++i) {
    const std::string ti = tier[i]->InfoJson();
    const uint64_t vectors = JsonNumber(ti, "vectors"), pages = JsonNumber(ti.substr(ti.find("\"served\"")), "pages");
    CHECK(vectors > 0 && pages > 0 && pages <= vectors && JsonNumber(ti, "errors") == 0);
    CHECK(JsonNumber(ti.substr(ti.find("\"served\"")), "bytes") == vectors * L.vec_bytes);
    CHECK(ti.find("\"role\":\"rawstore\"") != std::string::npos);
  }
  // It serves the vectors on its own pages, in the order asked, a vector asked twice twice -- and
  // refuses a location on the other node's pages, or beyond the page file.
  uint32_t mine = UINT32_MAX, mine2 = UINT32_MAX, theirs = UINT32_MAX;  // pages of node 0, and of node 1
  for (uint32_t p = 0; p < L.num_pages; ++p) {
    if (RemoteNode(p, 2) == 1) {
      if (theirs == UINT32_MAX) theirs = p;
    } else if (mine == UINT32_MAX) {
      mine = p;
    } else if (mine2 == UINT32_MAX) {
      mine2 = p;
    }
  }
  CHECK(mine != UINT32_MAX && mine2 != UINT32_MAX && theirs != UINT32_MAX && L.vectors_per_page >= 2);
  auto get_req = [](const std::vector<uint32_t>& locs) {
    rtier::BodyWriter gw;
    gw.Put<uint32_t>(static_cast<uint32_t>(locs.size()));
    gw.PutBytes(locs.data(), locs.size() * 4);
    rtier::Frame r;
    r.type = rtier::kRawGet;
    r.body = gw.buf;
    return r;
  };
  const uint32_t vpp = L.vectors_per_page;
  CHECK(tier[0]->Handle(get_req({mine * vpp, theirs * vpp})).status == rtier::kBadRequest);
  CHECK(tier[0]->Handle(get_req({static_cast<uint32_t>(L.locations())})).status == rtier::kBadRequest);
  const std::vector<uint32_t> asked = {mine2 * vpp + 1, mine * vpp + 1, mine * vpp, mine2 * vpp + 1};
  const rtier::Frame got = tier[0]->Handle(get_req(asked));
  CHECK(got.status == rtier::kOk && got.body.size() == 4 + asked.size() * L.vec_bytes);
  FILE* pf = std::fopen(page_file.c_str(), "rb");
  CHECK(pf != nullptr);
  if (pf && got.status == rtier::kOk) {
    for (size_t i = 0; i < asked.size(); ++i) {
      std::vector<uint8_t> want(L.vec_bytes);
      std::fseek(pf, static_cast<long>(L.offset(asked[i])), SEEK_SET);
      CHECK(std::fread(want.data(), 1, want.size(), pf) == want.size());
      CHECK(std::memcmp(got.body.data() + 4 + i * L.vec_bytes, want.data(), L.vec_bytes) == 0);
    }
  }
  if (pf) std::fclose(pf);
}

int main() {
  const std::vector<std::pair<const char*, std::function<void()>>> tests = {
      {"crc32", TestCrc32},
      {"partition_files", TestPartitionFiles},
      {"node_primitives", TestNodePrimitives},
      {"partition_versions", TestPartitionVersions},
      {"inserted_vectors", TestInsertedVectors},
      {"stage_versions", TestStageVersions},
      {"pq_store", TestPQStore},
      {"pq_store_concurrent_puts", TestPQStoreConcurrentPuts},
      {"pq_store_claims", TestPQStoreClaims},
      {"pq_migration", TestPQMigration},
      {"pq_evict_under_load", TestPQEvictUnderLoad},
      {"pq_from_index", TestPQFromIndex},
      {"pq_snapshot", TestPQSnapshot},
      {"pq_store_no_host_copy", TestPQStoreNoHostCopy},
      {"gpu_codes", TestGpuCodes},
      {"node_pq_snapshot", TestNodePQSnapshot},
      {"raw_cache", TestRawCache},
      {"node_read_cache", TestNodeReadCache},
      {"raw_store", TestRawStore},
      {"raw_migration", TestRawMigration},
      {"holder_choice", TestHolderChoice},
      {"holder_bitmaps_at_once", TestHolderBitmapsAtOnce},
      {"holder_choice_by_load", TestHolderChoiceByLoad},
      {"fetch_extra", TestFetchExtra},
      {"fetch_extra_migrate", TestFetchExtraMigrate},
      {"read_budget", TestReadBudget},
      {"graph_transfer", TestGraphTransfer},
      {"graph_patches", TestGraphPatches},
      {"list_edits", TestListEdits},
      {"generations", TestGenerations},
      {"candidate_buffers", TestCandidateBuffers},
      {"streamer", TestStreamer},
      {"wire", TestWire},
      {"fetch_holds_no_worker", TestFetchHoldsNoWorker},
      {"fetch_cache_bound", TestFetchCacheBound},
      {"remote_raw_tier", TestRemoteRawTier},
  };
  int failed = 0;
  for (const auto& t : tests) {
    const int before = g_failed_checks;
    std::printf("[ run  ] %s\n", t.first);
    std::fflush(stdout);
    bool ok = true;
    try {
      t.second();
    } catch (const std::exception& e) {
      std::printf("    exception: %s\n", e.what());
      ok = false;
    }
    ok = ok && g_failed_checks == before;
    std::printf("[ %s ] %s\n", ok ? " ok " : "FAIL", t.first);
    failed += ok ? 0 : 1;
  }
  std::printf("%s: %d of %zu tests failed\n", failed ? "FAILED" : "PASSED", failed, tests.size());
  return failed ? 1 : 0;
}
