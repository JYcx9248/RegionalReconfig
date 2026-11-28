#include "fusion/node_engine.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include "fusion/assignment.h"
#include "fusion/dataset.h"
#include "fusion/distance.h"
#include "fusion/filter.h"
#include "fusion/graph_image.h"
#include "fusion/graph_patch.h"
#include "fusion/hnsw_space.h"
#include "fusion/index_meta.h"
#include "fusion/layout.h"
#include "fusion/partition.h"
#include "fusion/pq.h"
#include "fusion/raw_remote.h"

namespace fusion {
namespace {

constexpr uint64_t kPQFileHeader = 16;  // pq_codes.bin: u64 n, u32 m, u32 reserved (fusion/pq.h)

// A streamed listing hands its entries over in chunks of at most this many (RawMissingStream,
// RawHeldByStream): the server sends them on while the rest are listed.
constexpr size_t kListChunk = size_t{1} << 16;

// One bit per vector ID or raw-vector location, growing as needed: what a streamed listing has
// given out (or found here), so that it gives out each once without sorting everything first.
class Seen {
 public:
  bool Has(uint32_t i) const {
    const size_t w = i >> 6;
    return w < bits_.size() && (bits_[w] >> (i & 63) & 1) != 0;
  }
  // Marks i; false if it was marked already.
  bool Add(uint32_t i) {
    const size_t w = i >> 6;
    if (w >= bits_.size()) bits_.resize(std::max(w + 1, 2 * bits_.size()));
    const uint64_t bit = uint64_t{1} << (i & 63);
    if (bits_[w] & bit) return false;
    bits_[w] |= bit;
    return true;
  }
  // fn(i) for every marked i in [lo, hi), ascending.
  template <class F>
  void ForEach(uint64_t lo, uint64_t hi, F fn) const {
    hi = std::min<uint64_t>(hi, uint64_t{bits_.size()} * 64);
    for (uint64_t w = lo >> 6; (w << 6) < hi; ++w) {
      uint64_t b = bits_[w];
      if (w == lo >> 6) b &= ~uint64_t{0} << (lo & 63);
      for (; b; b &= b - 1) {
        const uint64_t i = (w << 6) + static_cast<uint64_t>(__builtin_ctzll(b));
        if (i >= hi) return;
        fn(static_cast<uint32_t>(i));
      }
    }
  }

 private:
  std::vector<uint64_t> bits_;
};

// A partition's posting lists as held by a node, with the PQ slot of every posting (resolved
// once at load time: slots do not move while referenced).
// A posting's holder in memory: this node holds the vector. A segment written for a hand-off
// records this node's ID there instead.
constexpr uint16_t kSelfHolder = 0xFFFF;

struct ResidentSegment {
  ListSegment seg;                                // seg.holders moves into `holders` at load
  std::vector<uint32_t> slots;                    // parallel to seg.ids
  // The PQ codes it references, one per distinct vector its postings name, by slot (in its
  // vectors' ID order): what the reclaimer gives back (PQStore::Unref).
  std::vector<uint32_t> ref_slots;
  // Per posting, the node holding its raw vector (kSelfHolder, a peer's ID, or kNoHolder). The
  // key (list, vector) has one holder at a time: a fetch through the posting makes it this node.
  // The only part of a shared segment that changes, hence atomic. A posting is made to say
  // kSelfHolder only once its vector is here (present, or in the fetch cache), and release /
  // acquire carry that: a thread that reads kSelfHolder finds the vector.
  std::unique_ptr<std::atomic<uint16_t>[]> holders;
  uint32_t version = 0;                           // of the partition (see NodeEngine)
  uint64_t stamp = 0;                             // unique to this segment (ReadSegment)
  mutable const ResidentSegment* next = nullptr;  // Reclaimer queue

  uint16_t Holder(size_t j) const { return holders[j].load(std::memory_order_acquire); }
  void SetHolder(size_t j, uint16_t h) const { holders[j].store(h, std::memory_order_release); }
  // The posting of `loc` in `list`, or SIZE_MAX.
  size_t Find(uint32_t list, uint32_t loc) const {
    uint32_t len = 0;
    const uint32_t* v = seg.Find(list, &len);
    if (!v) return SIZE_MAX;
    const size_t at = static_cast<size_t>(v - seg.ids.data());
    for (size_t j = at; j < at + len; ++j)
      if (seg.locs[j] == loc) return j;
    return SIZE_MAX;
  }
};

// Drops the PQ references of released segments and deletes them, off the query path: the last
// holder of an evicted segment -- often a query that pinned it -- only queues it (no
// allocation), and a background thread walks its postings. Flush waits for the queue.
class Reclaimer {
 public:
  explicit Reclaimer(PQStore* store) : store_(store), thread_([this] { Run(); }) {}
  Reclaimer(const Reclaimer&) = delete;
  Reclaimer& operator=(const Reclaimer&) = delete;
  ~Reclaimer() {  // handles whatever is still queued
    {
      std::lock_guard<std::mutex> l(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }

  void Push(const ResidentSegment* r) {
    {
      std::lock_guard<std::mutex> l(mu_);
      r->next = head_;
      head_ = r;
      ++queued_;
    }
    cv_.notify_all();
  }

  // Returns once every segment queued before the call has been handled.
  void Flush() {
    std::unique_lock<std::mutex> l(mu_);
    const uint64_t target = queued_;
    done_.wait(l, [&] { return freed_ >= target; });
  }

 private:
  void Run() {
    std::unique_lock<std::mutex> l(mu_);
    for (;;) {
      cv_.wait(l, [&] { return stop_ || head_ != nullptr; });
      if (head_ == nullptr) return;  // stopping, and nothing left
      const ResidentSegment* list = head_;
      head_ = nullptr;
      l.unlock();
      uint64_t n = 0;
      while (list != nullptr) {
        const ResidentSegment* next = list->next;
        store_->Unref(list->ref_slots.data(), list->ref_slots.size());
        delete list;
        list = next;
        ++n;
      }
      l.lock();
      freed_ += n;
      done_.notify_all();
    }
  }

  PQStore* store_;
  std::mutex mu_;
  std::condition_variable cv_, done_;
  const ResidentSegment* head_ = nullptr;
  uint64_t queued_ = 0, freed_ = 0;
  bool stop_ = false;
  std::thread thread_;  // last member: starts once the others are initialized
};

// Read-only file for positioned reads (thread-safe).
class ReadOnlyFile {
 public:
  ReadOnlyFile() = default;
  ReadOnlyFile(const ReadOnlyFile&) = delete;
  ReadOnlyFile& operator=(const ReadOnlyFile&) = delete;
  ~ReadOnlyFile() {
    if (fd_ >= 0) ::close(fd_);
  }
  void Open(const std::string& path) {
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    FUSION_CHECK(fd_ >= 0, "cannot open %s: %s", path.c_str(), std::strerror(errno));
  }
  uint64_t Size() const {
    struct stat sb;
    FUSION_CHECK(::fstat(fd_, &sb) == 0, "stat %s: %s", path_.c_str(), std::strerror(errno));
    return static_cast<uint64_t>(sb.st_size);
  }
  void ReadAt(void* buf, size_t n, uint64_t off) const {
    size_t got = 0;
    while (got < n) {
      const ssize_t r = ::pread(fd_, static_cast<char*>(buf) + got, n - got,
                                static_cast<off_t>(off + got));
      if (r < 0 && errno == EINTR) continue;
      FUSION_CHECK(r > 0, "read %s at %llu: %s", path_.c_str(),
                   static_cast<unsigned long long>(off + got),
                   r == 0 ? "unexpected end of file" : std::strerror(errno));
      got += static_cast<size_t>(r);
    }
  }

 private:
  std::string path_;
  int fd_ = -1;
};

template <class T>
class NodeEngineImpl : public NodeEngine {
 public:
  NodeEngineImpl(const NodeOptions& o, const IndexMeta& meta, PartitionManifest manifest)
      : opts_(o), man_(std::make_shared<const PartitionManifest>(std::move(manifest))) {
    const PartitionManifest& man = *man_;
    auto path = [&](const std::string& f) { return JoinPath(o.index_dir, f); };
    dim_ = static_cast<uint32_t>(meta.GetU64("dim"));
    n_ = meta.GetU64("num_vectors");
    ids_ = std::max<uint64_t>(n_, o.max_vectors);
    assign_ = AssignOf(meta);
    FUSION_CHECK(man.payload == kPayloadListsLocations,
                 "the partition directory %s has payload '%s': its posting lists carry no raw-vector "
                 "locations (rerun rtier_segment)",
                 o.partitions_dir.c_str(), man.payload.c_str());
    FUSION_CHECK(o.layout.empty() || o.layout == man.layout,
                 "the partitions' locations refer to the '%s' layout, not '%s'",
                 man.layout.c_str(), o.layout.c_str());
    const std::string layouts = meta.GetOr("layouts", "");
    FUSION_CHECK(("," + layouts + ",").find("," + man.layout + ",") != std::string::npos,
                 "index has no '%s' layout (available: %s)", man.layout.c_str(), layouts.c_str());
    FUSION_CHECK(man.raw.vec_bytes == dim_ * DTypeSize(DTypeOf<T>()),
                 "the partitions' page geometry has %u-byte vectors, the index %zu-byte ones",
                 man.raw.vec_bytes, dim_ * DTypeSize(DTypeOf<T>()));
    FUSION_CHECK(o.num_workers >= 1, "need at least one worker");
    FUSION_CHECK(o.max_nprobe >= 1 && o.max_rerank >= 1, "max_nprobe and max_rerank must be >= 1");
    FUSION_CHECK(o.fetch_cache_bytes > 0, "the fetch cache's bound must be above 0");
    geom_ = man.raw;
    layout_name_ = man.layout;
    payload_ = man.payload;
    space_ = MakeL2Space(DTypeOf<T>(), dim_);
    segs_.resize(man.num_partitions);
    // Lists: the build's, then room for the ones major epochs add (U14), each registered as it
    // arrives -- created by StageVersions, or in a segment loaded from a peer.
    PublishLists(MakeLists(man));
    index_pages_path_ = path(files::LayoutVectors(man.layout));
    // Inserts make lists longer (U14): o.max_list_len leaves room for them.
    max_list_len_ = std::max<uint32_t>(std::max(o.max_list_len, man.max_list_len), 1);
    // The candidate buffers, allocated once per worker (the GPU backend's in device memory); a
    // query uses as many as it gathers. Room for max_nprobe lists of max_list_len_ each, or, for
    // lists that never change, for the max_nprobe longest, since a request names each list once:
    // with a few very long lists the first is many times the second (SPACEV-1B: ten times, more
    // than a GPU's memory).
    const uint64_t room =
        static_cast<uint64_t>(std::min<uint32_t>(o.max_nprobe, man.num_lists)) * max_list_len_;
    const uint64_t max_cand = o.max_candidates ? std::min<uint64_t>(o.max_candidates, room) : room;
    FUSION_CHECK(max_cand < 0xFFFFFFFFull, "max_nprobe too large");
    max_candidates_ = static_cast<uint32_t>(max_cand);

    // PQ codes: node-level store, filled as partitions arrive (fusion/pq_store.h). The index's
    // pq_codes.bin is only read to bootstrap (PQSource::kIndex) and, after a full rebuild, for
    // the codes a generation's partitions need (PQSource::kGenIndex), and opened when a code is
    // first read from it (PQFile): a node that starts on a warmup snapshot's codes (pq_file), or
    // joins later with its codes from peers, needs no copy of the file.
    PQCodebook cb = PQCodebook::Load(path(files::kPQCodebook));
    pq_path_ = path(files::kPQCodes);
    codebook_crc_ = Crc32(cb.centroids(), static_cast<size_t>(cb.m()) * kPQKsub * cb.dsub() * sizeof(float));
    const uint64_t cap = o.pq_capacity ? o.pq_capacity : ids_;
    FUSION_CHECK(cap <= ids_, "PQ capacity %llu exceeds the %llu vector IDs",
                 static_cast<unsigned long long>(cap), static_cast<unsigned long long>(ids_));
    // U15, under test on this branch: with the GPU backend the codes are in device memory only,
    // and the store keeps their bookkeeping; the CPU backend filters from the store's host copy.
    const bool gpu = o.device == FilterDevice::kGpu;
    store_ = std::make_unique<PQStore>(ids_, cb.m(), cap, /*host_copy=*/!gpu);
    codebook_ = std::make_unique<PQCodebook>(cb);
    reclaimer_ = std::make_unique<Reclaimer>(store_.get());

    FilterConfig fc;
    fc.num_workers = o.num_workers;
    fc.max_candidates = max_candidates_;
    fc.max_topn = o.max_rerank;
    fc.gpu_device = o.gpu_device;
    fc.slot_addressed = true;
    if (gpu) {
      filter_ = CreateGpuFilter(cb, nullptr, cap, fc);
      FilterBackend* fb = filter_.get();
      store_->SetMirror([fb](const uint32_t* slots, uint32_t n, const uint8_t* codes) {
        fb->StoreCodes(slots, n, codes);
      });
      store_->SetReader([fb](const uint32_t* slots, uint32_t n, uint8_t* out) { fb->LoadCodes(slots, n, out); });
    } else {
      filter_ = CreateCpuFilter(cb, store_->codes(), cap, fc);
    }
    if (!o.pq_file.empty()) {  // with the mirror set, so that the device gets them
      Timer t;
      const uint64_t k = store_->Restore(o.pq_file, codebook_crc_);
      Log("PQ codes: %llu from %s in %.1f s", static_cast<unsigned long long>(k), o.pq_file.c_str(), t.Sec());
    }

    // Raw vectors: node-level too, a sparse copy of the page file filled as partitions arrive
    // (fusion/raw_store.h). The index's page file is only read to bootstrap. A node of the Remote
    // baseline keeps nothing it reads from the tier, as Koala's workers keep nothing they read from
    // their remote store: its store stays empty, with no read cache.
    RawLayout raw_layout = man.raw;  // with room for the locations of inserted vectors
    raw_layout.num_pages = std::max<uint64_t>(raw_layout.num_pages, o.max_pages);
    FUSION_CHECK(!o.raw_reuse || !o.raw_file.empty(), "raw vectors to reuse need their file (--raw-file)");
    FUSION_CHECK(o.raw_remote.empty() || (!o.raw_reuse && o.max_vectors == 0 && o.max_pages == 0),
                 "a node on the remote raw-vector tier holds no raw vector of its own (--raw-reuse) and takes no "
                 "inserted ones (--max-vectors, --max-pages)");
    raw_ = std::make_unique<RawStore>(o.raw_file, raw_layout, o.direct_io, o.raw_reuse);
    raw_->SetCache(o.raw_remote.empty() ? o.raw_cache_bytes : 0);
    // Every device read is counted; with --peer-reads-first, at most --io-depth are at the device
    // at once, peers' first; only --read-iops limits their rate (fusion/read_budget.h).
    FUSION_CHECK(!(o.peer_reads_first && o.own_reads_first), "peers' reads first or the node's own first, not both");
    budget_ = std::make_unique<ReadBudget>(o.read_iops,
                                           o.peer_reads_first  ? ReadOrder::kPeersFirst
                                           : o.own_reads_first ? ReadOrder::kOwnFirst
                                                               : ReadOrder::kArrival,
                                           o.io_depth);
    raw_->SetReadBudget(budget_.get());
    for (int i = 0; i < o.num_workers; ++i) {
      auto w = std::make_unique<Worker>();
      // A hit in the read cache reaches neither the read budget nor the device.
      w->reader = CachedPageReader(ChargedPageReader(MakePageReader(raw_->pages(), o.io, o.io_depth), budget_.get()),
                                   raw_->cache());
      w->scratch = std::make_unique<RerankScratch>(o.max_rerank, man.raw.page_size);
      w->qf.resize(dim_);
      w->locs.resize(o.max_rerank);
      workers_.push_back(std::move(w));
    }
    writer_ = std::thread([this] { WriterLoop(); });
    extra_worker_ = std::thread([this] { ExtraLoop(); });
  }

  ~NodeEngineImpl() override {
    {
      std::lock_guard<std::mutex> l(load_mu_);
      stop_poller_ = true;
    }
    load_cv_.notify_all();
    if (load_poller_.joinable()) load_poller_.join();
    {
      std::lock_guard<std::mutex> l(extra_mu_);
      stop_extra_ = true;
      extra_n_.store(0, std::memory_order_relaxed);  // a worker waiting for room in the cache gives up
    }
    extra_cv_.notify_all();
    WakeExtraWait();
    if (extra_worker_.joinable()) extra_worker_.join();  // it caches into the writer's queue
    {
      std::lock_guard<std::mutex> l(cache_mu_);
      stop_writer_ = true;
    }
    writer_cv_.notify_all();
    room_cv_.notify_all();
    if (writer_.joinable()) writer_.join();  // installs what is still queued first
  }

  // ------------------------------------------------------------------ staging
  // The build's graph (version 0), with room for the heads major epochs add.
  void LoadGraph(const std::string& path) override {
    InstallLoaded(std::make_shared<HnswIndex>(space_.get(), path, false, Lists()->capacity), 0);
  }

  uint64_t ReadGraph(uint32_t version, uint64_t off, size_t n, std::vector<uint8_t>* out,
                     uint64_t* stamp) const override {
    // Pinned as a search of the graph alone: a merge or an edit in place waits for the copy.
    const GraphRef r = Graph(version);
    if (r.patch)
      throw NotResidentError(StrFormat("graph version %u is a patch staged here, not merged: a graph transfer "
                                       "sends a merged graph", version));
    std::shared_ptr<const GraphImage> img;
    {
      // One layout for every chunk of a transfer, made again when the graph changes.
      std::lock_guard<std::mutex> l(image_mu_);
      if (!image_ || image_stamp_ != r.stamp) {
        image_ = std::make_shared<const GraphImage>(*r.g);
        image_stamp_ = r.stamp;
      }
      img = image_;
    }
    FUSION_CHECK(off <= img->size(), "GRAPH_GET at byte %llu of a %llu-byte graph",
                 static_cast<unsigned long long>(off), static_cast<unsigned long long>(img->size()));
    out->resize(static_cast<size_t>(std::min<uint64_t>(n, img->size() - off)));
    img->Read(*r.g, off, out->size(), out->data());
    *stamp = r.stamp;
    return img->size();
  }

  uint64_t PutGraph(uint64_t off, const uint8_t* p, size_t n) override {
    std::lock_guard<std::mutex> l(loader_mu_);
    if (off == 0) {
      loader_.reset();
      if (n == 0) return 0;
      loader_ = std::make_unique<GraphLoader>(space_.get(), Lists()->capacity);
    }
    FUSION_CHECK(loader_ != nullptr && loader_->received() == off,
                 "GRAPH_PUT at byte %llu of a graph that has %llu bytes in", static_cast<unsigned long long>(off),
                 static_cast<unsigned long long>(loader_ ? loader_->received() : 0));
    try {
      loader_->Append(p, n);
    } catch (...) {
      loader_.reset();  // a graph that went wrong half way is given up, with its memory
      throw;
    }
    return loader_->received();
  }

  void InstallGraph(uint32_t version, uint64_t size) override {
    std::unique_ptr<HnswIndex> g;
    {
      std::lock_guard<std::mutex> l(loader_mu_);
      FUSION_CHECK(loader_ != nullptr && loader_->complete() && loader_->received() == size,
                   "GRAPH_INSTALL of %llu bytes: %llu are in, %s", static_cast<unsigned long long>(size),
                   static_cast<unsigned long long>(loader_ ? loader_->received() : 0),
                   loader_ && loader_->complete() ? "a whole graph" : "not a whole graph");
      g = loader_->Take();
      loader_.reset();
    }
    InstallLoaded(std::shared_ptr<HnswIndex>(std::move(g)), version);
  }

  // The graph at `version` replaces this node's. The build's graph (version 0) has a head per
  // list of the manifest; major epochs (U14) add heads after them, within the room.
  void InstallLoaded(std::shared_ptr<HnswIndex> g, uint32_t version) {
    const uint32_t num_lists = Man()->num_lists;
    FUSION_CHECK(version == 0 ? g->getCurrentElementCount() == num_lists : g->getCurrentElementCount() >= num_lists,
                 "graph version %u has %zu heads but the partition manifest has %u lists", version,
                 static_cast<size_t>(g->getCurrentElementCount()), num_lists);
    g->setEf(1);  // the search width is passed per call (see NavigateImpl)
    std::lock_guard<std::mutex> l(graph_mu_);
    graph_ = std::move(g);
    graph_version_ = version;
    patch_.reset();
    graph_busy_ = false;
    ++graph_stamp_;
  }

  bool has_graph() const override {
    std::lock_guard<std::mutex> l(graph_mu_);
    return graph_ != nullptr;
  }

  GraphState graph_state() const override {
    GraphState st;
    std::lock_guard<std::mutex> l(graph_mu_);
    if (!graph_) return st;
    st.loaded = true;
    st.version = graph_version_;
    st.patch = patch_ ? patch_->patch.version : 0;
    st.count = graph_->cur_element_count;
    st.capacity = graph_->max_elements_;
    st.deleted = graph_->num_deleted_;
    return st;
  }

  // ----------------------------------------------------- generations (U14 full rebuild)
  void SwitchGeneration(uint32_t generation, const std::string& index_dir, const std::string& partitions_dir,
                        uint32_t max_candidates) override {
    OwnRawOnly("a full rebuild");  // it places the next generation where the raw vectors are
    // Everything the generation brings is read and checked before anything changes.
    const IndexMeta meta = IndexMeta::Load(JoinPath(index_dir, files::kMeta));
    FUSION_CHECK(meta.GetU64("dim") == dim_ && ParseDType(meta.Get("dtype")) == DTypeOf<T>(),
                 "generation %u: %s holds %s vectors of %llu dimensions, this node %s ones of %u",
                 generation, index_dir.c_str(), meta.Get("dtype").c_str(),
                 static_cast<unsigned long long>(meta.GetU64("dim")), DTypeName(DTypeOf<T>()), dim_);
    const uint64_t n = meta.GetU64("num_vectors");
    FUSION_CHECK(n <= ids_, "generation %u has %llu vectors, this node has room for %llu IDs", generation,
                 static_cast<unsigned long long>(n), static_cast<unsigned long long>(ids_));
    // One codebook for every generation: the PQ codes this node holds stay valid.
    const PQCodebook cb = PQCodebook::Load(JoinPath(index_dir, files::kPQCodebook));
    const size_t cb_floats = static_cast<size_t>(cb.m()) * kPQKsub * cb.dsub();
    FUSION_CHECK(cb.m() == codebook_->m() && cb.dim() == codebook_->dim() &&
                     std::memcmp(cb.centroids(), codebook_->centroids(), cb_floats * sizeof(float)) == 0,
                 "generation %u: %s has another PQ codebook (a full rebuild keeps the codebook)", generation,
                 index_dir.c_str());
    auto man = std::make_shared<const PartitionManifest>(PartitionManifest::Load(partitions_dir));
    FUSION_CHECK(man->payload == payload_ && man->layout == layout_name_ &&
                     man->raw.page_size == geom_.page_size && man->raw.vec_bytes == geom_.vec_bytes &&
                     man->raw.vectors_per_page == geom_.vectors_per_page &&
                     man->raw.num_pages <= raw_->layout().num_pages,
                 "generation %u: %s refers to another page file than this node's (a full rebuild keeps "
                 "the vectors' locations)", generation, partitions_dir.c_str());
    // A list longer than max_list_len_ is refused when its partition loads, as any other. Buffers
    // sized for the lists hold what the caller says the generation's longest need: this node sees
    // only its own partitions, after the switch.
    if (opts_.max_candidates) {
      FUSION_CHECK(max_candidates != 0,
                   "generation %u: this node's candidate buffers hold %u postings, sized for its lists "
                   "(--max-candidates): the switch must say how many the generation's %u longest lists hold",
                   generation, max_candidates_, opts_.max_nprobe);
      FUSION_CHECK(max_candidates <= max_candidates_,
                   "generation %u: its %u longest lists hold %u postings, more than this node's candidate buffers "
                   "(%u, --max-candidates)",
                   generation, opts_.max_nprobe, max_candidates, max_candidates_);
    } else {
      FUSION_CHECK(static_cast<uint64_t>(std::min<uint32_t>(opts_.max_nprobe, man->num_lists)) * max_list_len_ <=
                       max_candidates_,
                   "generation %u: %u lists of up to %u postings exceed the filter's candidate buffers", generation,
                   man->num_lists, max_list_len_);
    }
    std::shared_ptr<ReadOnlyFile> pq = OpenPQFile(JoinPath(index_dir, files::kPQCodes), n, cb.m());
    std::unique_ptr<ListMap> lm = MakeLists(*man);
    std::shared_ptr<HnswIndex> old_graph;
    {
      std::lock_guard<std::mutex> sl(seg_mu_);
      for (uint32_t p = 0; p < segs_.size(); ++p)
        FUSION_CHECK(segs_[p].empty(), "generation %u: partition %u is still resident (evict every partition first)",
                     generation, p);
      std::lock_guard<std::mutex> gl(graph_mu_);
      FUSION_CHECK(!graph_busy_, "the graph is being changed");
      old_graph = std::move(graph_);  // searches still running keep their own reference
      patch_.reset();
      graph_version_ = 0;
      ++graph_stamp_;
      segs_.assign(man->num_partitions, {});
      std::lock_guard<std::mutex> l(gen_mu_);
      man_ = man;
      pq_file_ = pq;
      n_ = n;
      assign_ = AssignOf(meta);
      lists_.store(lm.get(), std::memory_order_release);
      list_maps_.push_back(std::move(lm));
      generation_.store(generation);
    }
    {
      std::lock_guard<std::mutex> l(index_pages_mu_);
      index_pages_path_ = JoinPath(index_dir, files::LayoutVectors(layout_name_));
      index_pages_.reset();
    }
    resident_version_.fetch_add(1);
  }

  uint64_t RawSave() override { return raw_->SaveBitmap(); }
  uint64_t PQSave(const std::string& path) override { return store_->Save(path, codebook_crc_); }

  std::vector<uint64_t> RawBitmap() const override {
    std::lock_guard<std::mutex> l(cache_mu_);  // the writer moves a vector to the SSD under it
    std::vector<uint64_t> bits = raw_->Bitmap();
    for (const auto& kv : cache_) bits[kv.first >> 6] |= uint64_t{1} << (kv.first & 63);
    return bits;
  }

  // ------------------------------------------------------- graph patches (U14)
  void StageGraphPatch(const uint8_t* data, size_t n) override {
    GraphPatch p = GraphPatch::Parse(data, n);
    std::shared_ptr<HnswIndex> g;
    uint32_t v = 0;
    {
      std::lock_guard<std::mutex> l(graph_mu_);
      if (!graph_) throw NoGraphError("navigation graph is not loaded on this node");
      FUSION_CHECK(!graph_busy_, "the graph is being changed");
      g = graph_;
      v = graph_version_;
    }
    FUSION_CHECK(p.base_version == v && p.version == v + 1,
                 "graph patch from version %u to %u, the graph is at version %u", p.base_version, p.version, v);
    auto sp = std::make_shared<const StagedPatch>(StagePatch(*g, std::move(p)));
    std::lock_guard<std::mutex> l(graph_mu_);
    FUSION_CHECK(graph_ == g && graph_version_ == v && !graph_busy_, "the graph changed while a patch was staged");
    patch_ = std::move(sp);
  }

  void MergeGraphPatch(uint32_t version) override {
    std::shared_ptr<HnswIndex> g;
    std::shared_ptr<const StagedPatch> sp;
    {
      std::lock_guard<std::mutex> l(graph_mu_);
      if (!graph_) throw NoGraphError("navigation graph is not loaded on this node");
      if (!patch_ || patch_->patch.version != version) {
        if (graph_version_ == version) return;  // merged already
        throw NotResidentError(StrFormat("graph patch %u is not staged (the graph is at version %u)", version,
                                         graph_version_));
      }
      FUSION_CHECK(!graph_busy_, "the graph is being changed");
      graph_busy_ = true;  // searches of the version before the patch are refused from here on
      g = graph_;
      sp = patch_;
    }
    WaitPlainSearches();
    // Searches through the patch go on: they read the elements written here from the patch. If
    // the merge fails half way the graph stays busy (no search of it alone) until a LoadGraph.
    ApplyPatch(*g, *sp);
    std::lock_guard<std::mutex> l(graph_mu_);
    graph_version_ = version;
    patch_.reset();
    graph_busy_ = false;
    ++graph_stamp_;
  }

  bool DropGraphPatch(uint32_t version) override {
    std::lock_guard<std::mutex> l(graph_mu_);
    if (!patch_ || patch_->patch.version != version) return false;
    patch_.reset();
    return true;
  }

  std::vector<uint8_t> EditGraph(uint32_t version, const uint32_t* labels, const void* vecs, uint32_t nnew,
                                 const uint32_t* deleted, uint32_t ndeleted) override {
    std::shared_ptr<HnswIndex> g;
    uint32_t base = 0;
    {
      std::lock_guard<std::mutex> l(graph_mu_);
      if (!graph_) throw NoGraphError("navigation graph is not loaded on this node");
      FUSION_CHECK(!patch_ && !graph_busy_, "the graph has a staged patch or is being changed");
      FUSION_CHECK(version == graph_version_ + 1, "an edit to version %u of a graph at version %u", version,
                   graph_version_);
      g = graph_;
      base = graph_version_;
    }
    // Refused before anything changes.
    FUSION_CHECK(g->cur_element_count + nnew <= g->max_elements_,
                 "the graph has room for %zu heads, it holds %zu and the edit adds %u (rtier_node --graph-headroom)",
                 g->max_elements_, static_cast<size_t>(g->cur_element_count), nnew);
    std::vector<hnswlib::tableint> dead(ndeleted);
    {
      std::lock_guard<std::mutex> l(g->label_lookup_lock);
      std::unordered_set<uint32_t> seen;
      for (uint32_t i = 0; i < nnew; ++i)
        FUSION_CHECK(g->label_lookup_.count(labels[i]) == 0 && seen.insert(labels[i]).second,
                     "head %u exists already", labels[i]);
      for (uint32_t i = 0; i < ndeleted; ++i) {
        const auto it = g->label_lookup_.find(deleted[i]);
        FUSION_CHECK(it != g->label_lookup_.end(), "head %u is not in the graph", deleted[i]);
        FUSION_CHECK(!g->isMarkedDeleted(it->second) && seen.insert(deleted[i]).second,
                     "head %u is deleted already", deleted[i]);
        dead[i] = it->second;
      }
    }
    {
      std::lock_guard<std::mutex> l(graph_mu_);
      FUSION_CHECK(graph_ == g && !patch_ && !graph_busy_, "the graph changed meanwhile");
      graph_busy_ = true;
    }
    WaitPlainSearches();
    // The elements an insert changes: the new one, and the neighbors it links to at every level
    // (hnswlib rewrites exactly those lists, in mutuallyConnectNewElement). If an insert fails
    // half way the graph stays busy (no search) until a LoadGraph.
    std::vector<uint32_t> changed;
    const T* x = static_cast<const T*>(vecs);
    for (uint32_t i = 0; i < nnew; ++i) {
      g->addPoint(x + static_cast<size_t>(i) * dim_, labels[i]);
      hnswlib::tableint id;
      {
        std::lock_guard<std::mutex> l(g->label_lookup_lock);
        id = g->label_lookup_.at(labels[i]);
      }
      changed.push_back(id);
      for (int level = 0; level <= g->element_levels_[id]; ++level) {
        hnswlib::linklistsizeint* ll = level == 0 ? g->get_linklist0(id) : g->get_linklist(id, level);
        const unsigned short k = g->getListCount(ll);
        for (unsigned short j = 0; j < k; ++j) changed.push_back(ll[1 + j]);
      }
    }
    for (hnswlib::tableint id : dead) {
      g->markDeletedInternal(id);
      changed.push_back(id);
    }
    GraphPatch p = CapturePatch(*g, std::move(changed), base, version);
    {
      std::lock_guard<std::mutex> l(graph_mu_);
      graph_version_ = version;
      graph_busy_ = false;
      ++graph_stamp_;
    }
    return p.Serialize();
  }

  // Seeds: the member farthest from the mean, then the member farthest from it (ties: the first
  // found). Then a 2-means whose assignment splits the members in halves -- ordered by how much
  // closer they are to one center than to the other -- until it stops changing.
  void SplitCodes(const uint8_t* codes, uint32_t n, uint8_t* side, uint32_t heads[2]) const override {
    FUSION_CHECK(n >= 2, "a list of %u postings cannot split", n);
    const uint32_t m = codebook_->m();
    std::vector<float> x(static_cast<size_t>(n) * dim_);
    for (uint32_t i = 0; i < n; ++i)
      codebook_->Decode(codes + static_cast<size_t>(i) * m, x.data() + static_cast<size_t>(i) * dim_);
    auto row = [&](uint32_t i) { return x.data() + static_cast<size_t>(i) * dim_; };
    auto d2 = [&](const float* a, const float* b) { return L2Sqr(a, b, dim_); };
    std::vector<float> c0(dim_, 0.f), c1(dim_, 0.f);
    for (uint32_t i = 0; i < n; ++i)
      for (uint32_t d = 0; d < dim_; ++d) c0[d] += row(i)[d] / static_cast<float>(n);
    auto farthest = [&](const float* from, uint32_t skip) {
      uint32_t best = n;
      float bd = -1.f;
      for (uint32_t i = 0; i < n; ++i) {
        if (i == skip) continue;
        const float d = d2(row(i), from);
        if (d > bd) {
          bd = d;
          best = i;
        }
      }
      return best;
    };
    const uint32_t a = farthest(c0.data(), n);
    const uint32_t b = farthest(row(a), a);
    c0.assign(row(a), row(a) + dim_);
    c1.assign(row(b), row(b) + dim_);
    std::vector<uint8_t> cur(n, 2);
    std::vector<std::pair<float, uint32_t>> order(n);
    const uint32_t half = (n + 1) / 2;
    std::vector<float>* cs[2] = {&c0, &c1};
    for (int it = 0; it < 32; ++it) {
      for (uint32_t i = 0; i < n; ++i) order[i] = {d2(row(i), c0.data()) - d2(row(i), c1.data()), i};
      std::sort(order.begin(), order.end());
      bool same = true;
      for (uint32_t k = 0; k < n; ++k) {
        const uint8_t s = k < half ? 0 : 1;
        same = same && cur[order[k].second] == s;
        cur[order[k].second] = s;
      }
      for (int s = 0; s < 2; ++s) {
        std::fill(cs[s]->begin(), cs[s]->end(), 0.f);
        const float cnt = static_cast<float>(s == 0 ? half : n - half);
        for (uint32_t i = 0; i < n; ++i)
          if (cur[i] == s)
            for (uint32_t d = 0; d < dim_; ++d) (*cs[s])[d] += row(i)[d] / cnt;
      }
      if (same) break;
    }
    for (int s = 0; s < 2; ++s) {
      float bd = 0.f;
      heads[s] = n;
      for (uint32_t i = 0; i < n; ++i) {
        if (cur[i] != s) continue;
        const float d = d2(row(i), cs[s]->data());
        if (heads[s] == n || d < bd) {
          bd = d;
          heads[s] = i;
        }
      }
    }
    std::copy(cur.begin(), cur.end(), side);
  }

  void NearestHeads(const uint8_t* codes, uint32_t n, uint32_t ef, uint32_t* lists) const override {
    const GraphRef r = Graph(kNewestGraph);
    const uint32_t m = codebook_->m();
    std::vector<float> xf(dim_);
    std::vector<T> q(dim_);
    for (uint32_t i = 0; i < n; ++i) {
      codebook_->Decode(codes + static_cast<size_t>(i) * m, xf.data());
      for (uint32_t d = 0; d < dim_; ++d) q[d] = FromFloat(xf[d]);
      auto res = r.Search(q.data(), std::max<uint32_t>(ef, 1));
      FUSION_CHECK(!res.empty(), "the graph has no head left");
      while (res.size() > 1) res.pop();
      lists[i] = static_cast<uint32_t>(res.top().second);
    }
  }

  void LoadPartition(uint32_t p, const std::string& seg_path, PQSource pq, uint32_t version,
                     uint16_t fallback_holder) override {
    const uint32_t num_parts = Man()->num_partitions;
    FUSION_CHECK(p < num_parts, "partition %u out of range (%u partitions)", p, num_parts);
    ListSegment seg = LoadSegment(seg_path);
    FUSION_CHECK(seg.partition == p, "%s holds partition %u, not %u", seg_path.c_str(), seg.partition, p);
    Install(p, version, &seg, seg_path, pq, fallback_holder);
  }

  uint64_t ReadSegment(uint32_t p, uint32_t version, uint64_t off, size_t n, std::vector<uint8_t>* out,
                       uint64_t* stamp) const override {
    std::shared_ptr<const ResidentSegment> rs;  // pinned: an eviction meanwhile fails the next chunk
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      FUSION_CHECK(p < segs_.size(), "partition %u out of range", p);
      rs = SegmentLocked(p, &version);
    }
    if (!rs) throw NotResidentError(StrFormat("partition %u is not resident at version %u", p, version));
    const uint64_t size = SegmentImageSize(rs->seg);
    FUSION_CHECK(off <= size, "SEGMENT_GET at byte %llu of a %llu-byte segment", static_cast<unsigned long long>(off),
                 static_cast<unsigned long long>(size));
    out->resize(static_cast<size_t>(std::min<uint64_t>(n, size - off)));
    // Every posting with its current holder: this node, by its ID, for the vectors it holds. A
    // holder that changes between two chunks is still one: no node drops a vector it has held.
    const uint16_t me = self_id_.load();
    ReadSegmentImage(rs->seg, off, out->size(), out->data(), [&](size_t first, size_t count, uint16_t* hs) {
      for (size_t i = 0; i < count; ++i) {
        const uint16_t h = rs->Holder(first + i);
        FUSION_CHECK(h != kSelfHolder || me != kNoHolder,
                     "partition %u: this node holds vectors of it but does not know its own node ID (SetNodes)", p);
        hs[i] = h == kSelfHolder ? me : h;
      }
    });
    *stamp = rs->stamp;
    return size;
  }

  uint64_t PutSegment(uint32_t p, uint32_t version, uint64_t off, const uint8_t* bytes, size_t n) override {
    const uint32_t num_parts = Man()->num_partitions;
    FUSION_CHECK(p < num_parts, "partition %u out of range (%u partitions)", p, num_parts);
    const SegmentKey key(p, version);
    // Under the lock throughout: one chunk's copy, while other partitions' wait.
    std::lock_guard<std::mutex> l(recv_mu_);
    auto it = received_.find(key);
    if (off == 0) {
      if (it != received_.end()) received_.erase(it);
      if (n == 0) return 0;
      it = received_.emplace(key, std::make_shared<SegmentLoader>(p, Lists()->capacity, max_list_len_)).first;
    }
    FUSION_CHECK(it != received_.end() && it->second->received() == off,
                 "SEGMENT_PUT at byte %llu of partition %u's version %u, which has %llu bytes in",
                 static_cast<unsigned long long>(off), p, version,
                 static_cast<unsigned long long>(it != received_.end() ? it->second->received() : 0));
    try {
      it->second->Append(bytes, n);
      if (it->second->complete()) CheckLists(it->second->segment(), StrFormat("partition %u from its owner", p));
    } catch (...) {
      received_.erase(it);  // a segment that went wrong half way is given up, with its memory
      throw;
    }
    return it->second->received();
  }

  void InstallSegment(uint32_t p, uint32_t version) override {
    const SegmentKey key(p, version);
    std::shared_ptr<SegmentLoader> rec;
    {
      std::lock_guard<std::mutex> l(recv_mu_);
      auto it = received_.find(key);
      FUSION_CHECK(it != received_.end() && it->second->complete(),
                   "SEGMENT_INSTALL of partition %u's version %u: %s", p, version,
                   it == received_.end() ? "not received" : "not received whole");
      rec = std::move(it->second);  // out of reach of a PQ listing or a put meanwhile
      received_.erase(it);
    }
    try {
      Install(p, version, &rec->segment(), StrFormat("partition %u from its owner", p), PQSource::kPresent,
              kNoHolder);
    } catch (...) {
      // Received still, for another try, unless a transfer of it began again -- or Install had
      // taken it (a segment has offsets until moved from) and failed after: the generation changed.
      if (!rec->segment().offsets.empty()) {
        std::lock_guard<std::mutex> l(recv_mu_);
        received_.emplace(key, std::move(rec));
      }
      throw;
    }
  }

  // Loads *seg as version `version` of partition p (see LoadPartition); what names it in errors.
  // *seg is taken only once nothing can fail: until then a refusal leaves it whole.
  void Install(uint32_t p, uint32_t version, ListSegment* seg, const std::string& what, PQSource pq,
               uint16_t fallback_holder) {
    // A version that update batches made can hold lists longer than the build's (U14): refuse
    // it here, before the flip, rather than fail the queries that gather it.
    for (size_t li = 0; li + 1 < seg->offsets.size(); ++li)
      FUSION_CHECK(seg->offsets[li + 1] - seg->offsets[li] <= max_list_len_,
                   "%s: list %u holds %llu postings, more than the %u a request may gather (--max-list-len)",
                   what.c_str(), seg->list_ids[li],
                   static_cast<unsigned long long>(seg->offsets[li + 1] - seg->offsets[li]), max_list_len_);
    auto rs = std::make_unique<ResidentSegment>();
    const std::vector<uint32_t>& ids = seg->ids;
    const std::vector<uint32_t>& locs = seg->locs;
    const uint64_t nlocs = raw_->layout().locations();
    for (size_t j = 0; j < locs.size(); ++j)
      FUSION_CHECK(locs[j] < nlocs, "%s: raw-vector location %u out of range (%llu locations)", what.c_str(),
                   locs[j], static_cast<unsigned long long>(nlocs));
    // Per distinct vector: the PQ code (one reference each) and, at a bootstrap, the raw vector.
    // Per posting, below: its holder and its code's slot. All in passes over the postings,
    // without sorting them (Amazon 300M: 37M postings over 7M vectors a partition; sorting their
    // locations and searching each posting's among them took 20 of a load's 26 s), and with the
    // PQ store's lock held only for the references.
    const Distinct d = DistinctVectors(*seg, what);
    rs->holders.reset(new std::atomic<uint16_t>[ids.size()]);
    if (pq == PQSource::kIndex) {
      FillFromIndex(d.ids);
      if (!raw_remote()) FillRawFromIndex(d.locs);
      for (size_t j = 0; j < ids.size(); ++j) rs->SetHolder(j, kSelfHolder);
    } else if (raw_remote()) {
      // The Remote baseline: whichever node held a vector before, this one reads it from the remote
      // tier, so no posting names a holder -- not even a partition coming back, whose postings name
      // this node, which holds nothing.
      if (pq == PQSource::kGenIndex) FillFromIndex(d.ids);
      for (size_t j = 0; j < ids.size(); ++j) rs->SetHolder(j, kSelfHolder);
    } else {
      // A generation's partitions after a full rebuild (U14): the codes the node lacks come from
      // the generation's pq_codes.bin (one codebook: the same codes), the raw vectors from the
      // holders the postings record, as after a migration.
      if (pq == PQSource::kGenIndex) FillFromIndex(d.ids);
      // Each key's holder: this node if the vector is here, else the one the posting records.
      // A missing vector with no holder could never be fetched: refused before anything changes.
      const HeldView held = Held();
      const uint16_t me = self_id_.load();
      size_t unknown = 0;
      uint32_t first = 0;
      for (size_t j = 0; j < ids.size(); ++j) {
        uint16_t h = seg->holders.empty() ? kNoHolder : seg->holders[j];
        if (h == kNoHolder) h = fallback_holder;
        if (held.Has(locs[j])) {
          h = kSelfHolder;
        } else if (h == kNoHolder || h == me) {
          if (unknown++ == 0) first = locs[j];
        }
        rs->SetHolder(j, h);
      }
      if (unknown)
        throw RawMissingError(StrFormat("partition %u: %zu postings name raw vectors that are not on "
                                        "this node and record no other holder (first: location %u)",
                                        p, unknown, first));
    }
    // PQMissingError: nothing changed. The locations are recorded with the codes.
    TakeReferences(*seg, d, rs.get());
    rs->seg = std::move(*seg);
    std::vector<uint16_t>().swap(rs->seg.holders);  // in rs->holders now
    // The references are dropped (by the reclaimer) once the last holder -- the table below,
    // or a query that pinned the segment -- lets go of it.
    rs->version = version;
    rs->stamp = seg_stamp_.fetch_add(1) + 1;
    Reclaimer* reclaimer = reclaimer_.get();
    std::shared_ptr<const ResidentSegment> shared(
        rs.release(), [reclaimer](const ResidentSegment* r) { reclaimer->Push(r); });
    std::shared_ptr<const ResidentSegment> old;
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      FUSION_CHECK(p < segs_.size(), "partition %u out of range: the generation changed", p);
      auto& vs = segs_[p];  // ascending versions
      auto it = std::find_if(vs.begin(), vs.end(),
                             [&](const auto& r) { return r->version >= version; });
      if (it != vs.end() && (*it)->version == version) {
        old = std::move(*it);
        *it = std::move(shared);
      } else {
        vs.insert(it, std::move(shared));
      }
    }
    resident_version_.fetch_add(1);
  }

  bool EvictPartition(uint32_t p) override {
    std::vector<std::shared_ptr<const ResidentSegment>> old;
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      FUSION_CHECK(p < segs_.size(), "partition %u out of range", p);
      old.swap(segs_[p]);
    }
    {
      std::lock_guard<std::mutex> l(recv_mu_);
      received_.erase(received_.lower_bound(SegmentKey(p, 0)), received_.lower_bound(SegmentKey(p + 1, 0)));
    }
    const bool was = !old.empty();
    // Unless a request still holds the partition, its references are dropped (its codes are
    // cached) before we return. The source of its lists stays: a peer that got the partition
    // from here may still ask for its vectors.
    old.clear();
    reclaimer_->Flush();
    resident_version_.fetch_add(1);
    return was;
  }

  std::vector<uint32_t> ResidentPartitions() const override {
    std::lock_guard<std::mutex> l(seg_mu_);
    std::vector<uint32_t> r;
    for (uint32_t p = 0; p < segs_.size(); ++p)
      if (!segs_[p].empty()) r.push_back(p);
    return r;
  }

  std::vector<std::pair<uint32_t, uint32_t>> ResidentVersions() const override {
    std::lock_guard<std::mutex> l(seg_mu_);
    std::vector<std::pair<uint32_t, uint32_t>> r;
    for (uint32_t p = 0; p < segs_.size(); ++p)
      for (const auto& s : segs_[p]) r.emplace_back(p, s->version);
    return r;
  }

  // ------------------------------------------------------------ update batches (U14)
  std::vector<StageResult> StageVersions(const std::vector<VersionStage>& parts, const VersionEdits& e) override {
    OwnRawOnly("an update batch");  // its inserted vectors' raw vectors would stay here
    // A batch lengthens and adds lists, which buffers sized for the lists have no room for.
    FUSION_CHECK(!opts_.max_candidates,
                 "this node's candidate buffers are sized for lists that never change (--max-candidates %u): "
                 "it takes no update batch",
                 opts_.max_candidates);
    std::unordered_map<uint32_t, size_t> which;  // partition -> index in parts
    for (size_t i = 0; i < parts.size(); ++i) {
      const VersionStage& vs = parts[i];
      FUSION_CHECK(vs.partition < Man()->num_partitions, "partition %u out of range", vs.partition);
      FUSION_CHECK(vs.next != vs.base, "partition %u: the next version must differ from the base", vs.partition);
      FUSION_CHECK(which.emplace(vs.partition, i).second, "partition %u is listed twice", vs.partition);
    }
    auto staged = [&](uint32_t part, const char* what, uint32_t list) {
      const auto it = which.find(part);
      FUSION_CHECK(it != which.end(), "%s list %u of partition %u, which is not staged", what, list, part);
      return it->second;
    };
    // The lists a major epoch creates and removes, by index in parts.
    std::vector<std::vector<uint32_t>> created(parts.size()), removed(parts.size());
    std::unordered_map<uint32_t, size_t> created_in;  // list -> index in parts
    std::unordered_set<uint32_t> gone;               // the removed lists
    for (size_t c = 0; c < e.ncreated; ++c) {
      const uint32_t list = e.created[c], part = e.created_parts[c];
      const ListMap* lm = Lists();
      FUSION_CHECK(list < lm->capacity, "list %u is beyond the room for lists (%u; rtier_node --graph-headroom)",
                   list, lm->capacity);
      const uint32_t known = lm->part[list].load(std::memory_order_acquire);
      FUSION_CHECK(known == kInvalidId || known == part, "list %u is in partition %u, not %u", list, known, part);
      const size_t i = staged(part, "the batch creates", list);
      FUSION_CHECK(created_in.emplace(list, i).second, "list %u is created twice", list);
      created[i].push_back(list);
    }
    for (size_t r = 0; r < e.nremoved; ++r) {
      const uint32_t list = e.removed[r];
      const size_t i = staged(PartOf(list), "the batch removes", list);
      FUSION_CHECK(gone.insert(list).second && created_in.count(list) == 0,
                   "list %u is removed twice, or created and removed", list);
      removed[i].push_back(list);
    }
    const uint64_t space = raw_->layout().locations();
    const uint16_t me = self_id_.load();
    // The postings to add, by partition and list.
    struct Post {
      uint32_t id, loc;
      uint16_t holder;
    };
    std::vector<std::map<uint32_t, std::vector<Post>>> adds(parts.size());
    for (size_t a = 0; a < e.nadds; ++a) {
      const uint32_t list = e.lists[a];
      FUSION_CHECK(e.ids[a] < ids_, "vector ID %u out of range", e.ids[a]);
      FUSION_CHECK(e.locs[a] < space, "location %u out of range", e.locs[a]);
      size_t i;
      const auto ci = created_in.find(list);
      if (ci != created_in.end()) {
        i = ci->second;
      } else {
        i = staged(PartOf(list), "a posting names", list);
        FUSION_CHECK(gone.count(list) == 0, "a posting names list %u, which the batch removes", list);
      }
      // The posting's holder: this node if the raw vector is here (an insert was RAW_ADDed, a
      // posting moves within this node), else the node the posting names (it moves between
      // owners: the vector is fetched from there when a query needs it).
      uint16_t h = e.holders ? e.holders[a] : kNoHolder;
      if (Held(e.locs[a])) {
        h = kSelfHolder;
      } else if (!Fetchable(h) || h == me) {
        throw RawMissingError(StrFormat("vector %u at location %u is not on this node and its posting names no "
                                        "other holder (RAW_ADD it first)", e.ids[a], e.locs[a]));
      }
      adds[i][list].push_back({e.ids[a], e.locs[a], h});
    }
    std::vector<uint32_t> del(e.deleted, e.deleted + e.ndeleted);
    std::sort(del.begin(), del.end());
    del.erase(std::unique(del.begin(), del.end()), del.end());
    auto is_deleted = [&](uint32_t id) { return std::binary_search(del.begin(), del.end(), id); };

    // Build every next version first; install only if all could be built. A built segment
    // holds PQ references from the moment it exists, and drops them (through the reclaimer)
    // if it is discarded.
    std::vector<StageResult> out(parts.size());
    std::vector<std::shared_ptr<const ResidentSegment>> built(parts.size());
    Reclaimer* reclaimer = reclaimer_.get();
    for (size_t i = 0; i < parts.size(); ++i) {
      const VersionStage& vs = parts[i];
      out[i].partition = vs.partition;
      std::shared_ptr<const ResidentSegment> base;
      {
        std::lock_guard<std::mutex> l(seg_mu_);
        base = SegmentLocked(vs.partition, &vs.base);
      }
      if (!base)
        throw NotResidentError(StrFormat("partition %u is not resident at version %u", vs.partition, vs.base));
      const ListSegment& b = base->seg;
      auto in_base = [&](uint32_t list) { return std::binary_search(b.list_ids.begin(), b.list_ids.end(), list); };
      for (uint32_t list : removed[i])
        FUSION_CHECK(in_base(list), "list %u is not in partition %u's segment", list, vs.partition);
      for (uint32_t list : created[i])
        FUSION_CHECK(!in_base(list), "list %u is in partition %u's segment already", list, vs.partition);
      for (const auto& kv : adds[i])
        FUSION_CHECK(in_base(kv.first) || created_in.count(kv.first) != 0,
                     "list %u is not in partition %u's segment", kv.first, vs.partition);
      // The next version's lists: the base's without the removed ones, with the created ones.
      std::vector<uint32_t> next_lists;
      for (uint32_t list : b.list_ids)
        if (gone.count(list) == 0) next_lists.push_back(list);
      next_lists.insert(next_lists.end(), created[i].begin(), created[i].end());
      std::sort(next_lists.begin(), next_lists.end());
      for (uint32_t list : removed[i]) {
        uint32_t len = 0;
        b.Find(list, &len);
        out[i].removed += len;
      }
      auto rs = std::make_unique<ResidentSegment>();
      ListSegment& seg = rs->seg;
      seg.partition = vs.partition;
      seg.list_ids = next_lists;
      seg.offsets.assign(1, 0);
      // A kept posting keeps its holder; an added one is held here, or by the node it names.
      std::vector<Post> post;
      std::vector<uint16_t> holders;
      for (uint32_t list : next_lists) {
        post.clear();
        uint32_t base_len = 0;
        const uint32_t* bv = in_base(list) ? b.Find(list, &base_len) : nullptr;
        if (bv) {
          const size_t at = static_cast<size_t>(bv - b.ids.data());
          for (size_t j = at; j < at + base_len; ++j) {
            if (is_deleted(b.ids[j])) {
              ++out[i].removed;
              continue;
            }
            post.push_back({b.ids[j], b.locs[j], base->Holder(j)});
          }
        }
        const auto it = adds[i].find(list);
        if (it != adds[i].end()) {
          const size_t kept = post.size();
          for (const Post& x : it->second)
            if (!is_deleted(x.id)) post.push_back(x);
          std::stable_sort(post.begin(), post.end(), [](const Post& x, const Post& y) { return x.id < y.id; });
          post.erase(std::unique(post.begin(), post.end(), [](const Post& x, const Post& y) { return x.id == y.id; }),
                     post.end());
          out[i].added += post.size() - std::min(post.size(), kept);
        }
        FUSION_CHECK(post.size() <= max_list_len_,
                     "list %u would hold %zu postings, more than the %u a request may gather (--max-list-len)",
                     list, post.size(), max_list_len_);
        for (const Post& pl : post) {
          seg.ids.push_back(pl.id);
          seg.locs.push_back(pl.loc);
          holders.push_back(pl.holder);
        }
        seg.offsets.push_back(seg.ids.size());
        if (!bv || post.size() != base_len) out[i].lengths.emplace_back(list, static_cast<uint32_t>(post.size()));
      }
      out[i].changed = out[i].added + out[i].removed > 0 || !created[i].empty() || !removed[i].empty();
      if (!out[i].changed) {
        out[i].lengths.clear();
        continue;
      }
      rs->holders.reset(new std::atomic<uint16_t>[holders.size()]);
      for (size_t j = 0; j < holders.size(); ++j) rs->SetHolder(j, holders[j]);
      rs->version = vs.next;
      rs->stamp = seg_stamp_.fetch_add(1) + 1;
      // PQMissingError: this segment holds no reference yet; the ones built before drop theirs.
      TakeReferences(seg, DistinctVectors(seg, StrFormat("partition %u's version %u", vs.partition, vs.next)),
                     rs.get());
      built[i].reset(rs.release(), [reclaimer](const ResidentSegment* r) { reclaimer->Push(r); });
    }
    // Every version could be built: the lists the batch creates belong to their partitions now.
    for (const auto& kv : created_in) RegisterList(kv.first, parts[kv.second].partition);
    std::vector<std::shared_ptr<const ResidentSegment>> replaced;
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      for (size_t i = 0; i < parts.size(); ++i) {
        if (!built[i]) continue;
        auto& vs = segs_[parts[i].partition];
        const uint32_t v = parts[i].next;
        auto it = std::find_if(vs.begin(), vs.end(), [&](const auto& r) { return r->version >= v; });
        if (it != vs.end() && (*it)->version == v) {
          replaced.push_back(std::move(*it));
          *it = std::move(built[i]);
        } else {
          vs.insert(it, std::move(built[i]));
        }
      }
    }
    resident_version_.fetch_add(1);
    return out;
  }

  ListPostings GetList(uint32_t list, uint32_t version) const override {
    const uint32_t p = PartOf(list);
    std::shared_ptr<const ResidentSegment> s;
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      s = SegmentLocked(p, &version);
    }
    if (!s) throw NotResidentError(StrFormat("partition %u is not resident at version %u", p, version));
    uint32_t len = 0;
    const uint32_t* v = s->seg.Find(list, &len);
    if (!v) throw NotResidentError(StrFormat("list %u is not in partition %u at version %u", list, p, version));
    const size_t at = static_cast<size_t>(v - s->seg.ids.data());
    const uint16_t me = self_id_.load();
    ListPostings out;
    for (size_t j = at; j < at + len; ++j) {
      out.ids.push_back(s->seg.ids[j]);
      out.locs.push_back(s->seg.locs[j]);
      const uint16_t h = s->Holder(j);
      FUSION_CHECK(h != kSelfHolder || me != kNoHolder,
                   "list %u: this node holds vectors of it but does not know its own node ID (SetNodes)", list);
      out.holders.push_back(h == kSelfHolder ? me : h);
    }
    return out;
  }

  bool DropVersion(uint32_t p, uint32_t version) override {
    std::shared_ptr<const ResidentSegment> old;
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      FUSION_CHECK(p < segs_.size(), "partition %u out of range", p);
      auto& vs = segs_[p];
      auto it = std::find_if(vs.begin(), vs.end(), [&](const auto& r) { return r->version == version; });
      if (it != vs.end()) {
        old = std::move(*it);
        vs.erase(it);
      }
    }
    const bool was = old != nullptr;
    // Its references go now, unless a query still holds it; the codes of deleted vectors that
    // ForgetVectors marked go with them.
    old.reset();
    reclaimer_->Flush();
    resident_version_.fetch_add(1);
    return was;
  }

  size_t ForgetVectors(const uint32_t* ids, size_t n, bool deleted) override {
    reclaimer_->Flush();
    return store_->Forget(ids, n, deleted);
  }

  void SetNodes(uint16_t self, const std::vector<std::pair<uint16_t, std::string>>& peers) override {
    FUSION_CHECK(self != kSelfHolder, "node ID %u is reserved", self);
    if (self != kNoHolder) {
      uint16_t was = kNoHolder;
      FUSION_CHECK(self_id_.compare_exchange_strong(was, self) || was == self,
                   "this node is node %u already, not %u", was, self);
    }
    std::lock_guard<std::mutex> l(raw_mu_);
    for (const auto& kv : peers) {
      FUSION_CHECK(kv.first != kNoHolder && kv.first != kSelfHolder, "node ID %u is reserved", kv.first);
      book_[kv.first] = kv.second;
    }
  }

  void SetFetchExtra(uint32_t n, const std::vector<uint16_t>& from, uint32_t refill) override {
    if (n) OwnRawOnly("FetchExtra");
    FUSION_CHECK(n == 0 || refill == 0 || !from.empty(),
                 "FetchExtra with a refill needs the holders whose vectors are to come");
    std::unique_lock<std::mutex> l(extra_mu_);
    // The settings change between requests: the one in flight ends first -- a wait for room in
    // the cache gives up once extra_n_ is 0 -- since a request reads them once, and the worker
    // alone moves the cursors while it is busy.
    extra_n_.store(0, std::memory_order_relaxed);
    WakeExtraWait();
    extra_idle_cv_.wait(l, [&] { return !extra_busy_; });
    extra_from_ = from;
    std::sort(extra_from_.begin(), extra_from_.end());
    extra_cursors_.clear();
    extra_rr_ = 0;
    extra_done_.store(false, std::memory_order_relaxed);
    extra_refill_.store(n ? refill : 0, std::memory_order_relaxed);
    extra_n_.store(n, std::memory_order_relaxed);
    if (n) {
      extra_cv_.notify_one();  // with a refill, the worker starts on its own
      return;
    }
    // Off: what is queued goes, so that no extra vector moves once the reconfiguration that
    // asked for them has returned.
    fc_.extra_dropped.fetch_add(extra_queue_.size(), std::memory_order_relaxed);
    extra_queue_.clear();
  }

  // Wakes the extras' worker if it waits for room in the fetch cache (RoomForExtra): it does so
  // under cache_mu_, which is taken here first so that the wake-up is not lost.
  void WakeExtraWait() {
    { std::lock_guard<std::mutex> c(cache_mu_); }
    drain_cv_.notify_all();
  }

  // ---------------------------------------------------------------- PQ codes
  void PQMissingStream(const std::vector<std::vector<SegmentKey>>& groups,
                       const std::function<void(size_t, const uint32_t*, size_t)>& sink) override {
    std::vector<std::vector<std::shared_ptr<SegmentLoader>>> segs(groups.size());
    {
      std::lock_guard<std::mutex> l(recv_mu_);
      for (size_t g = 0; g < groups.size(); ++g)
        for (const SegmentKey& k : groups[g]) {
          auto it = received_.find(k);
          if (it == received_.end() || !it->second->complete())
            throw NotResidentError(
                StrFormat("partition %u's version %u has not been received whole", k.first, k.second));
          segs[g].push_back(it->second);
        }
    }
    Seen listed;  // for this group or an earlier one
    for (size_t g = 0; g < segs.size(); ++g)
      for (const auto& rec : segs[g]) ListMissing(rec->segment().ids, g, &listed, sink);
  }

  // Of the vectors a segment's postings name (ids), the codes not on this node and not listed
  // yet, to sink as group g (PQMissingStream); the ones here are protected for the staging.
  void ListMissing(const std::vector<uint32_t>& ids, size_t g, Seen* listed,
                   const std::function<void(size_t, const uint32_t*, size_t)>& sink) {
    const std::vector<uint32_t> distinct = DistinctIds(ids, "a segment to list the PQ codes of");
    std::vector<uint32_t> fresh = store_->Reserve(distinct.data(), distinct.size());
    fresh.erase(std::remove_if(fresh.begin(), fresh.end(), [&](uint32_t id) { return !listed->Add(id); }),
                fresh.end());
    if (!fresh.empty()) sink(g, fresh.data(), fresh.size());
  }

  void PQGet(const uint32_t* ids, size_t n, uint8_t* out) override { store_->Get(ids, n, out); }

  PQPutResult PQPut(const uint32_t* ids, size_t n, const uint8_t* codes) override {
    PQPutResult r;
    r.installed = store_->Put(ids, n, codes, PQOrigin::kReceived);
    r.skipped = n - r.installed;
    return r;
  }

  PQPutResult PQFromIndex(const std::vector<std::string>& segments) override {
    uint64_t n = 0;  // the vectors the index's file holds
    {
      std::lock_guard<std::mutex> l(gen_mu_);
      n = n_.load();
    }
    // A bit per code to read, so that the pass goes in the file's order without sorting them.
    // Inserted vectors (U14) are not in the file: their codes must be here already.
    Seen want, listed;
    uint64_t wanted = 0;
    for (const std::string& path : segments)
      ListMissing(LoadSegment(path).ids, 0, &listed, [&](size_t, const uint32_t* ids, size_t k) {
        for (size_t i = 0; i < k; ++i)
          if (ids[i] < n && want.Add(ids[i])) ++wanted;
      });
    PQPutResult r;
    if (wanted == 0) return r;  // all here (a snapshot's codes): the file is not even opened
    const std::shared_ptr<ReadOnlyFile> file = PQFile(n);
    const uint32_t m = store_->m();
    const uint64_t per_read = std::max<uint64_t>(opts_.pq_read_bytes / m, 1);
    std::vector<uint32_t> ids;
    std::vector<uint8_t> span, codes;
    for (uint64_t lo = 0; lo < n && wanted > 0; lo += per_read) {
      ids.clear();
      want.ForEach(lo, std::min(n, lo + per_read), [&](uint32_t id) { ids.push_back(id); });
      if (ids.empty()) continue;
      span.resize(static_cast<size_t>(ids.back() - ids.front() + 1) * m);
      file->ReadAt(span.data(), span.size(), kPQFileHeader + static_cast<uint64_t>(ids.front()) * m);
      codes.resize(ids.size() * m);
      for (size_t i = 0; i < ids.size(); ++i)
        std::memcpy(codes.data() + i * m, span.data() + static_cast<size_t>(ids[i] - ids.front()) * m, m);
      r.installed += store_->Put(ids.data(), ids.size(), codes.data(), PQOrigin::kIndex);
    }
    r.skipped = wanted - r.installed;
    return r;
  }

  size_t PQReleaseStaged() override {
    reclaimer_->Flush();  // settle pending reference drops first
    return store_->ReleaseStaged();
  }
  PQStats pq_stats() const override { return store_->Stats(); }

  // ------------------------------------------------------------- raw vectors
  void RawMissingStream(const std::vector<uint32_t>& partitions, const RawSink& sink) override {
    OwnRawOnly("RAW_MISSING");  // every raw vector would be missing, and stay so
    std::vector<std::shared_ptr<const ResidentSegment>> segs;
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      for (uint32_t p : partitions) {
        FUSION_CHECK(p < segs_.size(), "partition %u out of range", p);
        std::shared_ptr<const ResidentSegment> s = SegmentLocked(p, nullptr);
        if (!s) throw NotResidentError(StrFormat("partition %u is not resident", p));
        segs.push_back(std::move(s));
      }
    }
    // Each vector once, from the first posting, in the partitions' order, that records a holder.
    // A posting that says the vector is here: a query fetched it since the view was made.
    Seen done;                     // given out, or here
    std::vector<uint32_t> unheld;  // postings that record no holder
    std::vector<RawRef> chunk;
    const HeldView held = Held();
    for (const auto& s : segs) {
      for (size_t i = 0; i < s->seg.list_ids.size(); ++i)
        for (uint64_t j = s->seg.offsets[i]; j < s->seg.offsets[i + 1]; ++j) {
          const uint32_t loc = s->seg.locs[j];
          if (done.Has(loc) || held.Has(loc)) continue;
          const uint16_t h = s->Holder(j);
          if (h != kSelfHolder && !Fetchable(h)) {
            unheld.push_back(loc);
            continue;
          }
          done.Add(loc);
          if (h == kSelfHolder) continue;
          chunk.push_back({h, loc, s->seg.list_ids[i]});
          if (chunk.size() == kListChunk) {
            sink(chunk);
            chunk.clear();
          }
        }
    }
    if (!chunk.empty()) sink(chunk);
    size_t unknown = 0;
    uint32_t first = 0;
    for (uint32_t loc : unheld)
      if (done.Add(loc) && unknown++ == 0) first = loc;
    if (unknown)
      throw RawMissingError(StrFormat("%zu raw vectors are not on this node and no posting naming "
                                      "them records a holder (first: location %u)", unknown, first));
  }

  uint64_t RawHeldByStream(uint16_t holder, const RawSink& sink) override {
    OwnRawOnly("RAW_HELD_BY");  // no posting names a holder: a node that leaves holds nothing
    FUSION_CHECK(Fetchable(holder), "node ID %u is reserved", holder);
    // The node leaves: no fetch asks it through its bitmap from now on, and the ones that did
    // end before its drain does. The fetches its postings named need no wait here: the drain's
    // pulls of what this lists (RawPull) claim the vectors, and so wait for a query's fetch.
    {
      std::unique_lock<std::mutex> l(asked_mu_);
      {
        std::lock_guard<std::mutex> r(raw_mu_);
        holder_bits_.erase(holder);
      }
      asked_cv_.wait(l, [&] {
        const auto it = asked_.find(holder);
        return it == asked_.end() || it->second.chosen == 0;
      });
    }
    std::vector<std::shared_ptr<const ResidentSegment>> segs;
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      for (const auto& vs : segs_) segs.insert(segs.end(), vs.begin(), vs.end());
    }
    uint64_t repointed = 0;
    Seen listed;
    std::vector<RawRef> chunk;
    const HeldView held = Held();
    for (const auto& s : segs) {
      std::vector<size_t> named;
      for (size_t j = 0; j < s->seg.ids.size(); ++j)
        if (s->Holder(j) == holder) named.push_back(j);
      for (size_t j : named) {
        const uint32_t loc = s->seg.locs[j];
        if (held.Has(loc)) {
          s->SetHolder(j, kSelfHolder);  // the vector is here: the key's holder is this node
          ++repointed;
          continue;
        }
        if (!listed.Add(loc)) continue;
        const size_t li = static_cast<size_t>(
            std::upper_bound(s->seg.offsets.begin(), s->seg.offsets.end(), j) - s->seg.offsets.begin() - 1);
        chunk.push_back({holder, loc, s->seg.list_ids[li]});
        if (chunk.size() == kListChunk) {
          sink(chunk);
          chunk.clear();
        }
      }
    }
    if (!chunk.empty()) sink(chunk);
    return repointed;
  }

  std::vector<uint32_t> RawAbsent(const uint32_t* locs, size_t n) const override {
    std::vector<uint32_t> miss = raw_->Missing(locs, n);
    std::lock_guard<std::mutex> l(cache_mu_);
    // Present is looked at again: a vector the writer installed since the first look has left
    // the cache.
    miss.erase(std::remove_if(miss.begin(), miss.end(), [&](uint32_t loc) { return HeldLocked(loc); }),
               miss.end());
    return miss;
  }

  void RawGet(const uint32_t* locs, size_t n, uint8_t* out) override {
    const uint32_t vb = raw_->layout().vec_bytes;
    const uint64_t total = raw_->layout().locations();
    for (size_t i = 0; i < n; ++i)  // a peer's request: checked before the presence bits are read
      FUSION_CHECK(locs[i] < total, "raw-vector location %u out of range (%llu locations)", locs[i],
                   static_cast<unsigned long long>(total));
    std::vector<uint32_t> disk;
    std::vector<size_t> at;
    size_t from_cache = 0;
    {
      std::lock_guard<std::mutex> l(cache_mu_);
      for (size_t i = 0; i < n; ++i) {
        if (raw_->Present(locs[i])) {
          disk.push_back(locs[i]);
          at.push_back(i);
          continue;
        }
        const auto it = cache_.find(locs[i]);
        if (it == cache_.end())
          throw RawMissingError(StrFormat("raw vector at location %u is not on this node", locs[i]));
        std::memcpy(out + i * vb, it->second.data(), vb);
        ++from_cache;
      }
    }
    if (from_cache) raw_->CountServed(from_cache);
    if (disk.size() == n) {
      raw_->Get(locs, n, out);
      return;
    }
    std::vector<uint8_t> buf(disk.size() * vb);
    if (!disk.empty()) raw_->Get(disk.data(), disk.size(), buf.data());
    for (size_t j = 0; j < disk.size(); ++j) std::memcpy(out + at[j] * vb, buf.data() + j * vb, vb);
  }

  RawPutResult RawPut(const uint32_t* locs, size_t n, const uint8_t* vecs) override {
    OwnRawOnly("RAW_PUT");
    RawPutResult r;
    r.installed = raw_->Put(locs, n, vecs, RawOrigin::kStreamed);
    r.skipped = n - r.installed;
    return r;
  }

  // Inserted vectors (U14) go where fetched ones go -- the cache, served from memory until the
  // writer installs them -- but into their own queue, which the writer takes last.
  RawPutResult RawAdd(const uint32_t* locs, size_t n, const uint8_t* vecs) override {
    OwnRawOnly("RAW_ADD");
    const uint32_t vb = raw_->layout().vec_bytes;
    const uint64_t space = raw_->layout().locations();
    for (size_t i = 0; i < n; ++i)
      FUSION_CHECK(locs[i] < space, "location %u is outside the page file's %llu locations", locs[i],
                   static_cast<unsigned long long>(space));
    FUSION_CHECK(n * vb <= opts_.update_buffer_bytes,
                 "%zu inserted vectors do not fit in the update buffer (%llu bytes)", n,
                 static_cast<unsigned long long>(opts_.update_buffer_bytes));
    std::vector<uint32_t> fresh;
    Timer t;
    {
      std::unique_lock<std::mutex> l(cache_mu_);
      room_cv_.wait(l, [&] {
        return stop_writer_ || (added_queued_ + n) * vb <= opts_.update_buffer_bytes;
      });
      for (size_t i = 0; i < n; ++i) {
        if (HeldLocked(locs[i])) continue;
        cache_.emplace(locs[i], std::vector<uint8_t>(vecs + i * vb, vecs + (i + 1) * vb));
        fresh.push_back(locs[i]);
      }
      if (!fresh.empty()) {
        added_queued_ += fresh.size();
        update_queue_.push_back(fresh);
      }
    }
    fc_.added_wait_us.fetch_add(static_cast<uint64_t>(t.Us()), std::memory_order_relaxed);
    fc_.added.fetch_add(fresh.size(), std::memory_order_relaxed);
    if (!fresh.empty()) writer_cv_.notify_one();
    RawPutResult r;
    r.installed = fresh.size();
    r.skipped = n - r.installed;
    return r;
  }

  void PauseUpdateWrites(bool paused) override {
    {
      std::lock_guard<std::mutex> l(cache_mu_);
      update_paused_ = paused;
    }
    writer_cv_.notify_all();
  }

  // The build's rule (AssignVectors in src/assignment.cpp) for one vector at a time. The build
  // searched with setEf(max(ef, candidates)) and searchKnn(x, candidates); the graph here keeps
  // ef 1 (see NavigateImpl), so asking for max(ef, candidates) and keeping the best candidates
  // runs the same search.
  void Assign(const void* vecs, uint32_t n, uint32_t* lists, uint8_t* codes) override {
    const GraphRef g = Graph(kNewestGraph);
    const AssignParams ap = AssignNow();
    FUSION_CHECK(!ap.rng, "the index was built with RNG pruning, which Assign does not reproduce");
    const uint32_t r = ap.replicas;
    const float closure = (1.f + ap.closure_eps) * (1.f + ap.closure_eps);
    const uint32_t width = std::max(ap.ef, ap.candidates);
    const T* x = static_cast<const T*>(vecs);
    std::vector<std::pair<float, uint32_t>> cand;
    for (uint32_t i = 0; i < n; ++i) {
      const T* v = x + static_cast<size_t>(i) * dim_;
      auto res = g.Search(v, width);
      while (res.size() > ap.candidates) res.pop();
      cand.clear();
      while (!res.empty()) {
        cand.emplace_back(res.top().first, static_cast<uint32_t>(res.top().second));
        res.pop();
      }
      std::reverse(cand.begin(), cand.end());  // ascending distance
      uint32_t* out = lists + static_cast<size_t>(i) * r;
      std::fill(out, out + r, kInvalidId);
      if (!cand.empty()) {
        uint32_t cnt = 0;
        const float d1 = cand[0].first;
        out[cnt++] = cand[0].second;
        for (size_t j = 1; j < cand.size() && cnt < r; ++j) {
          if (cand[j].first > closure * d1) break;  // Eq. 2 closure rule (candidates are sorted)
          out[cnt++] = cand[j].second;
        }
      }
      codebook_->Encode(v, codes + static_cast<size_t>(i) * codebook_->m());
    }
  }

  uint32_t assign_replicas() const override { return AssignNow().replicas; }
  uint32_t pq_m() const override { return codebook_->m(); }
  uint64_t id_capacity() const override { return ids_; }

  // Fetched as RERANK fetches (from the postings' holders, the same peer requests), but written
  // straight to the SSD as a stream's batch: nothing waits for these vectors in memory, and a
  // copy of a whole partition must not pass through the fetch cache and its writer.
  RawPutResult RawPull(const uint32_t* locs, const uint32_t* lists, size_t n) override {
    OwnRawOnly("RAW_PULL");
    const std::vector<uint32_t> absent = RawAbsent(locs, n);
    std::vector<std::pair<Posting, uint16_t>> want;  // the postings to pull through, and holders
    std::map<uint32_t, std::shared_ptr<const ResidentSegment>> segs;  // by partition: the newest
    for (size_t i = 0; i < n; ++i) {
      if (!std::binary_search(absent.begin(), absent.end(), locs[i])) continue;
      const uint32_t p = PartOf(lists[i]);
      auto it = segs.find(p);
      if (it == segs.end()) {
        std::lock_guard<std::mutex> l(seg_mu_);
        it = segs.emplace(p, SegmentLocked(p, nullptr)).first;
      }
      if (!it->second) throw NotResidentError(StrFormat("partition %u is not resident", p));
      const size_t j = it->second->Find(lists[i], locs[i]);
      FUSION_CHECK(j != SIZE_MAX, "list %u does not name location %u here", lists[i], locs[i]);
      const uint16_t h = it->second->Holder(j);
      if (h != kSelfHolder) want.push_back({{it->second, j}, h});  // here: a query fetched it meanwhile
    }
    // A vector a query is fetching comes with that fetch, and a query that misses one of these
    // meanwhile waits for this pull: neither comes twice. A query waits at most for one request,
    // which the agents keep to about RawBatchBytes. The claims are taken a holder at a time, just
    // before its request: one that fails leaves the vectors of the others to the queries.
    std::map<uint16_t, std::vector<Posting>> by;  // by holder
    for (const auto& [q, h] : want) by[h].push_back(q);
    RawPutResult r;
    std::vector<uint8_t> buf;
    auto pull = [&](uint16_t holder, const std::vector<Posting>& ps) {
      std::vector<uint32_t> ls;
      for (const Posting& q : ps) ls.push_back(q.seg->seg.locs[q.j]);
      std::sort(ls.begin(), ls.end());
      ls.erase(std::unique(ls.begin(), ls.end()), ls.end());
      FetchFrom(holder, ls, &buf, FetchKind::kPull);
      r.installed += raw_->Put(ls.data(), ls.size(), buf.data(), RawOrigin::kStreamed);
      for (const Posting& q : ps) q.seg->SetHolder(q.j, kSelfHolder);
      return ls;
    };
    std::vector<std::pair<Posting, std::shared_ptr<InFlight>>> waits;
    for (const auto& [holder, ps] : by) {
      Claims claims(this);
      std::vector<Posting> mine;
      {
        std::lock_guard<std::mutex> l(cache_mu_);
        for (const Posting& q : ps) {
          if (claims.Has(q.seg->seg.locs[q.j])) {  // another posting of a vector claimed here
            mine.push_back(q);
            continue;
          }
          std::shared_ptr<InFlight> f;
          switch (claims.TakeLocked(q.seg->seg.locs[q.j], &f)) {
            case Claim::kHere:
              q.seg->SetHolder(q.j, kSelfHolder);
              break;
            case Claim::kWait:
              waits.emplace_back(q, std::move(f));
              break;
            case Claim::kMine:
              mine.push_back(q);
              break;
          }
        }
      }
      if (!mine.empty()) claims.Settle(pull(holder, mine), true);
    }
    if (waits.empty()) {
      r.skipped = n - r.installed;
      return r;
    }
    fc_.coalesced.fetch_add(waits.size(), std::memory_order_relaxed);
    std::vector<std::shared_ptr<InFlight>> fs;
    for (const auto& w : waits) fs.push_back(w.second);
    WaitFetches(fs);
    // A query's fetch that failed leaves its vector to this pull, from the holder this posting
    // records.
    std::map<uint16_t, std::vector<Posting>> again;
    for (const auto& [q, f] : waits) {
      if (f->ok) {
        q.seg->SetHolder(q.j, kSelfHolder);
      } else if (!Held(q.seg->seg.locs[q.j])) {
        again[q.seg->Holder(q.j)].push_back(q);
      }
    }
    for (const auto& [holder, ps] : again) pull(holder, ps);
    r.skipped = n - r.installed;
    return r;
  }

  // Without settle, a snapshot that waits for nothing: INFO is polled for metrics while the
  // writer may be busy. With settle, first waits for the writer to install what was fetched
  // before the call, so that (with no query fetching) every fetched vector counts as present.
  RawStats raw_stats(bool settle) const override {
    if (settle) DrainWrites();
    RawStats st = raw_->Stats();
    // A node of the Remote baseline leaves every named vector where it is, in the remote tier:
    // nothing is pending.
    if (!raw_remote()) CountCachedAndPending(&st);
    return st;
  }

  FetchStats fetch_stats() const override {
    FetchStats f;
    f.cache_bound = opts_.fetch_cache_bytes;
    {
      std::lock_guard<std::mutex> l(cache_mu_);
      f.cached = cache_.size();
      f.queued = queued_;
      f.queued_peak = queued_peak_;
      f.write_batches = written_batches_;
      f.added_queued = added_queued_;
    }
    f.present = raw_->Stats().present;
    auto get = [](const std::atomic<uint64_t>& a) { return a.load(std::memory_order_relaxed); };
    f.fetched = get(fc_.fetched);
    f.fetch_calls = get(fc_.fetch_calls);
    f.coalesced = get(fc_.coalesced);
    f.fetch_us = get(fc_.fetch_us);
    f.rerouted = get(fc_.rerouted);
    {
      std::lock_guard<std::mutex> l(raw_mu_);
      f.holder_bitmaps = holder_bits_.size();
    }
    f.load_polls = get(fc_.load_polls);
    f.load_calls = get(fc_.load_calls);
    f.written = get(fc_.written);
    f.write_us = get(fc_.write_us);
    f.sync_installed = get(fc_.sync_installed);
    f.sync_us = get(fc_.sync_us);
    f.drain_calls = get(fc_.drain_calls);
    f.drain_waiting = get(fc_.drain_waiting);
    f.drain_us = get(fc_.drain_us);
    f.rerank_disk = get(fc_.rerank_disk);
    f.rerank_mem = get(fc_.rerank_mem);
    f.pending_recounts = get(fc_.pending_recounts);
    f.pending_us = get(fc_.pending_us);
    f.added = get(fc_.added);
    f.added_written = get(fc_.added_written);
    f.added_wait_us = get(fc_.added_wait_us);
    f.extra = extra_n_.load(std::memory_order_relaxed);
    f.extra_queued = get(fc_.extra_queued);
    f.extra_dropped = get(fc_.extra_dropped);
    f.extra_requests = get(fc_.extra_requests);
    f.extra_failed = get(fc_.extra_failed);
    f.extra_fetched = get(fc_.extra_fetched);
    f.extra_us = get(fc_.extra_us);
    f.extra_refill = extra_refill_.load(std::memory_order_relaxed);
    f.extra_refills = get(fc_.extra_refills);
    f.extra_wait_us = get(fc_.extra_wait_us);
    f.extra_done = f.extra_refill && extra_done_.load(std::memory_order_relaxed) ? 1 : 0;
    std::lock_guard<std::mutex> l(from_mu_);
    for (const auto& kv : from_) f.from.push_back(kv.second);
    return f;
  }

  ReadBudgetStats read_budget_stats() const override {
    return budget_ ? budget_->Stats() : ReadBudgetStats{};
  }

  RawCacheStats raw_cache_stats() const override { return raw_->cache() ? raw_->cache()->Stats() : RawCacheStats{}; }

  void SetRawFetcher(RawFetcher fetcher) override {
    std::lock_guard<std::mutex> l(raw_mu_);
    fetcher_ = std::move(fetcher);
  }

  void SetRemoteFetcher(RemoteFetcher fetcher) override {
    std::lock_guard<std::mutex> l(raw_mu_);
    remote_fetcher_ = std::move(fetcher);
  }

  bool raw_remote() const override { return !opts_.raw_remote.empty(); }

  RemoteStats remote_stats() const override {
    RemoteStats r;
    auto get = [](const std::atomic<uint64_t>& a) { return a.load(std::memory_order_relaxed); };
    r.nodes = opts_.raw_remote.size();
    r.calls = get(rc_.calls);
    r.vectors = get(rc_.vectors);
    r.requests = get(rc_.requests);
    r.us = get(rc_.us);
    r.failed = get(rc_.failed);
    return r;
  }

  void SetBitmapFetcher(BitmapFetcher fetcher) override {
    std::lock_guard<std::mutex> l(raw_mu_);
    bitmap_fetcher_ = std::move(fetcher);
  }

  void SetLoadFetcher(LoadFetcher fetcher) override {
    std::lock_guard<std::mutex> l(load_call_mu_);  // waits for a poll in progress: the server goes next
    load_fetcher_ = std::move(fetcher);
  }

  uint64_t LoadHolderBitmaps(const std::vector<uint16_t>& nodes, bool by_load) override {
    std::vector<std::pair<uint16_t, std::string>> where;
    BitmapFetcher fetch;
    {
      std::lock_guard<std::mutex> l(raw_mu_);
      for (uint16_t id : nodes) {
        FUSION_CHECK(Fetchable(id) && id != self_id_.load(), "node %u cannot hold vectors for this node", id);
        const auto it = book_.find(id);
        FUSION_CHECK(it != book_.end(), "node %u's address is not known here (SetNodes)", id);
        where.emplace_back(id, it->second);
      }
      fetch = bitmap_fetcher_;
    }
    FUSION_CHECK(where.empty() || fetch, "this node has no way to read other nodes' bitmaps");
    const size_t words = (raw_->layout().locations() + 63) / 64;
    // From every holder at once, a thread each (PeerPool gives each call a connection of its own):
    // the staging replies only after them, and the flip waits for the last destination. One after
    // another, Amazon 300M's four 37.5 MB bitmaps took 1.2-1.4 s of each new node's staging
    // (2026-11-22). A failed read throws from its get(); the futures' destructors wait for the rest.
    std::vector<std::future<std::vector<uint64_t>>> reads;
    reads.reserve(where.size());
    for (const auto& [id, addr] : where)
      reads.push_back(std::async(std::launch::async, [fetch, addr = addr] { return fetch(addr); }));
    std::vector<std::pair<uint16_t, std::shared_ptr<const std::vector<uint64_t>>>> got;
    uint64_t bytes = 0;
    for (size_t i = 0; i < where.size(); ++i) {
      auto bits = std::make_shared<const std::vector<uint64_t>>(reads[i].get());
      FUSION_CHECK(bits->size() == words, "node %u's bitmap has %zu words, this index's locations %zu",
                   where[i].first, bits->size(), words);
      bytes += bits->size() * sizeof(uint64_t);
      got.emplace_back(where[i].first, std::move(bits));
    }
    {
      std::lock_guard<std::mutex> l(raw_mu_);
      for (auto& [id, bits] : got) holder_bits_[id] = std::move(bits);
    }
    by_load_.store(by_load);
    if (by_load) {
      std::lock_guard<std::mutex> l(load_mu_);
      if (!load_poller_.joinable() && !stop_poller_) load_poller_ = std::thread([this] { PollLoads(); });
    }
    return bytes;
  }

  // --------------------------------------------------------------- primitives
  uint32_t Navigate(const void* query, uint32_t nprobe, uint32_t ef, uint32_t* lists, uint32_t graph) override {
    return NavigateImpl(static_cast<const T*>(query), nprobe, ef, graph, lists);
  }

  uint32_t Filter(int wi, const void* query, const uint32_t* lists, const uint32_t* versions,
                  uint32_t nlists, uint32_t topn, uint32_t* ids, float* dists,
                  FilterStats* st) override {
    FUSION_CHECK(topn >= 1 && topn <= opts_.max_rerank, "topn %u outside [1, %u]", topn,
                 opts_.max_rerank);
    Worker& w = *workers_.at(static_cast<size_t>(wi));
    FilterWorker* fw = filter_->worker(wi);
    ToFloat(static_cast<const T*>(query), w.qf.data(), dim_);
    fw->BeginQuery(w.qf.data());
    PinScope pins{w};
    const uint32_t nc =
        Gather(w, lists, versions, nlists, fw->candidate_buffer(), fw->slot_buffer());
    *st = FilterStats();
    st->lists = nlists;
    st->gathered = nc;
    const uint32_t nt = fw->Filter(nc, topn, &st->unique);
    std::memcpy(ids, fw->result_ids(), nt * sizeof(uint32_t));
    std::memcpy(dists, fw->result_dists(), nt * sizeof(float));
    return nt;
  }

  uint32_t FetchForRerank(const uint32_t* ids, uint32_t n, const uint32_t* lists, const uint32_t* versions,
                          uint32_t nlists, double* fetch_us) override {
    if (raw_remote()) {  // nothing is fetched: ReadRemote reads what a re-ranking needs
      if (fetch_us) *fetch_us = 0;
      return 0;
    }
    std::vector<uint32_t> locs(n);
    LocateCandidates(ids, n, nlists, locs.data());
    Timer t;
    const size_t fetched = n ? EnsureRawInLists(locs.data(), n, lists, versions, nlists) : 0;
    if (fetch_us) *fetch_us = t.Us();
    return static_cast<uint32_t>(fetched);
  }

  uint32_t Rerank(int wi, const void* query, const uint32_t* ids, uint32_t n, uint32_t k,
                  const uint32_t* lists, const uint32_t* versions, uint32_t nlists,
                  uint32_t* out_ids, float* out_dists, RerankStats* st) override {
    FUSION_CHECK(k >= 1, "k must be >= 1");
    if (raw_remote()) {
      FUSION_CHECK(nlists <= opts_.max_nprobe, "%u lists exceed max_nprobe %u", nlists, opts_.max_nprobe);
      *st = RerankStats();
      std::unique_ptr<uint8_t[]> vecs(new uint8_t[static_cast<size_t>(n) * geom_.vec_bytes]);
      ReadRemote(ids, n, vecs.get(), st);
      return RerankVectors(wi, query, ids, vecs.get(), n, k, out_ids, out_dists, st);
    }
    Worker& w = *workers_.at(static_cast<size_t>(wi));
    RerankParams rp;
    rp.k = k;
    rp.heuristic = false;  // fixed n: every given candidate is re-ranked
    rp.batch = std::max<uint32_t>(std::min<uint32_t>(n, opts_.io_depth), 1);
    *st = RerankStats();
    uint32_t* locs = w.locs.data();
    LocateCandidates(ids, n, nlists, locs);
    if (n == 0) return 0;
    Timer t;
    st->fetched = static_cast<uint32_t>(EnsureRawInLists(locs, n, lists, versions, nlists));
    st->fetch_us = t.Us();
    // Candidates whose vector is on the SSD are re-ranked from it; the others were fetched and
    // are re-ranked from memory, before (or while) the writer installs them. Fixed n and the
    // (distance, ID) order make the merged top-k the one a single pass would keep.
    const T* q = static_cast<const T*>(query);
    const uint32_t vb = raw_->layout().vec_bytes;
    w.disk_ids.clear();
    w.disk_locs.clear();
    w.mem_ids.clear();
    w.mem_vecs.clear();
    {
      std::lock_guard<std::mutex> l(cache_mu_);
      for (uint32_t i = 0; i < n; ++i) {
        if (raw_->Present(locs[i])) {
          w.disk_ids.push_back(ids[i]);
          w.disk_locs.push_back(locs[i]);
          continue;
        }
        const auto it = cache_.find(locs[i]);
        if (it == cache_.end())
          throw RawMissingError(StrFormat("raw vector %u (location %u) is neither here nor fetched", ids[i], locs[i]));
        w.mem_ids.push_back(ids[i]);
        w.mem_vecs.insert(w.mem_vecs.end(), it->second.begin(), it->second.end());
      }
    }
    const uint32_t nd = static_cast<uint32_t>(w.disk_ids.size());
    fc_.rerank_disk.fetch_add(nd, std::memory_order_relaxed);
    fc_.rerank_mem.fetch_add(w.mem_ids.size(), std::memory_order_relaxed);
    const uint32_t cnt = nd == 0 ? 0 : HeuristicRerank<T>(q, dim_, w.disk_ids.data(), w.disk_locs.data(), nd,
                                                          raw_->layout(), w.reader.get(), w.scratch.get(), rp,
                                                          out_ids, out_dists, st);
    if (w.mem_ids.empty()) return cnt;
    w.merged.clear();
    for (uint32_t i = 0; i < cnt; ++i) w.merged.emplace_back(out_dists[i], out_ids[i]);
    for (size_t i = 0; i < w.mem_ids.size(); ++i)
      w.merged.emplace_back(L2Sqr(q, reinterpret_cast<const T*>(w.mem_vecs.data() + i * vb), dim_), w.mem_ids[i]);
    st->reranked += static_cast<uint32_t>(w.mem_ids.size());
    const size_t keep = std::min<size_t>(k, w.merged.size());
    std::partial_sort(w.merged.begin(), w.merged.begin() + keep, w.merged.end());
    for (size_t i = 0; i < keep; ++i) {
      out_dists[i] = w.merged[i].first;
      out_ids[i] = w.merged[i].second;
    }
    return static_cast<uint32_t>(keep);
  }

  void ReadRemote(const uint32_t* ids, uint32_t n, uint8_t* vecs, RerankStats* st) override {
    if (!raw_remote()) throw std::invalid_argument("ReadRemote: this node reads its own raw store (no --raw-remote)");
    std::vector<uint32_t> locs(n);
    LocateCandidates(ids, n, 0, locs.data());
    ReadVectors(locs.data(), n, vecs, st);
  }

  uint32_t RerankVectors(int wi, const void* query, const uint32_t* ids, const uint8_t* vecs, uint32_t n, uint32_t k,
                         uint32_t* out_ids, float* out_dists, RerankStats* st) override {
    FUSION_CHECK(k >= 1, "k must be >= 1");
    FUSION_CHECK(n <= opts_.max_rerank, "rerank input %u exceeds max_rerank %u", n, opts_.max_rerank);
    Worker& w = *workers_.at(static_cast<size_t>(wi));
    const T* q = static_cast<const T*>(query);
    const uint32_t vb = geom_.vec_bytes;
    Timer t;
    // The k smallest (distance, ID) pairs, in order: what HeuristicRerank keeps with a fixed n, its
    // distances computed the same way, so the answer is the one a node holding the vectors gives.
    w.merged.clear();
    for (uint32_t i = 0; i < n; ++i)
      w.merged.emplace_back(L2Sqr(q, reinterpret_cast<const T*>(vecs + static_cast<size_t>(i) * vb), dim_), ids[i]);
    const size_t keep = std::min<size_t>(k, w.merged.size());
    std::partial_sort(w.merged.begin(), w.merged.begin() + keep, w.merged.end());
    for (size_t i = 0; i < keep; ++i) {
      out_dists[i] = w.merged[i].first;
      out_ids[i] = w.merged[i].second;
    }
    st->reranked += n;
    st->compute_us += t.Us();
    return static_cast<uint32_t>(keep);
  }

  uint32_t SearchLocal(int wi, const void* query, const SearchParams& p, uint32_t* ids,
                       float* dists, QueryStats* st) override {
    FUSION_CHECK(p.nprobe >= 1 && p.nprobe <= opts_.max_nprobe, "nprobe %u outside [1, %u]",
                 p.nprobe, opts_.max_nprobe);
    FUSION_CHECK(p.rerank >= 1 && p.rerank <= opts_.max_rerank, "rerank %u outside [1, %u]",
                 p.rerank, opts_.max_rerank);
    // The early stop reads a mini-batch's pages at a time; a node of the Remote baseline reads all
    // of a re-ranking's at once.
    if (raw_remote() && p.rr.heuristic)
      throw std::invalid_argument("a node on the remote raw-vector tier re-ranks every candidate: no heuristic");
    Timer total;
    Worker& w = *workers_.at(static_cast<size_t>(wi));
    FilterWorker* fw = filter_->worker(wi);
    const T* q = static_cast<const T*>(query);
    ToFloat(q, w.qf.data(), dim_);
    fw->BeginQuery(w.qf.data());

    Timer t;
    w.lists.resize(p.nprobe);
    const uint32_t nl = NavigateImpl(q, p.nprobe, p.graph_ef, kNewestGraph, w.lists.data());
    st->graph_us = t.Us();
    st->lists = nl;

    uint32_t nt = 0;
    {
      PinScope pins{w};  // the codes being scored cannot be freed meanwhile
      t.Reset();
      const uint32_t nc =
          Gather(w, w.lists.data(), nullptr, nl, fw->candidate_buffer(), fw->slot_buffer());
      st->candidates = nc;
      st->gather_us = t.Us();

      t.Reset();
      uint32_t n_unique = 0;
      nt = fw->Filter(nc, p.rerank, &n_unique);
      st->unique = n_unique;
      st->topn = nt;
      st->filter_us = t.Us();
      // Still pinned: the candidates' codes, and with them their locations, are held.
      FUSION_CHECK(store_->Locate(fw->result_ids(), nt, w.locs.data()) == 0,
                   "a filtered candidate has no known raw-vector location");
    }

    t.Reset();
    RerankParams rp = p.rr;
    rp.k = p.k;
    st->rerank = RerankStats();
    if (raw_remote()) {  // the Remote baseline: every candidate's vector from the tier, no early stop
      std::unique_ptr<uint8_t[]> vecs(new uint8_t[static_cast<size_t>(nt) * geom_.vec_bytes]);
      ReadVectors(w.locs.data(), nt, vecs.get(), &st->rerank);
      const uint32_t cnt = RerankVectors(wi, query, fw->result_ids(), vecs.get(), nt, p.k, ids, dists, &st->rerank);
      st->rerank_us = t.Us();
      st->total_us = total.Us();
      return cnt;
    }
    st->rerank.fetched =
        static_cast<uint32_t>(EnsureRawInLists(w.locs.data(), nt, w.lists.data(), nullptr, nl));
    // Re-ranked from the SSD below (heuristic order): a candidate fetched by this query or an
    // earlier one may still be in memory only.
    for (uint32_t i = 0; i < nt; ++i)
      if (!raw_->Present(w.locs[i])) {
        DrainWrites();
        break;
      }
    const uint32_t cnt = HeuristicRerank<T>(q, dim_, fw->result_ids(), w.locs.data(), nt,
                                            raw_->layout(), w.reader.get(), w.scratch.get(), rp,
                                            ids, dists, &st->rerank);
    st->rerank_us = t.Us();
    st->total_us = total.Us();
    return cnt;
  }

  DType dtype() const override { return DTypeOf<T>(); }
  uint32_t dim() const override { return dim_; }
  uint64_t size() const override { return n_; }
  uint32_t num_lists() const override { return Man()->num_lists; }
  uint32_t num_partitions() const override { return Man()->num_partitions; }
  uint32_t generation() const override { return generation_.load(); }
  int num_workers() const override { return static_cast<int>(workers_.size()); }
  const NodeOptions& options() const override { return opts_; }
  const char* filter_name() const override { return filter_->name(); }
  const std::string& payload() const override { return payload_; }
  uint32_t vec_bytes() const override { return geom_.vec_bytes; }

  std::string Describe() const override {
    const double mb = 1e6;
    uint64_t seg_bytes = 0;
    size_t resident = 0;
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      for (const auto& vs : segs_) {
        if (vs.empty()) continue;
        ++resident;
        for (const auto& s : vs) seg_bytes += s->seg.bytes();
      }
    }
    const PQStats pq = store_->Stats();
    const auto man = Man();
    std::string s;
    s += StrFormat("  vectors          : %llu x %u (%s)\n", (unsigned long long)n_.load(), dim_,
                   DTypeName(DTypeOf<T>()));
    s += StrFormat("  partitions       : %zu of %u resident, %.1f MB of posting lists "
                   "(%u lists in total, payload %s, generation %u)\n",
                   resident, man->num_partitions, seg_bytes / mb, man->num_lists,
                   man->payload.c_str(), generation_.load());
    s += StrFormat("  navigation graph : %s\n", has_graph() ? "loaded" : "not loaded");
    s += StrFormat("  %s tier          : PQ codes of %llu vectors (%.1f MB; %llu live, %llu cached), "
                   "one per vector, budget %llu codes (%.1f MB)%s\n",
                   std::strcmp(filter_->name(), "gpu") == 0 ? "GPU " : "host",
                   (unsigned long long)pq.resident, pq.resident * pq.m / mb,
                   (unsigned long long)pq.live, (unsigned long long)pq.cached,
                   (unsigned long long)pq.capacity, filter_->code_bytes() / mb,
                   store_->codes() ? "" : ", no copy in host memory");
    const RawStats raw = raw_stats(false);
    if (raw_remote()) {
      std::string nodes;
      for (const auto& a : opts_.raw_remote) nodes += (nodes.empty() ? "" : ", ") + a;
      s += StrFormat("  SSD tier         : none here: every raw vector is read from the remote tier of %zu "
                     "nodes (%s), by its location in the '%s' page file, and none is kept\n",
                     opts_.raw_remote.size(), nodes.c_str(), layout_name_.c_str());
    } else {
      s += StrFormat("  SSD tier         : raw vectors of %llu of %llu locations (%.1f MB, %llu pending), "
                     "a sparse copy of the '%s' page file in %s (%s I/O)\n",
                     (unsigned long long)raw.present, (unsigned long long)raw.locations,
                     raw.present * raw.vec_bytes / mb, (unsigned long long)raw.pending,
                     layout_name_.c_str(), raw_->path().c_str(),
                     raw_->pages().direct() ? "direct" : "buffered");
    }
    if (opts_.read_iops || opts_.peer_reads_first || opts_.own_reads_first)
      s += StrFormat("  device reads     : %s%s\n",
                     opts_.read_iops ? StrFormat("%llu a second", (unsigned long long)opts_.read_iops).c_str()
                                     : "no limit",
                     opts_.peer_reads_first  ? StrFormat(", peers' first, %u at the device at once", opts_.io_depth).c_str()
                     : opts_.own_reads_first ? StrFormat(", own first, %u at the device at once", opts_.io_depth).c_str()
                                             : "");
    s += StrFormat("  fetch cache      : at most %.1f MB of fetched raw vectors waiting for the writer\n",
                   opts_.fetch_cache_bytes / mb);
    s += StrFormat("  workers          : %d, max candidates/request %u (%s)\n", num_workers(), max_candidates_,
                   opts_.max_candidates ? "the lists' longest, --max-candidates" : "max_nprobe lists of max_list_len");
    return s;
  }

 private:
  struct Worker {
    std::unique_ptr<PageReader> reader;
    std::unique_ptr<RerankScratch> scratch;
    std::vector<float> qf;
    std::vector<uint32_t> lists;
    std::vector<uint32_t> locs;  // raw-vector locations of the candidates being re-ranked
    std::vector<std::shared_ptr<const ResidentSegment>> held;  // pinned by Gather
    // Re-ranking split between the SSD and the fetch cache (see Rerank).
    std::vector<uint32_t> disk_ids, disk_locs, mem_ids;
    std::vector<uint8_t> mem_vecs;
    std::vector<std::pair<float, uint32_t>> merged;
  };

  // Unpins the segments a request gathered from when it finishes, normally or not.
  struct PinScope {
    Worker& w;
    ~PinScope() { w.held.clear(); }
  };

  // What a node of the Remote baseline refuses: anything that would bring it raw vectors, or
  // that needs postings to name their holders.
  void OwnRawOnly(const char* what) const {
    if (raw_remote())
      throw std::invalid_argument(StrFormat("%s: this node reads every raw vector from the remote tier (Remote "
                                            "baseline) and holds none",
                                            what));
  }

  // ReadRemote's reads: the raw vectors at locs into vecs, each from the node of the remote tier
  // that holds its page (fusion/raw_remote.h) -- one request per node, its locations ascending, so
  // that the node reads its pages in order, all at once -- and none kept.
  void ReadVectors(const uint32_t* locs, uint32_t n, uint8_t* vecs, RerankStats* st) {
    const RawLayout& L = raw_->layout();
    const size_t vb = L.vec_bytes;
    const uint32_t nodes = static_cast<uint32_t>(opts_.raw_remote.size());
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return locs[a] < locs[b]; });
    std::vector<std::vector<uint32_t>> want(nodes), where(nodes);  // by node: locations, and their candidates
    for (uint32_t i : order) {
      const uint32_t node = RemoteNode(L.page(locs[i]), nodes);
      want[node].push_back(locs[i]);
      where[node].push_back(i);
    }
    std::vector<std::unique_ptr<uint8_t[]>> got(nodes);
    std::vector<RemoteRequest> reqs;
    for (uint32_t s = 0; s < nodes; ++s) {
      if (want[s].empty()) continue;
      got[s].reset(new uint8_t[want[s].size() * vb]);
      reqs.push_back({&opts_.raw_remote[s], want[s].data(), want[s].size(), got[s].get()});
    }
    Timer t;
    if (!reqs.empty()) {
      RemoteFetcher fetch;
      {
        std::lock_guard<std::mutex> l(raw_mu_);
        fetch = remote_fetcher_;
      }
      try {
        if (!fetch) throw std::runtime_error("this node has no remote fetcher");
        fetch(reqs);
      } catch (const std::exception& e) {
        rc_.failed.fetch_add(1, std::memory_order_relaxed);
        throw RawMissingError(StrFormat("reading %u raw vectors from the remote raw-vector tier: %s", n, e.what()));
      }
    }
    const double us = t.Us();
    rc_.calls.fetch_add(1, std::memory_order_relaxed);  // a call that failed counts in failed alone
    rc_.vectors.fetch_add(n, std::memory_order_relaxed);
    rc_.requests.fetch_add(reqs.size(), std::memory_order_relaxed);
    rc_.us.fetch_add(static_cast<uint64_t>(us), std::memory_order_relaxed);
    for (uint32_t s = 0; s < nodes; ++s)
      for (size_t j = 0; j < want[s].size(); ++j)
        std::memcpy(vecs + static_cast<size_t>(where[s][j]) * vb, got[s].get() + j * vb, vb);
    st->io_us += us;
  }

  // The distinct vectors a segment's postings name, ascending, each with its raw-vector location
  // (its first posting's: PQStore::Ref checks it against the one recorded). A bit per vector ID
  // marks the vectors met in one pass over the postings, and only the first posting of each,
  // (ID, location) in one word, is sorted: a fifth of the postings at Amazon 300M.
  struct Distinct {
    std::vector<uint32_t> ids, locs;
  };
  Distinct DistinctVectors(const ListSegment& s, const std::string& what) const {
    std::vector<uint64_t> seen((ids_ + 63) / 64, 0);
    std::vector<uint64_t> first;
    for (size_t j = 0; j < s.ids.size(); ++j) {
      const uint32_t id = s.ids[j];
      FUSION_CHECK(id < ids_, "%s: vector ID %u out of range (%llu IDs)", what.c_str(), id,
                   static_cast<unsigned long long>(ids_));
      uint64_t& w = seen[id >> 6];
      const uint64_t bit = uint64_t{1} << (id & 63);
      if (w & bit) continue;
      w |= bit;
      first.push_back(uint64_t{id} << 32 | s.locs[j]);
    }
    std::sort(first.begin(), first.end());
    Distinct d;
    d.ids.resize(first.size());
    d.locs.resize(first.size());
    for (size_t k = 0; k < first.size(); ++k) {
      d.ids[k] = static_cast<uint32_t>(first[k] >> 32);
      d.locs[k] = static_cast<uint32_t>(first[k]);
    }
    return d;
  }

  // The distinct vector IDs of ids, ascending (a bit per ID, then the bits in order).
  std::vector<uint32_t> DistinctIds(const std::vector<uint32_t>& ids, const std::string& what) const {
    std::vector<uint64_t> seen((ids_ + 63) / 64, 0);
    size_t n = 0;
    for (uint32_t id : ids) {
      FUSION_CHECK(id < ids_, "%s: vector ID %u out of range (%llu IDs)", what.c_str(), id,
                   static_cast<unsigned long long>(ids_));
      const uint64_t bit = uint64_t{1} << (id & 63);
      n += (seen[id >> 6] & bit) == 0;
      seen[id >> 6] |= bit;
    }
    std::vector<uint32_t> out;
    out.reserve(n);
    for (size_t w = 0; w < seen.size(); ++w)
      for (uint64_t b = seen[w]; b; b &= b - 1) out.push_back(static_cast<uint32_t>(w * 64 + __builtin_ctzll(b)));
    return out;
  }

  // Takes rs's PQ references -- one per distinct vector of seg (d), recording their locations --
  // and resolves every posting's slot, which the references keep in place, without the store's
  // lock. PQMissingError, or a location that contradicts the recorded one: nothing changed.
  void TakeReferences(const ListSegment& seg, const Distinct& d, ResidentSegment* rs) {
    rs->ref_slots.resize(d.ids.size());
    store_->Ref(d.ids.data(), d.ids.size(), rs->ref_slots.data(), d.locs.data());
    rs->slots.resize(seg.ids.size());
    for (size_t j = 0; j < seg.ids.size(); ++j) rs->slots[j] = store_->SlotOf(seg.ids[j]);
  }

  // The raw vectors on this node -- on the SSD or in the fetch cache -- for a pass over many
  // postings, without taking cache_mu_ for each: the SSD's presence bits as they are, the cache's
  // locations as they were when the view was made. A vector that leaves the cache is on the SSD
  // by then; one fetched since counts as absent, as it would have a moment earlier.
  class HeldView {
   public:
    HeldView(const RawStore* raw, Seen cached) : raw_(raw), cached_(std::move(cached)) {}
    bool Has(uint32_t loc) const { return raw_->Present(loc) || cached_.Has(loc); }

   private:
    const RawStore* raw_;
    Seen cached_;
  };
  HeldView Held() const {
    Seen cached;
    std::lock_guard<std::mutex> l(cache_mu_);
    for (const auto& kv : cache_) cached.Add(kv.first);
    return HeldView(raw_.get(), std::move(cached));
  }

  // Loads a segment file and checks that its lists belong to its partition.
  ListSegment LoadSegment(const std::string& path) const {
    ListSegment s = ListSegment::Load(path);
    CheckLists(s, path);
    return s;
  }

  // Checks that s's lists belong to its partition (what names s in errors).
  void CheckLists(const ListSegment& s, const std::string& what) const {
    const auto man = Man();
    const ListMap* lm = Lists();
    FUSION_CHECK(s.partition < man->num_partitions, "%s: partition %u out of range", what.c_str(),
                 s.partition);
    for (uint32_t c : s.list_ids)
      FUSION_CHECK(c < lm->capacity && (c >= man->num_lists || man->list_part[c] == s.partition),
                   "%s: list %u does not belong to partition %u", what.c_str(), c, s.partition);
    // A list a major epoch created (U14) is learned from the segment that holds it.
    for (uint32_t c : s.list_ids)
      if (c >= man->num_lists) RegisterList(c, s.partition);
  }

  // Bootstrap (and a generation's partitions after a full rebuild): installs the codes of `all`
  // (a segment's distinct vectors, ascending) this node lacks from the index's pq_codes.bin (the
  // ones it has are protected meanwhile, so making room never drops them). The file holds the
  // index's vectors only: an inserted vector's code must be here already.
  void FillFromIndex(const std::vector<uint32_t>& all) {
    uint64_t n = 0;  // the vectors the index's file holds
    {
      std::lock_guard<std::mutex> l(gen_mu_);
      n = n_.load();
    }
    std::vector<uint32_t> ids;
    ids.reserve(all.size());
    for (uint32_t id : all)
      if (id < n) ids.push_back(id);
    const std::vector<uint32_t> miss = store_->Reserve(ids.data(), ids.size());
    if (miss.empty()) return;
    const std::shared_ptr<ReadOnlyFile> file = PQFile(n);
    const uint32_t m = store_->m();
    std::vector<uint8_t> buf(miss.size() * m);
    for (size_t i = 0; i < miss.size();) {  // one read per run of consecutive IDs
      size_t j = i + 1;
      while (j < miss.size() && miss[j] == miss[j - 1] + 1) ++j;
      file->ReadAt(buf.data() + i * m, (j - i) * m,
                   kPQFileHeader + static_cast<uint64_t>(miss[i]) * m);
      i = j;
    }
    store_->Put(miss.data(), miss.size(), buf.data(), PQOrigin::kIndex);
  }

  // Bootstrap: copies the raw vectors at `locs` (a segment's distinct vectors') this node lacks
  // from the index's page file, one page read for all the vectors a page holds.
  void FillRawFromIndex(const std::vector<uint32_t>& locs) {
    const std::vector<uint32_t> miss = raw_->Missing(locs.data(), locs.size());
    if (miss.empty()) return;
    const RawLayout& L = raw_->layout();
    ReadOnlyFile& f = IndexPages();
    constexpr size_t kBatch = size_t{1} << 16;
    std::vector<uint8_t> page(L.page_size), vecs;
    uint32_t cur = kInvalidId;
    for (size_t i = 0; i < miss.size(); i += kBatch) {
      const size_t n = std::min(kBatch, miss.size() - i);
      vecs.resize(n * L.vec_bytes);
      for (size_t j = 0; j < n; ++j) {
        const uint32_t loc = miss[i + j];
        if (L.page(loc) != cur) {
          cur = L.page(loc);
          f.ReadAt(page.data(), L.page_size, static_cast<uint64_t>(cur) * L.page_size);
        }
        std::memcpy(vecs.data() + j * L.vec_bytes,
                    page.data() + static_cast<size_t>(L.slot(loc)) * L.vec_bytes, L.vec_bytes);
      }
      raw_->Put(miss.data() + i, n, vecs.data(), RawOrigin::kIndex);
    }
  }

  // The index's page file, opened at the first bootstrap load: a node that only receives
  // partitions from peers never reads it (and need not have it).
  ReadOnlyFile& IndexPages() {
    std::lock_guard<std::mutex> l(index_pages_mu_);
    if (!index_pages_) {
      auto f = std::make_unique<ReadOnlyFile>();
      f->Open(index_pages_path_);
      const RawLayout L = Man()->raw;  // the index's pages: the local store may have room for more
      FUSION_CHECK(f->Size() >= L.num_pages * L.page_size, "vector page file %s is truncated",
                   index_pages_path_.c_str());
      index_pages_ = std::move(f);
    }
    return *index_pages_;
  }

  // A posting in a resident segment (index into its arrays).
  struct Posting {
    std::shared_ptr<const ResidentSegment> seg;
    size_t j = SIZE_MAX;
  };

  // A holder a vector can be fetched from: a peer's ID.
  static bool Fetchable(uint16_t holder) { return holder != kNoHolder && holder != kSelfHolder; }

  // Room for heads and lists: the build's, and graph_headroom more (U14 major epochs).
  uint32_t HeadCapacity(uint32_t num_lists) const {
    const double extra = std::ceil(static_cast<double>(num_lists) * std::max(0.0, opts_.graph_headroom));
    const uint64_t cap = static_cast<uint64_t>(num_lists) + static_cast<uint64_t>(extra);
    FUSION_CHECK(cap < kInvalidId, "graph headroom %.2f is too large", opts_.graph_headroom);
    return static_cast<uint32_t>(cap);
  }

  // What one search reads: the graph alone, or the graph through the staged patch. A search of
  // the graph alone is counted while it runs, so that a merge or an edit in place can wait for
  // it; a search through the patch reads the elements those write from the patch.
  struct GraphRef {
    std::shared_ptr<HnswIndex> g;
    std::shared_ptr<const StagedPatch> patch;
    std::atomic<int>* plain = nullptr;
    uint64_t stamp = 0;  // graph_stamp_ when it was taken
    GraphRef() = default;
    GraphRef(const GraphRef&) = delete;
    GraphRef& operator=(const GraphRef&) = delete;
    GraphRef(GraphRef&& o) noexcept
        : g(std::move(o.g)), patch(std::move(o.patch)), plain(o.plain), stamp(o.stamp) {
      o.plain = nullptr;
    }
    ~GraphRef() {
      if (plain) plain->fetch_sub(1, std::memory_order_release);
    }
    std::priority_queue<std::pair<float, hnswlib::labeltype>> Search(const void* q, size_t k) const {
      return patch ? SearchPatched(*g, *patch, q, k) : g->searchKnn(q, k);
    }
  };

  // The graph at `version` (kNewestGraph: the staged patch's version if there is one, else the
  // graph's). NotResidentError if this node does not have it.
  GraphRef Graph(uint32_t version) const {
    GraphRef r;
    std::lock_guard<std::mutex> l(graph_mu_);
    if (!graph_) throw NoGraphError("navigation graph is not loaded on this node");
    r.stamp = graph_stamp_;
    if (version == kNewestGraph) version = patch_ ? patch_->patch.version : graph_version_;
    if (patch_ && version == patch_->patch.version) {
      r.g = graph_;
      r.patch = patch_;
      return r;
    }
    if (version == graph_version_ && !graph_busy_) {
      r.g = graph_;
      plain_searches_.fetch_add(1, std::memory_order_acquire);
      r.plain = &plain_searches_;
      return r;
    }
    const std::string staged = patch_ ? StrFormat(", a patch to version %u is staged", patch_->patch.version) : "";
    throw NotResidentError(StrFormat("graph version %u is not here (the graph is at version %u%s)", version,
                                     graph_version_, staged.c_str()));
  }

  // Waits for the searches of the graph alone that started before it became busy.
  void WaitPlainSearches() const {
    while (plain_searches_.load(std::memory_order_acquire) != 0)
      std::this_thread::sleep_for(std::chrono::microseconds(50));
  }

  // A decoded PQ vector as a query of the graph's element type.
  static T FromFloat(float v) {
    if constexpr (std::is_floating_point<T>::value) {
      return v;
    } else {
      const float lo = static_cast<float>(std::numeric_limits<T>::min());
      const float hi = static_cast<float>(std::numeric_limits<T>::max());
      return static_cast<T>(std::min(hi, std::max(lo, std::nearbyint(v))));
    }
  }

  // The partition of `list`; NotResidentError if this node does not know the list.
  uint32_t PartOf(uint32_t list) const {
    const ListMap* lm = Lists();
    if (list >= lm->capacity) throw NotResidentError(StrFormat("list %u out of range (%u)", list, lm->capacity));
    const uint32_t p = lm->part[list].load(std::memory_order_acquire);
    if (p == kInvalidId) throw NotResidentError(StrFormat("list %u is not known on this node", list));
    return p;
  }

  // Records that `list`, created by a major epoch, belongs to partition `part`.
  void RegisterList(uint32_t list, uint32_t part) const {
    const ListMap* lm = Lists();
    FUSION_CHECK(list < lm->capacity, "list %u is beyond the room for lists (%u; rtier_node --graph-headroom)",
                 list, lm->capacity);
    FUSION_CHECK(part < Man()->num_partitions, "partition %u out of range", part);
    uint32_t was = kInvalidId;
    if (!lm->part[list].compare_exchange_strong(was, part, std::memory_order_acq_rel) && was != part)
      throw std::invalid_argument(StrFormat("list %u is in partition %u, not %u", list, was, part));
  }

  // List -> partition (kInvalidId: unknown here), read without locks: the generation's lists,
  // then up to `capacity` the ones major epochs add. A full rebuild publishes another map; the
  // ones it replaced stay until the engine goes, since a request may still be reading one.
  struct ListMap {
    uint32_t capacity = 0;
    std::unique_ptr<std::atomic<uint32_t>[]> part;
  };
  const ListMap* Lists() const { return lists_.load(std::memory_order_acquire); }
  std::unique_ptr<ListMap> MakeLists(const PartitionManifest& man) const {
    auto lm = std::make_unique<ListMap>();
    lm->capacity = HeadCapacity(man.num_lists);
    lm->part.reset(new std::atomic<uint32_t>[lm->capacity]);
    for (uint32_t c = 0; c < lm->capacity; ++c)
      lm->part[c].store(c < man.num_lists ? man.list_part[c] : kInvalidId, std::memory_order_relaxed);
    return lm;
  }
  void PublishLists(std::unique_ptr<ListMap> lm) {
    std::lock_guard<std::mutex> l(gen_mu_);
    lists_.store(lm.get(), std::memory_order_release);
    list_maps_.push_back(std::move(lm));
  }
  std::shared_ptr<const PartitionManifest> Man() const {
    std::lock_guard<std::mutex> l(gen_mu_);
    return man_;
  }
  AssignParams AssignNow() const {
    std::lock_guard<std::mutex> l(gen_mu_);
    return assign_;
  }
  // The build's assignment rule (U14): inserted vectors are routed by it, so its parameters come
  // from the index; the two the build did not record are its defaults (fusion_build --assign-*).
  static AssignParams AssignOf(const IndexMeta& meta) {
    AssignParams a;
    a.replicas = static_cast<uint32_t>(std::stoul(meta.GetOr("replicas", "8")));
    a.closure_eps = std::stof(meta.GetOr("closure_eps", "10"));
    a.rng = meta.GetOr("rng", "0") != "0";
    a.candidates = static_cast<uint32_t>(std::stoul(meta.GetOr("assign_candidates", "64")));
    a.ef = static_cast<uint32_t>(std::stoul(meta.GetOr("assign_ef", "128")));
    return a;
  }
  // The index's pq_codes.bin (a generation's, after a full rebuild), opened at the first read
  // from it. n: the vectors the caller read the IDs against; a generation switch replaces the
  // file and the count together.
  std::shared_ptr<ReadOnlyFile> PQFile(uint64_t n) {
    std::lock_guard<std::mutex> l(gen_mu_);
    FUSION_CHECK(n == n_.load(), "the index switched generations during a bootstrap");
    if (!pq_file_) pq_file_ = OpenPQFile(pq_path_, n, store_->m());
    return pq_file_;
  }

  // An index's pq_codes.bin, checked against its vector count and the codebook.
  static std::shared_ptr<ReadOnlyFile> OpenPQFile(const std::string& path, uint64_t n, uint32_t m) {
    auto f = std::make_shared<ReadOnlyFile>();
    f->Open(path);
    uint64_t hdr[2] = {0, 0};  // u64 n, then u32 m + u32 reserved
    f->ReadAt(hdr, sizeof(hdr), 0);
    const uint32_t code_m = static_cast<uint32_t>(hdr[1] & 0xFFFFFFFFu);
    FUSION_CHECK(hdr[0] == n && code_m == m, "PQ codes do not match the index (%s)", path.c_str());
    FUSION_CHECK(f->Size() >= kPQFileHeader + n * code_m, "PQ code file is truncated (%s)", path.c_str());
    return f;
  }

  // What a transfer from a peer is for (FetchStats::from).
  enum class FetchKind { kQuery, kPull, kExtra };

  // Fetches the vectors at locs (sorted, unique) from the data node `holder` into *buf, and counts
  // them as come from it. RawMissingError if the node does not know where that holder is, or the
  // fetch fails.
  void FetchFrom(uint16_t holder, const std::vector<uint32_t>& locs, std::vector<uint8_t>* buf,
                 FetchKind kind) {
    std::string addr;
    RawFetcher fetch;
    {
      std::lock_guard<std::mutex> l(raw_mu_);
      const auto it = book_.find(holder);
      if (it != book_.end()) addr = it->second;
      fetch = fetcher_;
    }
    if (!Fetchable(holder))
      throw RawMissingError(StrFormat("%zu raw vectors are not on this node and their postings record "
                                      "no holder (first: location %u)", locs.size(), locs[0]));
    if (addr.empty())
      throw RawMissingError(StrFormat("%zu raw vectors are held by node %u, whose address this node "
                                      "does not know (first: location %u)", locs.size(), holder, locs[0]));
    if (!fetch) throw RawMissingError("raw vectors are missing and this node has no fetcher");
    buf->resize(locs.size() * raw_->layout().vec_bytes);
    try {
      fetch(addr, locs.data(), locs.size(), buf->data());
    } catch (const std::exception& e) {
      throw RawMissingError(StrFormat("fetching %zu raw vectors from node %u (%s): %s", locs.size(),
                                      holder, addr.c_str(), e.what()));
    }
    std::lock_guard<std::mutex> l(from_mu_);
    FetchStats::From& c = from_[holder];
    c.node = holder;
    (kind == FetchKind::kQuery ? c.query : kind == FetchKind::kPull ? c.pull : c.extra) += locs.size();
  }

  // Checks a re-ranking's candidates and writes their raw-vector locations to locs. A candidate
  // comes from a FILTER of this node, so a partition loaded here names it and the PQ store knows
  // its location.
  void LocateCandidates(const uint32_t* ids, uint32_t n, uint32_t nlists, uint32_t* locs) const {
    FUSION_CHECK(n <= opts_.max_rerank, "rerank input %u exceeds max_rerank %u", n, opts_.max_rerank);
    FUSION_CHECK(nlists <= opts_.max_nprobe, "%u lists exceed max_nprobe %u", nlists, opts_.max_nprobe);
    for (uint32_t i = 0; i < n; ++i) FUSION_CHECK(ids[i] < ids_, "vector ID %u out of range", ids[i]);
    if (n == 0 || store_->Locate(ids, n, locs) == 0) return;
    uint32_t i = 0;
    while (locs[i] != PQStore::kNoLoc) ++i;
    throw NotResidentError(StrFormat("vector %u is not named by any partition loaded on this node", ids[i]));
  }

  // Makes the raw vectors at locs[0..n) present, the missing ones fetched through the query's
  // lists: the lists a query probed name all its candidates, so one of them names each missing
  // vector and records its holder. Only the missing ones are scanned for, and only then.
  size_t EnsureRawInLists(const uint32_t* locs, size_t n, const uint32_t* lists,
                          const uint32_t* versions, uint32_t nlists) {
    const std::vector<uint32_t> miss = RawAbsent(locs, n);  // sorted, unique; cached is not missing
    if (miss.empty()) return 0;
    std::vector<Posting> via(miss.size());
    std::vector<uint32_t> via_list(miss.size());  // the list of via[i] (FetchExtra)
    std::vector<std::shared_ptr<const ResidentSegment>> segs(nlists);
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      for (uint32_t i = 0; i < nlists; ++i) {
        segs[i] = SegmentLocked(PartOf(lists[i]), versions ? &versions[i] : nullptr);
      }
    }
    size_t left = miss.size();
    for (uint32_t i = 0; i < nlists && left; ++i) {
      if (!segs[i]) continue;
      uint32_t len = 0;
      const uint32_t* v = segs[i]->seg.Find(lists[i], &len);
      if (!v) continue;
      const size_t at = static_cast<size_t>(v - segs[i]->seg.ids.data());
      for (size_t j = at; j < at + len && left; ++j) {
        const auto it = std::lower_bound(miss.begin(), miss.end(), segs[i]->seg.locs[j]);
        if (it != miss.end() && *it == segs[i]->seg.locs[j] && !via[it - miss.begin()].seg) {
          via[it - miss.begin()] = {segs[i], j};
          via_list[it - miss.begin()] = lists[i];
          --left;
        }
      }
    }
    return FetchForQuery(miss, via, via_list);
  }

  // A fetch in flight -- a query's, or a stream's or a drain's (RawPull) -- that the others which
  // miss the same vector meanwhile wait for instead of fetching it again.
  struct InFlight {
    bool done = false;
    bool ok = false;
  };

  // Where Claims::TakeLocked finds a missing vector.
  enum class Claim { kHere, kWait, kMine };

  // The fetches one call makes, claimed in inflight_. Every caller fetches what it claimed before
  // it waits for the claims of others, so two calls never wait for each other. However the call
  // ends, its claims end with it (Settle, or the destructor: failed), so no waiter blocks for good.
  class Claims {
   public:
    explicit Claims(NodeEngineImpl* e) : e_(e) {}
    Claims(const Claims&) = delete;
    Claims& operator=(const Claims&) = delete;
    ~Claims() {
      std::vector<uint32_t> rest;
      for (const auto& kv : claimed_) rest.push_back(kv.first);
      if (!rest.empty()) Settle(rest, false);
    }
    // Under cache_mu_: loc is here already (kHere), another call is fetching it (kWait, *f its
    // fetch), or it is now this call's to fetch (kMine).
    Claim TakeLocked(uint32_t loc, std::shared_ptr<InFlight>* f) {
      if (e_->HeldLocked(loc)) return Claim::kHere;
      const auto it = e_->inflight_.find(loc);
      if (it != e_->inflight_.end()) {
        *f = it->second;
        return Claim::kWait;
      }
      auto mine = std::make_shared<InFlight>();
      e_->inflight_.emplace(loc, mine);
      claimed_.emplace(loc, std::move(mine));
      return Claim::kMine;
    }
    bool Has(uint32_t loc) const { return claimed_.count(loc) != 0; }
    // Ends this call's claims on locs: the vectors are here (ok), or their fetch failed.
    void Settle(const std::vector<uint32_t>& locs, bool ok) {
      std::lock_guard<std::mutex> l(e_->cache_mu_);
      for (uint32_t loc : locs) {
        const auto it = claimed_.find(loc);
        if (it == claimed_.end()) continue;
        it->second->done = true;
        it->second->ok = ok;
        e_->inflight_.erase(loc);
        claimed_.erase(it);
      }
      e_->inflight_cv_.notify_all();
    }

   private:
    NodeEngineImpl* e_;
    std::map<uint32_t, std::shared_ptr<InFlight>> claimed_;  // by location
  };

  // Waits until the fetches fs (other calls') have ended, well or not.
  void WaitFetches(const std::vector<std::shared_ptr<InFlight>>& fs) {
    std::unique_lock<std::mutex> l(cache_mu_);
    inflight_cv_.wait(l, [&] {
      for (const auto& f : fs)
        if (!f->done) return false;
      return true;
    });
  }

  // Fetches miss[i] from the holder that posting via[i] (in list via_list[i]) records, one
  // request per holder, and waits for those another query, a stream or a drain is fetching
  // already; every posting used then names this node. Returns how many vectors this call
  // installed. RawMissingError if one has no holder or a fetch fails (its own, or one it waited
  // for). With FetchExtra on, an extra request per holder follows, in the background.
  size_t FetchForQuery(const std::vector<uint32_t>& miss, const std::vector<Posting>& via,
                       const std::vector<uint32_t>& via_list) {
    Timer t;
    struct Count {  // also when a fetch throws
      FetchCounters& fc;
      Timer& t;
      ~Count() {
        fc.fetch_calls.fetch_add(1, std::memory_order_relaxed);
        fc.fetch_us.fetch_add(static_cast<uint64_t>(t.Us()), std::memory_order_relaxed);
      }
    } count{fc_, t};
    std::vector<size_t> mine, here;  // indices into miss: to fetch; arrived meanwhile
    std::vector<std::pair<size_t, std::shared_ptr<InFlight>>> waits;
    Claims claims(this);  // before the fetches below, which settle its claims, and after them
    {
      std::lock_guard<std::mutex> l(cache_mu_);
      for (size_t i = 0; i < miss.size(); ++i) {
        std::shared_ptr<InFlight> f;
        switch (claims.TakeLocked(miss[i], &f)) {
          case Claim::kHere:
            here.push_back(i);
            break;
          case Claim::kWait:
            waits.emplace_back(i, std::move(f));
            break;
          case Claim::kMine:
            mine.push_back(i);
            break;
        }
      }
    }
    if (!waits.empty()) fc_.coalesced.fetch_add(waits.size(), std::memory_order_relaxed);
    std::map<uint16_t, std::vector<size_t>> by;  // what this call fetches, by holder
    // Claimed, but the posting says here: an installer that does not claim -- a stream through
    // the agents (RawPut) -- brought the vector since the claim. It is here, and its claim ends well.
    std::vector<uint32_t> arrived;
    std::vector<std::pair<size_t, uint16_t>> held;  // (index into miss, the holder its posting records)
    size_t unknown = 0;
    uint32_t first = 0;
    bool listed = false;  // whether a list of the query names the first one
    for (size_t i : mine) {
      const uint16_t h = via[i].seg ? via[i].seg->Holder(via[i].j) : kNoHolder;
      if (Fetchable(h)) {
        held.emplace_back(i, h);
      } else if (h == kSelfHolder) {
        arrived.push_back(miss[i]);
      } else if (unknown++ == 0) {
        first = miss[i];
        listed = via[i].seg != nullptr;
      }
    }
    if (unknown)
      throw RawMissingError(StrFormat("%zu raw vectors are not on this node and cannot be fetched (first: "
                                      "location %u, %s)", unknown, first,
                                      listed ? "its posting records no holder" : "no list of the query names it"));
    if (!arrived.empty()) claims.Settle(arrived, true);
    std::map<uint16_t, uint64_t> chosen;  // of `by`, the vectors asked of a holder through its bitmap
    AssignHolders(miss, held, &by, &chosen);
    // The holders at once, one request each: a node that took partitions from several donors
    // (the graph placement picks them by the partition graph, not as contiguous ranges) meets a
    // query's misses at several holders, and the query then waits for the slowest fetch instead
    // of their sum. Every fetch ends before this call does -- they use its state -- and a failed
    // one's claims are unclaimed as before.
    const std::vector<std::pair<uint16_t, std::vector<size_t>>> jobs(by.begin(), by.end());
    std::vector<size_t> got(jobs.size(), 0);
    std::vector<std::exception_ptr> failed(jobs.size());
    auto run = [&](size_t k) {
      struct Done {  // the request has ended, well or not: no longer in flight at the holder
        NodeEngineImpl* e;
        uint16_t holder;
        uint64_t n, chosen;
        ~Done() { e->Unask(holder, n, chosen); }
      } done{this, jobs[k].first, jobs[k].second.size(),
             chosen.count(jobs[k].first) ? chosen.at(jobs[k].first) : 0};
      try {
        std::vector<uint32_t> ls;
        for (size_t i : jobs[k].second) ls.push_back(miss[i]);  // ascending, as miss
        std::vector<uint8_t> buf;
        FetchFrom(jobs[k].first, ls, &buf, FetchKind::kQuery);
        raw_->CountFetch();
        got[k] = Cache(ls.data(), ls.size(), buf.data());
        for (size_t i : jobs[k].second) via[i].seg->SetHolder(via[i].j, kSelfHolder);
        claims.Settle(ls, true);
      } catch (...) {
        failed[k] = std::current_exception();
      }
    };
    {
      std::vector<std::thread> others;
      struct Join {
        std::vector<std::thread>& ts;
        ~Join() {
          for (auto& th : ts) th.join();
        }
      } join{others};
      for (size_t k = 1; k < jobs.size(); ++k) {
        try {
          others.emplace_back(run, k);
        } catch (...) {
          run(k);  // no thread to be had: this one waits its turn
        }
      }
      if (!jobs.empty()) run(0);
    }
    for (const auto& e : failed)
      if (e) std::rethrow_exception(e);
    QueueExtra(held, via_list);
    size_t fetched = 0;
    for (size_t g : got) fetched += g;
    if (!waits.empty()) {
      std::vector<std::shared_ptr<InFlight>> fs;
      for (const auto& w : waits) fs.push_back(w.second);
      WaitFetches(fs);
      for (const auto& w : waits)
        if (!w.second->ok)
          throw RawMissingError(StrFormat("raw vector at location %u: the fetch this query waited for "
                                          "failed", miss[w.first]));
    }
    for (const auto& w : waits)
      if (via[w.first].seg) via[w.first].seg->SetHolder(via[w.first].j, kSelfHolder);
    for (size_t i : here)
      if (via[i].seg) via[i].seg->SetHolder(via[i].j, kSelfHolder);
    return fetched;
  }

  // FetchExtra (SetFetchExtra): after a query's own fetches, one extra request for each holder
  // its postings recorded (held: an index into miss, and that holder), if extras are on for that
  // holder: up to extra_n_ more vectors of the lists the query fetched that holder's through.
  // Queued for the worker, never waited for. The queue keeps about a quarter of a second of
  // requests at a round trip each: an older one would follow queries that have moved on.
  static constexpr size_t kExtraQueue = 256;
  struct ExtraRequest {
    uint16_t holder = 0;
    std::vector<uint32_t> lists;  // sorted, unique
  };
  void QueueExtra(const std::vector<std::pair<size_t, uint16_t>>& held, const std::vector<uint32_t>& via_list) {
    if (held.empty() || extra_n_.load(std::memory_order_relaxed) == 0) return;
    std::map<uint16_t, std::vector<uint32_t>> by;  // lists, by holder
    for (const auto& [i, h] : held) by[h].push_back(via_list[i]);
    std::lock_guard<std::mutex> l(extra_mu_);
    if (extra_n_.load(std::memory_order_relaxed) == 0) return;
    for (auto& [h, lists] : by) {
      if (!extra_from_.empty() && !std::binary_search(extra_from_.begin(), extra_from_.end(), h)) continue;
      fc_.extra_queued.fetch_add(1, std::memory_order_relaxed);
      if (extra_queue_.size() >= kExtraQueue) {
        fc_.extra_dropped.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      std::sort(lists.begin(), lists.end());
      lists.erase(std::unique(lists.begin(), lists.end()), lists.end());
      extra_queue_.push_back({h, std::move(lists)});
    }
    extra_cv_.notify_one();
  }

  // The extras' worker: one request at a time, in the order the queries queued them. With a
  // refill (a task migration), when none is queued it sends one of its own, at the next holder
  // whose vectors are not all here yet, until they all are.
  void ExtraLoop() {
    std::unique_lock<std::mutex> l(extra_mu_);
    for (;;) {
      extra_cv_.wait(l, [&] { return stop_extra_ || !extra_queue_.empty() || RefillDueLocked(); });
      if (stop_extra_) return;
      ExtraRequest r;
      uint32_t n = extra_n_.load(std::memory_order_relaxed);
      const bool own = extra_queue_.empty();
      if (own) {
        const int h = NextRefillHolderLocked();
        if (h < 0) {  // every holder's postings came to name this node: the migration is done
          extra_done_.store(true, std::memory_order_relaxed);
          continue;
        }
        r.holder = static_cast<uint16_t>(h);
        n = extra_refill_.load(std::memory_order_relaxed);
        fc_.extra_refills.fetch_add(1, std::memory_order_relaxed);
      } else {
        r = std::move(extra_queue_.front());
        extra_queue_.pop_front();
      }
      extra_busy_ = true;
      l.unlock();
      Timer t;
      size_t got = 0;
      try {
        got = PullExtra(r, n);
      } catch (const std::exception& e) {
        const uint64_t k = fc_.extra_failed.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((k & (k - 1)) == 0) Log("extra raw vectors from node %u (%llu failed so far): %s", r.holder,
                                    static_cast<unsigned long long>(k), e.what());
      }
      fc_.extra_us.fetch_add(static_cast<uint64_t>(t.Us()), std::memory_order_relaxed);
      l.lock();
      extra_busy_ = false;
      extra_idle_cv_.notify_all();
      // A request of its own that claimed nothing -- what is left of that holder's vectors is being
      // fetched by queries, and a later pass repoints their postings -- pauses before the next, so
      // that the worker does not spin over the postings meanwhile.
      if (own && got == 0)
        extra_cv_.wait_for(l, std::chrono::milliseconds(10), [&] { return stop_extra_ || !extra_queue_.empty(); });
    }
  }

  // Under extra_mu_: whether the worker sends a request of its own now.
  bool RefillDueLocked() const {
    return extra_refill_.load(std::memory_order_relaxed) > 0 && extra_n_.load(std::memory_order_relaxed) > 0 &&
           !extra_done_.load(std::memory_order_relaxed);
  }

  // Under extra_mu_: the next holder of extra_from_, in turn, whose postings may still name it
  // for a vector that is not here; -1 once none may.
  int NextRefillHolderLocked() {
    for (size_t i = 0; i < extra_from_.size(); ++i) {
      const size_t k = (extra_rr_ + i) % extra_from_.size();
      if (!extra_cursors_[extra_from_[k]].done) {
        extra_rr_ = k + 1;
        return extra_from_[k];
      }
    }
    return -1;
  }

  // Whether n more vectors in the fetch cache leave half its bound to the queries. With wait (a
  // task migration, which must not lose a request), waits for the writer to make the room
  // instead; false if FetchExtra is turned off meanwhile.
  bool RoomForExtra(uint64_t n, uint64_t vb, bool wait) {
    std::unique_lock<std::mutex> l(cache_mu_);
    auto room = [&] { return (queued_ + n) * vb * 2 <= opts_.fetch_cache_bytes; };
    if (room()) return true;
    if (!wait) return false;
    Timer t;
    drain_cv_.wait(l, [&] { return room() || extra_n_.load(std::memory_order_relaxed) == 0; });
    fc_.extra_wait_us.fetch_add(static_cast<uint64_t>(t.Us()), std::memory_order_relaxed);
    return room();
  }

  // One extra request: of r.lists, in their newest versions here, up to n postings that name
  // r.holder and whose vector is neither here nor being fetched, in list order -- claimed,
  // fetched from r.holder and cached as a query's fetch is, so that the postings then name this
  // node. Only while the fetch cache is less than half full: the extras take the room the queries
  // leave, and never put a query's fetch past the bound, where it would install on its own path.
  // It waits for no other fetch: a vector being fetched comes with that fetch. A query that
  // misses one of its vectors meanwhile waits for this request, as for any other fetch of it,
  // and fails if it fails (the claims end failed). Throws on a failed fetch. With a refill (a
  // task migration) the request waits for room rather than being dropped, and what its lists
  // leave short of n comes from the holder's other postings (FillFromCursor). Returns how many
  // vectors it claimed.
  size_t PullExtra(const ExtraRequest& r, uint32_t n) {
    if (n == 0) return 0;  // turned off since it was queued
    const uint64_t vb = raw_->layout().vec_bytes;
    const bool migrate = extra_refill_.load(std::memory_order_relaxed) > 0;
    if (migrate)  // a request larger than half the cache would wait for room for good
      n = static_cast<uint32_t>(std::min<uint64_t>(n, std::max<uint64_t>(1, opts_.fetch_cache_bytes / (2 * vb))));
    if (!RoomForExtra(n, vb, migrate)) {
      fc_.extra_dropped.fetch_add(1, std::memory_order_relaxed);
      return 0;
    }
    std::vector<std::shared_ptr<const ResidentSegment>> segs(r.lists.size());
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      for (size_t k = 0; k < r.lists.size(); ++k) segs[k] = SegmentLocked(PartOf(r.lists[k]), nullptr);
    }
    std::vector<std::pair<size_t, size_t>> cand;  // (k, posting) naming r.holder, outside the cache's lock
    for (size_t k = 0; k < r.lists.size(); ++k) {
      if (!segs[k]) continue;  // evicted since
      uint32_t len = 0;
      const uint32_t* v = segs[k]->seg.Find(r.lists[k], &len);
      if (!v) continue;
      const size_t at = static_cast<size_t>(v - segs[k]->seg.ids.data());
      for (size_t j = at; j < at + len; ++j)
        if (segs[k]->Holder(j) == r.holder) cand.emplace_back(k, j);
    }
    Claims claims(this);
    std::vector<Posting> mine;
    std::vector<uint32_t> ls;
    {
      std::lock_guard<std::mutex> l(cache_mu_);
      for (const auto& [k, j] : cand) {
        const uint32_t loc = segs[k]->seg.locs[j];
        if (claims.Has(loc)) {  // another list's posting of a vector claimed here
          mine.push_back({segs[k], j});
          continue;
        }
        if (ls.size() == n) break;
        std::shared_ptr<InFlight> f;
        switch (claims.TakeLocked(loc, &f)) {
          case Claim::kHere:
            segs[k]->SetHolder(j, kSelfHolder);
            break;
          case Claim::kWait:  // being fetched: it comes with that fetch
            break;
          case Claim::kMine:
            mine.push_back({segs[k], j});
            ls.push_back(loc);
            break;
        }
      }
    }
    if (migrate && ls.size() < n) FillFromCursor(r.holder, n - ls.size(), &claims, &mine, &ls);
    if (ls.empty()) return 0;
    std::sort(ls.begin(), ls.end());  // unique: one claim each
    fc_.extra_requests.fetch_add(1, std::memory_order_relaxed);
    std::vector<uint8_t> buf;
    FetchFrom(r.holder, ls, &buf, FetchKind::kExtra);
    fc_.extra_fetched.fetch_add(Cache(ls.data(), ls.size(), buf.data(), true), std::memory_order_relaxed);
    for (const Posting& q : mine) q.seg->SetHolder(q.j, kSelfHolder);
    claims.Settle(ls, true);
    return ls.size();
  }

  // A task migration's (the worker's only): up to `want` more vectors that only `holder` has,
  // from the postings naming it, where the holder's last request left off (extra_cursors_), in
  // partition and posting order -- claimed into ls, their postings into mine. On the way, the
  // postings naming the holder whose vector is on the SSD come to name this node. A pass over
  // every resident posting that meets none naming the holder whose vector is missing marks the
  // holder done: no posting here needs it any more. A vector a query is fetching meanwhile keeps
  // its pass from being the last: the next one repoints its postings.
  void FillFromCursor(uint16_t holder, size_t want, Claims* claims, std::vector<Posting>* mine,
                      std::vector<uint32_t>* ls) {
    ExtraCursor& c = extra_cursors_[holder];
    if (c.done) return;
    std::vector<std::shared_ptr<const ResidentSegment>> segs;  // each partition's newest version
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      for (uint32_t p = 0; p < segs_.size(); ++p) segs.push_back(SegmentLocked(p, nullptr));
    }
    std::vector<Posting> cand;  // not on the SSD: claimed below, under the cache's lock
    bool wrapped = false;
    while (cand.size() < want) {
      if (c.p >= segs.size()) {  // a pass ends
        if (!c.found) {
          c.done = true;
          break;
        }
        if (wrapped) break;  // a request starts one pass at most: the found ones are fetched first
        c.p = 0;
        c.j = 0;
        c.found = false;
        wrapped = true;
        continue;
      }
      const std::shared_ptr<const ResidentSegment>& s = segs[c.p];
      if (!s || c.j >= s->seg.ids.size()) {
        ++c.p;
        c.j = 0;
        continue;
      }
      const size_t j = static_cast<size_t>(c.j++);
      if (s->Holder(j) != holder) continue;
      if (raw_->Present(s->seg.locs[j])) {
        s->SetHolder(j, kSelfHolder);
        continue;
      }
      c.found = true;
      cand.push_back({s, j});
    }
    if (cand.empty()) return;
    std::lock_guard<std::mutex> l(cache_mu_);
    for (const Posting& q : cand) {
      const uint32_t loc = q.seg->seg.locs[q.j];
      if (claims->Has(loc)) {  // another posting of a vector claimed here
        mine->push_back(q);
        continue;
      }
      std::shared_ptr<InFlight> f;
      switch (claims->TakeLocked(loc, &f)) {
        case Claim::kHere:  // fetched, and still in the cache
          q.seg->SetHolder(q.j, kSelfHolder);
          break;
        case Claim::kWait:  // a query's fetch brings it
          break;
        case Claim::kMine:
          mine->push_back(q);
          ls->push_back(loc);
          break;
      }
    }
  }

  // Gives each missing vector (held: an index into miss and the holder its posting records) to a
  // node holding it, in *by: the recorded holder, or, of the holders whose bitmaps this node has
  // read too (LoadHolderBitmaps), the one with the fewest of this node's fetches in flight as the
  // call starts -- the recorded holder on a tie. So with no fetch in flight anywhere a call asks
  // what its postings record, as without bitmaps, and does not split itself over the holders: the
  // choice follows backlogs, and only those. By load (lazy-balanced-global), where this node has
  // a recent poll of the recorded holder and of another holder of the vector, the polls decide
  // instead: the least busy of those, if the recorded one has more than twice its reads in flight
  // and one more, else the recorded one. This node's own count sees neither the holder's queries
  // nor the other nodes' fetches, so it sends fetches to a holder whose device is full as readily
  // as to an idle one (on Amazon 300M, 2026-11-20, other new nodes moved ~1K reads/s onto the
  // busiest old node); the margin keeps a call whole -- a split call reads a shared page once per
  // holder -- when the holders are about as busy. The vectors given to a holder count in asked_
  // until the request ends (Unask); *chosen counts those given through a bitmap. The bitmaps are
  // looked at under asked_mu_, so that a holder's leaving (RawHeldByStream) either comes before
  // this call sees its bitmap or waits for its requests.
  void AssignHolders(const std::vector<uint32_t>& miss, const std::vector<std::pair<size_t, uint16_t>>& held,
                     std::map<uint16_t, std::vector<size_t>>* by, std::map<uint16_t, uint64_t>* chosen) {
    if (held.empty()) return;
    std::unordered_map<uint16_t, double> load;  // the holders' recent polls (by load only)
    if (by_load_.load()) {
      MarkFetching();
      const int64_t now = SteadyNs();
      const int64_t fresh = 2 * LoadIntervalNs();
      std::lock_guard<std::mutex> l(load_mu_);
      for (const auto& [id, ls] : loads_)
        if (ls.valid && now - ls.got_ns <= fresh) load.emplace(id, ls.queue);
    }
    std::lock_guard<std::mutex> l(asked_mu_);
    std::vector<std::pair<uint16_t, std::shared_ptr<const std::vector<uint64_t>>>> others;
    {
      std::lock_guard<std::mutex> r(raw_mu_);
      others.assign(holder_bits_.begin(), holder_bits_.end());
    }
    auto in_flight = [&](uint16_t id) {
      const auto it = asked_.find(id);
      return it == asked_.end() ? uint64_t{0} : it->second.all;
    };
    auto has = [&](const std::vector<uint64_t>& bits, uint32_t loc) {
      return (loc >> 6) < bits.size() && ((bits[loc >> 6] >> (loc & 63)) & 1);
    };
    uint64_t rerouted = 0;
    bool by_polls = false;
    for (const auto& [i, h] : held) {
      const uint32_t loc = miss[i];
      uint16_t best = h;
      // By load: the least busy other holder of the vector that has a recent poll, if the
      // recorded holder has one too.
      const auto lh = load.find(h);
      uint16_t other = h;
      double other_busy = 0;
      if (lh != load.end())
        for (const auto& [id, bits] : others) {
          if (id == h || !has(*bits, loc)) continue;
          const auto lo = load.find(id);
          if (lo != load.end() && (other == h || lo->second < other_busy)) {
            other = id;
            other_busy = lo->second;
          }
        }
      if (other != h) {
        by_polls = true;
        if (lh->second > 2 * other_busy + 1) best = other;
      } else {
        uint64_t least = others.empty() ? 0 : in_flight(h);
        for (const auto& [id, bits] : others) {
          if (id == h || !has(*bits, loc)) continue;
          const uint64_t n = in_flight(id);
          if (n < least) {
            best = id;
            least = n;
          }
        }
      }
      if (best != h) {
        ++(*chosen)[best];
        ++rerouted;
      }
      (*by)[best].push_back(i);
    }
    for (const auto& [id, is] : *by) asked_[id].all += is.size();  // after the choices: as the call started
    for (const auto& [id, n] : *chosen) asked_[id].chosen += n;
    if (rerouted) fc_.rerouted.fetch_add(rerouted, std::memory_order_relaxed);
    if (by_polls) fc_.load_calls.fetch_add(1, std::memory_order_relaxed);
  }

  static int64_t SteadyNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  int64_t LoadIntervalNs() const { return static_cast<int64_t>(std::max<uint32_t>(opts_.holder_load_ms, 1)) * 1000000; }

  // A call with a choice to make: the poller polls from now on, if it was asleep.
  void MarkFetching() {
    last_fetch_ns_.store(SteadyNs());
    if (poller_idle_.load()) {
      std::lock_guard<std::mutex> l(load_mu_);
      load_cv_.notify_all();
    }
  }

  // The poller (by load): every interval while this node fetches, each holder whose bitmap it
  // holds; asleep from ten intervals after the last call with a choice. A holder that leaves
  // (RawHeldByStream) loses its bitmap, so it is polled no more.
  void PollLoads() {
    const int64_t interval = LoadIntervalNs();
    std::unique_lock<std::mutex> l(load_mu_);
    while (!stop_poller_) {
      poller_idle_.store(true);  // before the look at last_fetch_ns_ (MarkFetching: the other way round)
      load_cv_.wait(l, [&] { return stop_poller_ || SteadyNs() - last_fetch_ns_.load() < 10 * interval; });
      poller_idle_.store(false);
      if (stop_poller_) break;
      l.unlock();
      PollOnce(interval);
      l.lock();
      load_cv_.wait_for(l, std::chrono::nanoseconds(interval), [&] { return stop_poller_; });
    }
  }

  void PollOnce(int64_t interval) {
    std::vector<std::pair<uint16_t, std::string>> where;
    {
      std::lock_guard<std::mutex> l(raw_mu_);
      for (const auto& kv : holder_bits_) {
        const auto it = book_.find(kv.first);
        if (it != book_.end()) where.emplace_back(kv.first, it->second);
      }
    }
    std::vector<std::pair<uint16_t, std::optional<HolderLoad>>> got;
    std::map<uint16_t, std::string> errors;
    {
      std::lock_guard<std::mutex> c(load_call_mu_);
      if (!load_fetcher_) return;
      for (const auto& [id, addr] : where) {
        std::optional<HolderLoad> r;
        try {
          r = load_fetcher_(addr);
        } catch (const std::exception& e) {
          errors[id] = addr + ": " + e.what();
        }
        got.emplace_back(id, r);
        fc_.load_polls.fetch_add(1, std::memory_order_relaxed);
      }
    }
    const int64_t now = SteadyNs();
    std::lock_guard<std::mutex> l(load_mu_);
    for (auto it = loads_.begin(); it != loads_.end();) {  // holders whose bitmap went
      const bool kept = std::any_of(where.begin(), where.end(), [&](const auto& w) { return w.first == it->first; });
      it = kept ? std::next(it) : loads_.erase(it);
    }
    for (const auto& [id, r] : got) {
      LoadSample& ls = loads_[id];
      if (!r) {
        const uint64_t failures = ls.failures + 1;
        if ((failures & (failures - 1)) == 0)
          Log("polling node %u (%llu failed so far): %s", id, static_cast<unsigned long long>(failures),
              errors[id].c_str());
        ls = LoadSample{};
        ls.failures = failures;
        continue;
      }
      ls.valid = ls.at_ns != 0 && r->at_ns > ls.at_ns && r->at_ns - ls.at_ns <= static_cast<uint64_t>(4 * interval) &&
                 r->read_ns >= ls.read_ns;
      if (ls.valid) {
        ls.queue = static_cast<double>(r->read_ns - ls.read_ns) / static_cast<double>(r->at_ns - ls.at_ns);
        ls.got_ns = now;
      }
      ls.at_ns = r->at_ns;
      ls.read_ns = r->read_ns;
    }
  }

  // A request of n vectors to holder, chosen of them through its bitmap, has ended.
  void Unask(uint16_t holder, uint64_t n, uint64_t chosen) {
    std::lock_guard<std::mutex> l(asked_mu_);
    Asked& a = asked_[holder];
    a.all -= n;
    a.chosen -= chosen;
    if (chosen) asked_cv_.notify_all();
  }

  // Whether the raw vector at loc is here: on the SSD, or fetched and in the cache. Both under
  // cache_mu_: the writer marks a vector present before it drops it from the cache, so the two
  // looks cannot both miss one on its way from memory to the SSD.
  bool HeldLocked(uint32_t loc) const { return raw_->Present(loc) || cache_.count(loc) != 0; }
  bool Held(uint32_t loc) const {
    std::lock_guard<std::mutex> l(cache_mu_);
    return HeldLocked(loc);
  }

  // Keeps fetched vectors for the queries and queues them for the SSD; returns how many were
  // new. Past the bound (NodeOptions::fetch_cache_bytes) of queued vectors the fetching query
  // installs them itself: backpressure, so that a slow disk cannot grow the cache without bound.
  // The bound holds a new node's burst of fetches right after a flip: a SATA SSD's writer
  // installed at most 6.6-8.6K 4 KB vectors/s, below what the new owners of the hottest partitions
  // fetched, and a 64 MB bound put those writes on the queries for about 50 s (CloudLab,
  // 2026-11-03/04), where a whole new node's fetches came to 1.35 GB at most. It is set as a share
  // of the node's memory since 2026-11-16, as a write buffer, not a read cache: what it holds is
  // what was fetched and not yet written, whatever the bound. An extra request's vectors
  // (FetchExtra) are always cached: it runs only while half the bound is free (PullExtra).
  size_t Cache(const uint32_t* locs, size_t n, const uint8_t* vecs, bool extra = false) {
    const uint32_t vb = raw_->layout().vec_bytes;
    std::vector<uint32_t> fresh;
    bool full = false;
    {
      std::lock_guard<std::mutex> l(cache_mu_);
      full = !extra && (queued_ + n) * vb > opts_.fetch_cache_bytes;
      if (!full) {
        for (size_t i = 0; i < n; ++i) {
          if (HeldLocked(locs[i])) continue;  // fetched twice: once is enough
          cache_.emplace(locs[i], std::vector<uint8_t>(vecs + i * vb, vecs + (i + 1) * vb));
          fresh.push_back(locs[i]);
        }
        if (!fresh.empty()) {
          queued_ += fresh.size();
          queued_peak_ = std::max(queued_peak_, queued_);
          ++queued_batches_;
          write_queue_.push_back(fresh);
        }
      }
    }
    if (full) {
      Timer t;
      const size_t installed = raw_->Put(locs, n, vecs, RawOrigin::kFetched);
      fc_.sync_installed.fetch_add(installed, std::memory_order_relaxed);
      fc_.sync_us.fetch_add(static_cast<uint64_t>(t.Us()), std::memory_order_relaxed);
      fc_.fetched.fetch_add(installed, std::memory_order_relaxed);
      return installed;
    }
    if (!fresh.empty()) writer_cv_.notify_one();
    fc_.fetched.fetch_add(fresh.size(), std::memory_order_relaxed);
    return fresh.size();
  }

  // The writer: installs queued vectors on the SSD, then drops them from the cache. It takes
  // everything queued (up to kWriteRound vectors) at once, so that the vectors of one page that
  // different queries fetched go out in one page write.
  void WriterLoop() {
    static constexpr size_t kWriteRound = size_t{1} << 16;
    const uint32_t vb = raw_->layout().vec_bytes;
    std::vector<uint32_t> locs;
    std::vector<uint8_t> vecs;
    std::unique_lock<std::mutex> l(cache_mu_);
    for (;;) {
      // Fetched vectors first: the queries that fetched them hold memory until they are written.
      // Inserted ones (U14) only when no fetched one waits, within update_write_bps and not
      // while paused -- except when stopping, which writes everything.
      auto updates_due = [&] {
        return !update_queue_.empty() &&
               (stop_writer_ ||
                (!update_paused_ && std::chrono::steady_clock::now() >= next_update_write_));
      };
      while (!stop_writer_ && write_queue_.empty() && !updates_due()) {
        if (!update_queue_.empty() && !update_paused_)
          writer_cv_.wait_until(l, next_update_write_);
        else
          writer_cv_.wait(l);
      }
      std::deque<std::vector<uint32_t>>* q = nullptr;
      if (!write_queue_.empty())
        q = &write_queue_;
      else if (updates_due())
        q = &update_queue_;
      else
        return;  // stopping, and nothing left to install
      const bool added = q == &update_queue_;
      locs.clear();
      uint64_t batches = 0;
      while (!q->empty() && (locs.empty() || locs.size() + q->front().size() <= kWriteRound)) {
        locs.insert(locs.end(), q->front().begin(), q->front().end());
        q->pop_front();
        ++batches;
      }
      vecs.resize(locs.size() * vb);
      for (size_t i = 0; i < locs.size(); ++i) std::memcpy(vecs.data() + i * vb, cache_.at(locs[i]).data(), vb);
      l.unlock();
      bool ok = true;
      try {
        Timer t;
        const size_t installed =
            raw_->Put(locs.data(), locs.size(), vecs.data(), added ? RawOrigin::kAdded : RawOrigin::kFetched);
        (added ? fc_.added_written : fc_.written).fetch_add(installed, std::memory_order_relaxed);
        fc_.write_us.fetch_add(static_cast<uint64_t>(t.Us()), std::memory_order_relaxed);
      } catch (const std::exception& e) {
        ok = false;  // they stay in the cache, still served from memory
        Log("raw-vector writer: %s", e.what());
      }
      l.lock();
      if (ok)
        for (uint32_t loc : locs) cache_.erase(loc);
      if (added) {
        added_queued_ -= locs.size();
        if (opts_.update_write_bps) {
          const double us = 1e6 * static_cast<double>(locs.size() * vb) / opts_.update_write_bps;
          next_update_write_ = std::chrono::steady_clock::now() +
                               std::chrono::microseconds(static_cast<int64_t>(us));
        }
        room_cv_.notify_all();
      } else {
        queued_ -= locs.size();
        written_batches_ += batches;
        drain_cv_.notify_all();
      }
    }
  }

  // Waits until the vectors queued before the call are on the SSD, not for an empty queue:
  // queries may keep fetching meanwhile. Only for callers that need them there (a settled
  // raw_stats, SearchLocal); INFO, which the metrics poll, does not wait.
  void DrainWrites() const {
    Timer t;
    fc_.drain_calls.fetch_add(1, std::memory_order_relaxed);
    fc_.drain_waiting.fetch_add(1, std::memory_order_relaxed);
    {
      std::unique_lock<std::mutex> l(cache_mu_);
      const uint64_t mine = queued_batches_;
      drain_cv_.wait(l, [&] { return written_batches_ >= mine; });
    }
    fc_.drain_waiting.fetch_sub(1, std::memory_order_relaxed);
    fc_.drain_us.fetch_add(static_cast<uint64_t>(t.Us()), std::memory_order_relaxed);
  }

  // cached: fetched (or inserted) vectors in memory, not on the SSD yet. pending: distinct
  // locations named by resident partitions whose vector is neither here nor fetched -- what the
  // lazy protocol leaves with the old owners until a query needs it. The locations the resident
  // partitions name are collected again only after a load or an eviction (a scan of every
  // resident posting); the count is a word-wise pass over them and the presence bits, outside
  // cache_mu_.
  // The cache is counted by its size, not looked through: INFO is polled for metrics twice a
  // second, and a pass over every cached vector under cache_mu_ held up the queries' presence
  // checks, claims and installs, which take that lock -- 400-540 ms a call with 2.5M cached
  // vectors (Amazon 300M, 4 -> 8 without locality, CloudLab 2026-11-21: re-ranking at a new node
  // 31 -> 290 ms). Its size is the same count but for vectors the SSD holds already and the
  // writer has yet to drop: its own round's for a moment, or one a stream or a drain installed
  // meanwhile. And every cached vector is taken as named: a fetched one was asked for by a
  // posting of a resident list; an inserted one (U14) that waits there before the version naming
  // it is staged makes pending read low by one meanwhile. With nothing fetching, the settle flag
  // first empties the cache of fetched vectors, and both counts are exact.
  void CountCachedAndPending(RawStats* st) const {
    std::lock_guard<std::mutex> l(pending_mu_);
    const uint64_t v = resident_version_.load();
    if (v != named_version_) {
      Timer t;
      std::vector<std::shared_ptr<const ResidentSegment>> segs;
      {
        std::lock_guard<std::mutex> sl(seg_mu_);
        for (const auto& vs : segs_)
          segs.insert(segs.end(), vs.begin(), vs.end());
      }
      named_.assign(CeilDiv(raw_->layout().locations(), 64), 0);
      for (const auto& seg : segs)
        for (uint32_t loc : seg->seg.locs) named_[loc >> 6] |= uint64_t{1} << (loc & 63);
      named_version_ = v;
      fc_.pending_recounts.fetch_add(1, std::memory_order_relaxed);
      fc_.pending_us.fetch_add(static_cast<uint64_t>(t.Us()), std::memory_order_relaxed);
    }
    const uint64_t absent = raw_->CountAbsent(named_);
    uint64_t cached = 0;
    {
      std::lock_guard<std::mutex> cl(cache_mu_);
      cached = cache_.size();
    }
    st->cached = cached;
    st->pending = absent - std::min(absent, cached);
  }

  uint32_t NavigateImpl(const T* q, uint32_t nprobe, uint32_t ef, uint32_t graph, uint32_t* lists) const {
    FUSION_CHECK(nprobe >= 1 && nprobe <= opts_.max_nprobe, "nprobe %u outside [1, %u]", nprobe,
                 opts_.max_nprobe);
    const GraphRef g = Graph(graph);
    // hnswlib searches with width max(ef_, k) and keeps the k best; ef_ is 1 here, so asking
    // for k' = max(ef, nprobe) and keeping the nprobe best equals setEf(ef) + searchKnn(nprobe)
    // (what fusion::Engine does) without mutating shared state.
    const uint32_t width = std::max(ef ? ef : 2 * nprobe, nprobe);
    auto res = g.Search(q, width);
    while (res.size() > nprobe) res.pop();
    const uint32_t n = static_cast<uint32_t>(res.size());
    for (uint32_t i = n; i-- > 0;) {  // max-heap: farthest first -> fill from the back
      lists[i] = static_cast<uint32_t>(res.top().second);
      res.pop();
    }
    return n;
  }

  // Copies the vector IDs of `lists` and the PQ slots of their codes into out_ids/out_slots.
  // Throws NotResidentError if a list's partition is not resident. The segments stay pinned in
  // w.held (the caller's PinScope releases them) so that their codes cannot be freed while the
  // filter reads them.
  uint32_t Gather(Worker& w, const uint32_t* lists, const uint32_t* versions, uint32_t nlists,
                  uint32_t* out_ids, uint32_t* out_slots) {
    FUSION_CHECK(nlists <= opts_.max_nprobe, "%u lists exceed max_nprobe %u", nlists,
                 opts_.max_nprobe);
    w.held.clear();
    w.held.resize(nlists);
    {
      std::lock_guard<std::mutex> l(seg_mu_);
      for (uint32_t i = 0; i < nlists; ++i) {
        w.held[i] = SegmentLocked(PartOf(lists[i]), versions ? &versions[i] : nullptr);
      }
    }
    uint64_t nc = 0;
    for (uint32_t i = 0; i < nlists; ++i) {
      const uint32_t c = lists[i];
      if (!w.held[i]) {
        if (versions)
          throw NotResidentError(StrFormat("list %u: partition %u is not resident at version %u", c,
                                           PartOf(c), versions[i]));
        throw NotResidentError(StrFormat("list %u: partition %u is not resident", c, PartOf(c)));
      }
      const ResidentSegment& rs = *w.held[i];
      uint32_t len = 0;
      const uint32_t* v = rs.seg.Find(c, &len);
      FUSION_CHECK(v != nullptr, "list %u missing from its segment", c);
      FUSION_CHECK(nc + len <= max_candidates_, "gathered IDs exceed max candidates %u",
                   max_candidates_);
      const size_t off = static_cast<size_t>(v - rs.seg.ids.data());
      std::memcpy(out_ids + nc, v, len * sizeof(uint32_t));
      std::memcpy(out_slots + nc, rs.slots.data() + off, len * sizeof(uint32_t));
      nc += len;
    }
    return static_cast<uint32_t>(nc);
  }

  // Destruction runs bottom-up: workers (pins) and resident segments queue their segments on
  // the reclaimer, which frees them while the store is still there; the store's mirror uses
  // the filter, which outlives it.
  NodeOptions opts_;
  // The generation's partition manifest and what comes with it (a full rebuild replaces them,
  // under gen_mu_, which is taken last whenever it nests): the index's vector count, its PQ code
  // file, the assignment rule. The page geometry and the payload never change.
  mutable std::mutex gen_mu_;
  std::shared_ptr<const PartitionManifest> man_;
  std::atomic<uint32_t> generation_{0};
  RawLayout geom_;
  std::string layout_name_, payload_;
  uint32_t dim_ = 0;
  std::atomic<uint64_t> n_{0};  // the index's vectors
  uint64_t ids_ = 0;            // the vector-ID space: n_ and room for inserted vectors
  uint32_t max_list_len_ = 0;  // longest list a request may gather (room for inserts)
  AssignParams assign_;  // the build's, for Assign
  std::unique_ptr<PQCodebook> codebook_;
  uint32_t max_candidates_ = 0;
  std::unique_ptr<hnswlib::SpaceInterface<float>> space_;
  // The navigation graph, at graph_version_, and the patch to the next version if one is staged
  // (U14 major epochs). graph_busy_: being patched or edited in place -- no search of the graph
  // alone may start, and the ones running are waited for (plain_searches_).
  mutable std::mutex graph_mu_;
  std::shared_ptr<HnswIndex> graph_;
  uint32_t graph_version_ = 0;
  std::shared_ptr<const StagedPatch> patch_;
  bool graph_busy_ = false;
  mutable std::atomic<int> plain_searches_{0};
  // Changes with every graph that replaces graph_ and every change of it in place: a transfer in
  // chunks (ReadGraph) checks that its bytes come from one graph, and image_ is made again.
  uint64_t graph_stamp_ = 0;
  mutable std::mutex image_mu_;
  mutable std::shared_ptr<const GraphImage> image_;  // the layout of graph_ for transfers
  mutable uint64_t image_stamp_ = 0;
  std::mutex loader_mu_;
  std::unique_ptr<GraphLoader> loader_;  // a graph being received (PutGraph)
  std::atomic<const ListMap*> lists_{nullptr};
  std::vector<std::unique_ptr<ListMap>> list_maps_;  // under gen_mu_: every map published
  std::shared_ptr<ReadOnlyFile> pq_file_;            // under gen_mu_; null until PQFile opens it
  std::string pq_path_;                              // the index's pq_codes.bin
  uint32_t codebook_crc_ = 0;  // of the codebook's centroids: a PQ snapshot of another is refused
  std::unique_ptr<FilterBackend> filter_;
  std::unique_ptr<PQStore> store_;
  std::unique_ptr<Reclaimer> reclaimer_;
  mutable std::mutex seg_mu_;
  // Per partition, its resident versions, ascending (guarded by seg_mu_).
  std::vector<std::vector<std::shared_ptr<const ResidentSegment>>> segs_;
  std::atomic<uint64_t> seg_stamp_{0};  // the last load's stamp
  // Segments coming from their owners (PutSegment), until InstallSegment loads them.
  std::mutex recv_mu_;
  std::map<SegmentKey, std::shared_ptr<SegmentLoader>> received_;

  // Partition p at *version, or at its newest version if version is null; null if not
  // resident. seg_mu_ must be held.
  std::shared_ptr<const ResidentSegment> SegmentLocked(uint32_t p, const uint32_t* version) const {
    if (p >= segs_.size()) return nullptr;
    const auto& vs = segs_[p];
    if (vs.empty()) return nullptr;
    if (!version) return vs.back();
    for (const auto& s : vs)
      if (s->version == *version) return s;
    return nullptr;
  }
  std::unique_ptr<ReadBudget> budget_;  // before raw_ and workers_, which charge it
  std::unique_ptr<RawStore> raw_;
  std::string index_pages_path_;
  std::mutex index_pages_mu_;
  std::unique_ptr<ReadOnlyFile> index_pages_;  // bootstrap only (IndexPages)
  // Where the holders that postings record are: this node's ID and its peers' addresses
  // (SetNodes), and how to fetch from them.
  mutable std::mutex raw_mu_;
  std::atomic<uint16_t> self_id_{kNoHolder};
  std::unordered_map<uint16_t, std::string> book_;
  // Other holders (lazy-balanced, LoadHolderBitmaps): the presence bitmaps of other data nodes,
  // read from them, by node ID; and how to read them.
  std::unordered_map<uint16_t, std::shared_ptr<const std::vector<uint64_t>>> holder_bits_;
  BitmapFetcher bitmap_fetcher_;
  // The choice by load (LoadHolderBitmaps by_load, protocol lazy-balanced-global): each holder's
  // last two polls, as the poller keeps them (under load_mu_), and the poller itself, which polls
  // while this node fetches -- AssignHolders marks each call that has a choice to make (last_fetch_ns_)
  // -- and sleeps from ten intervals after the last one, so that a node done fetching asks nothing
  // of the holders until it fetches again. A poll that fails leaves that holder without one.
  struct LoadSample {
    uint64_t at_ns = 0, read_ns = 0;  // the holder's last reply (its clock)
    double queue = 0;                 // its mean reads in flight between its last two replies
    bool valid = false;               // queue is set: the two replies were at most 4 intervals apart
    int64_t got_ns = 0;               // when queue was set (this node's clock)
    uint64_t failures = 0;            // polls of it that failed (logged at powers of two)
  };
  std::atomic<bool> by_load_{false};
  std::mutex load_call_mu_;  // held while polling, so that SetLoadFetcher waits for the poll
  LoadFetcher load_fetcher_;
  std::mutex load_mu_;
  std::condition_variable load_cv_;  // fetching again, or stopping
  std::unordered_map<uint16_t, LoadSample> loads_;
  std::atomic<int64_t> last_fetch_ns_{0};
  std::atomic<bool> poller_idle_{false};
  bool stop_poller_ = false;
  std::thread load_poller_;
  // The vectors this node has asked of each holder and not received yet, by node ID: how far
  // behind that holder is. `chosen` counts those asked through a bitmap, which RawHeldByStream
  // waits for before the holder leaves. Under asked_mu_.
  struct Asked {
    uint64_t all = 0, chosen = 0;
  };
  std::mutex asked_mu_;
  std::condition_variable asked_cv_;  // a holder's chosen count went down
  std::unordered_map<uint16_t, Asked> asked_;
  // Fetches in flight, by location (under cache_mu_): a query that misses a vector another one
  // is fetching waits for that fetch.
  std::unordered_map<uint32_t, std::shared_ptr<InFlight>> inflight_;
  std::condition_variable inflight_cv_;
  std::atomic<uint64_t> resident_version_{1};  // bumped by loads and evictions (PendingCount)
  // Raw vectors fetched on demand that are not on the SSD yet. Queries use them from here and
  // the writer installs them in the background: the query that fetched a vector does not wait
  // for the write, nor for reading it back (a page read right after its vectors were written
  // also pays their write-back). A vector leaves the cache only once it is present, under
  // cache_mu_, so a lookup under the lock finds it in one place or the other.
  mutable std::mutex cache_mu_;
  mutable std::condition_variable writer_cv_;  // queue not empty, or stopping
  mutable std::condition_variable drain_cv_;   // batches written (DrainWrites)
  std::unordered_map<uint32_t, std::vector<uint8_t>> cache_;
  std::deque<std::vector<uint32_t>> write_queue_;  // batches of cached locations to install
  size_t queued_ = 0;                              // locations in write_queue_
  size_t queued_peak_ = 0;
  uint64_t queued_batches_ = 0, written_batches_ = 0;  // tickets: DrainWrites waits for its own
  // Inserted vectors (U14): cached like fetched ones, queued apart and written last.
  mutable std::condition_variable room_cv_;  // inserted vectors written (RawAdd backpressure)
  std::deque<std::vector<uint32_t>> update_queue_;
  size_t added_queued_ = 0;  // locations in update_queue_
  bool update_paused_ = false;
  std::chrono::steady_clock::time_point next_update_write_{};  // update_write_bps
  struct FetchCounters {  // fetch_stats
    std::atomic<uint64_t> fetched{0}, fetch_calls{0}, coalesced{0}, fetch_us{0}, rerouted{0}, written{0}, write_us{0},
        sync_installed{0}, sync_us{0}, drain_calls{0}, drain_waiting{0}, drain_us{0},
        rerank_disk{0}, rerank_mem{0}, pending_recounts{0}, pending_us{0}, added{0},
        added_written{0}, added_wait_us{0}, extra_queued{0}, extra_dropped{0}, extra_requests{0},
        extra_failed{0}, extra_fetched{0}, extra_us{0}, extra_refills{0}, extra_wait_us{0}, load_polls{0},
        load_calls{0};
  };
  mutable FetchCounters fc_;
  bool stop_writer_ = false;
  std::thread writer_;
  // FetchExtra (SetFetchExtra): the requests that follow queries' fetches, and their worker.
  // extra_n_ is read without the lock on every fetch: 0 costs a query nothing.
  std::atomic<uint32_t> extra_n_{0};
  std::mutex extra_mu_;
  std::condition_variable extra_cv_;       // a request queued, or stopping
  std::condition_variable extra_idle_cv_;  // the request in flight ended
  std::vector<uint16_t> extra_from_;       // sorted; empty: every holder
  std::deque<ExtraRequest> extra_queue_;
  bool extra_busy_ = false;
  bool stop_extra_ = false;
  // A task migration's (refill > 0): the size of the worker's own requests, whether every holder
  // of extra_from_ is done, and each holder's place in the resident postings (FillFromCursor) --
  // the worker's alone, and SetFetchExtra's while it is idle.
  std::atomic<uint32_t> extra_refill_{0};
  std::atomic<bool> extra_done_{false};
  struct ExtraCursor {
    uint32_t p = 0;      // partition
    uint64_t j = 0;      // posting in its newest version
    bool found = false;  // this pass met a posting naming the holder whose vector was missing
    bool done = false;   // a whole pass met none
  };
  std::map<uint16_t, ExtraCursor> extra_cursors_;
  size_t extra_rr_ = 0;  // the next holder's turn for a request of the worker's own
  std::thread extra_worker_;
  mutable std::mutex pending_mu_;
  mutable uint64_t named_version_ = 0;
  mutable std::vector<uint64_t> named_;  // locations the resident partitions name (a bit each)
  RawFetcher fetcher_;
  // The Remote baseline (NodeOptions::raw_remote): how raw vectors come from the remote tier (under
  // raw_mu_), and the reads (remote_stats).
  RemoteFetcher remote_fetcher_;
  struct RemoteCounters {
    std::atomic<uint64_t> calls{0}, vectors{0}, requests{0}, us{0}, failed{0};
  };
  RemoteCounters rc_;
  mutable std::mutex from_mu_;
  std::map<uint16_t, FetchStats::From> from_;  // FetchFrom: what came from each peer
  std::vector<std::unique_ptr<Worker>> workers_;
};

// A holder's refs as RawRefs, sorted by location (each location comes once).
RawRefs Sorted(uint16_t holder, std::vector<std::pair<uint32_t, uint32_t>> refs) {
  std::sort(refs.begin(), refs.end());
  RawRefs g;
  g.holder = holder;
  g.locs.reserve(refs.size());
  g.lists.reserve(refs.size());
  for (const auto& [loc, list] : refs) {
    g.locs.push_back(loc);
    g.lists.push_back(list);
  }
  return g;
}

}  // namespace

std::vector<std::vector<uint32_t>> NodeEngine::PQMissing(const std::vector<std::vector<SegmentKey>>& groups) {
  std::vector<std::vector<uint32_t>> out(groups.size());
  PQMissingStream(groups, [&](size_t g, const uint32_t* ids, size_t n) { out[g].insert(out[g].end(), ids, ids + n); });
  for (auto& ids : out) std::sort(ids.begin(), ids.end());
  return out;
}

std::vector<RawRefs> NodeEngine::RawMissing(const std::vector<uint32_t>& partitions) {
  std::map<uint16_t, std::vector<std::pair<uint32_t, uint32_t>>> by;
  RawMissingStream(partitions, [&](const std::vector<RawRef>& refs) {
    for (const RawRef& r : refs) by[r.holder].emplace_back(r.loc, r.list);
  });
  std::vector<RawRefs> out;
  for (auto& [holder, refs] : by) out.push_back(Sorted(holder, std::move(refs)));
  return out;
}

HeldBy NodeEngine::RawHeldBy(uint16_t holder) {
  std::vector<std::pair<uint32_t, uint32_t>> refs;
  HeldBy out;
  out.repointed = RawHeldByStream(holder, [&](const std::vector<RawRef>& chunk) {
    for (const RawRef& r : chunk) refs.emplace_back(r.loc, r.list);
  });
  out.missing = Sorted(holder, std::move(refs));
  return out;
}

std::unique_ptr<NodeEngine> NodeEngine::Open(const NodeOptions& opts) {
  IndexMeta meta = IndexMeta::Load(JoinPath(opts.index_dir, files::kMeta));
  PartitionManifest man = PartitionManifest::Load(opts.partitions_dir);
  const DType dt = ParseDType(meta.Get("dtype"));
  return DispatchDType(dt, [&](auto tag) -> std::unique_ptr<NodeEngine> {
    using T = decltype(tag);
    return std::make_unique<NodeEngineImpl<T>>(opts, meta, man);
  });
}

}  // namespace fusion
