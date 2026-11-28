// Data-node engine for the regional tier (rtier).
//
// Same three tiers as fusion::Engine, with these differences:
//   * posting lists are held per partition, and partitions can be loaded and evicted while
//     queries run (the placement changes during reconfiguration). A partition may be resident
//     at several versions at once: the epoch table names the version of each partition a query
//     sees, and FILTER and RERANK say which one they mean, so that an update batch (U14) can
//     stage a partition's next lists while queries of the current epoch still read the old ones.
//     Without updates every partition stays at version 0;
//   * PQ codes (the GPU tier) are node-level: the node holds exactly one copy of the code of
//     every vector named by its resident posting lists, however many lists or partitions name
//     it (fusion/pq_store.h; the decided part of design question U1). A partition's codes come
//     from peers (PQPut, deduplicated with PQMissing beforehand) or, when bootstrapping, from the
//     index's pq_codes.bin. Codes of a partition that moves away stay as a cache (the dataset is
//     static): they are dropped only to make room for a later staging;
//   * raw vectors (the SSD tier) are node-level too: the node holds a sparse copy of the index's
//     page file, the vectors named by the partitions it has held, at their canonical locations
//     (fusion/raw_store.h, the decided part of U1). A partition that arrives by migration goes
//     online without them (U9): RERANK fetches the ones a query needs on demand, and only those,
//     from the holder each posting records -- the rest stay where they are, since no node drops a
//     vector it has held (the lazy-stream baseline streams them in too: RawMissing, RawPull).
//     There is no vector -> page map: the posting lists carry each vector's location and the
//     node that holds it (its holder: this node, or a peer), so a missing vector is one hop away.
//     A node of the Remote baseline (NodeOptions::raw_remote) holds none: it reads every one a
//     re-ranking needs from the remote raw-vector tier (fusion/raw_remote.h) and keeps none;
//   * the query pipeline is exposed as primitives, so that the Go aggregator can spread one
//     query over several nodes:
//       Navigate    navigation graph -> the query's top-m list IDs        (needs the graph)
//       Filter      given list IDs   -> PQ top-n (id, PQ distance)        (lists must be resident)
//       Rerank      given vector IDs -> exact top-k (id, distance)        (raw vectors; fetched
//                                                                          first if missing)
//       SearchLocal all of the above on this node (single-node baseline and correctness oracle)
//
// The navigation graph is large (tens of GB at billion scale). It can be loaded after startup
// (LoadGraph), so a new node can join as a data node before its graph is staged. A node holds it
// once: a major epoch (U14) changes it by a patch staged next to it and merged in place later
// (fusion/graph_patch.h), and the graph is loaded with headroom for the heads patches add.
//
// A full rebuild (U14) moves a node, once it holds no partition, to another generation of the
// index (SwitchGeneration): new lists, partitions and graph, built outside the system with the
// same codebook, vector IDs and raw-vector locations -- so the PQ codes and raw vectors the node
// holds stay valid and are reused, and the node never holds two generations' lists or graphs.
//
// Every result list is ordered by (distance, id): results do not depend on the order in which
// candidates were produced, which is what lets rtier compare distributed and single-node runs.
#pragma once

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fusion/common.h"
#include "fusion/engine.h"
#include "fusion/page_reader.h"
#include "fusion/partition.h"
#include "fusion/pq_store.h"
#include "fusion/raw_store.h"
#include "fusion/read_budget.h"
#include "fusion/rerank.h"

namespace fusion {

// Thrown when a request names a list whose partition is not resident on this node.
class NotResidentError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};
// Thrown when Navigate / SearchLocal run before the navigation graph is loaded.
class NoGraphError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct NodeOptions {
  std::string index_dir;       // index built by fusion_build (codebook, graph; codes and pages
                               // are read only to bootstrap partitions, when first needed)
  std::string partitions_dir;  // written by rtier_segment (manifest, list_part.bin, segments)
  std::string layout;          // "" = the manifest's (the page layout its locations refer to)
  std::string raw_file;        // this node's raw vectors; "" = an anonymous temporary file
  bool raw_reuse = false;      // open raw_file as it is, with the presence bits RawSave wrote
                               // next to it (a warmup snapshot's copy), instead of empty
  std::string pq_file;         // PQ codes PQSave wrote (a warmup snapshot's), installed at
                               // startup: the bootstrap then reads none from pq_codes.bin; ""
                               // = none
  FilterDevice device = FilterDevice::kCpu;
  int num_workers = 2;
  uint32_t max_nprobe = 256;   // largest m per request
  uint32_t max_rerank = 1000;  // largest n (Filter top-n, Rerank input) per request
  uint64_t pq_capacity = 0;    // PQ codes this node may hold (its HBM budget); 0 = all vectors
  IoBackend io = IoBackend::kAuto;
  bool direct_io = true;
  uint32_t io_depth = 64;
  int gpu_device = 0;
  bool peer_reads_first = false;  // the reads served to peers go first (fusion/read_budget.h)
  bool own_reads_first = false;   // the node's own reads go first, the peers' get what is left
  uint64_t read_iops = 0;      // device reads per second this node may issue (fusion/read_budget.h,
                               // for several nodes on one SSD without cgroups); 0 = no budget
  // Room for inserted vectors (U14). IDs and raw-vector locations are only ever appended, so
  // both spaces are sized at startup with headroom: the vector IDs (0 = the index's vectors)
  // and the page file's pages (0 = the index's pages).
  uint64_t max_vectors = 0;
  uint64_t max_pages = 0;
  // Inserted vectors wait in memory, served from there, until the writer puts them on the SSD
  // after the vectors fetched for queries; RawAdd blocks while more than this many bytes wait.
  uint64_t update_buffer_bytes = 256ull << 20;
  uint64_t update_write_bps = 0;  // bytes/s the writer spends on inserted vectors; 0 = no limit
  // The fetch cache's bound: raw vectors fetched for queries that may wait in memory for the
  // writer. Past it the fetching query installs its own, so that a disk slower than the fetches
  // cannot grow the cache without end. rtier_node sets it as a share of the memory the node may
  // use (--fetch-cache-share, an experiment's "FetchCacheShare"), so that one setting fits
  // every machine; 2 GB without one.
  uint64_t fetch_cache_bytes = 2ull << 30;
  // Protocol lazy-balanced-global: how often a node that is fetching polls the holders whose
  // bitmaps it holds (LoadHolderBitmaps by load).
  uint32_t holder_load_ms = 100;
  // The read cache of raw-vector pages in front of the raw store (fusion/raw_cache.h): what it may
  // hold, 0 = none. rtier_node sizes it as a share of the memory the node may use, none unless
  // told (--raw-cache-share, an experiment's "RawCacheShare").
  uint64_t raw_cache_bytes = 0;
  // The Remote baseline (protocol "remote"): the nodes of the remote raw-vector tier
  // (rtier_rawstore), in the order fusion/raw_remote.h numbers them. Every raw vector a
  // re-ranking needs is read from there, by location, and none is kept on this node, not even in
  // a read cache (raw_cache_bytes does not apply): a bootstrap copies none from the index's page
  // file, which the node never opens, and no posting names a holder. Such a node takes no raw
  // vectors (streams, drains, inserts). Empty: the node's own raw store.
  std::vector<std::string> raw_remote;
  // Longest posting list a request may gather (0 = the manifest's): inserts make lists longer,
  // and without max_candidates the filter's candidate buffers are sized by it.
  uint32_t max_list_len = 0;
  // The filter's candidate buffers, in postings per request, for lists that never change: the
  // postings of the max_nprobe longest lists (rtier-client max-candidates), since a request
  // names each of its lists once; at most max_nprobe * max_list_len. 0 = max_nprobe *
  // max_list_len, room for any list to grow to max_list_len (U14 inserts). With it the node
  // takes no update batch, and a generation switch must say what the generation's lists need.
  uint32_t max_candidates = 0;
  // Room for the heads and lists that major epochs add (U14), as a fraction of the build's: the
  // graph is loaded with capacity for that many more elements, and list IDs up to the same
  // number are accepted.
  double graph_headroom = 0.2;
  // PQFromIndex reads pq_codes.bin in stretches of at most this many bytes (tests make them small).
  uint64_t pq_read_bytes = 16ull << 20;
};

// Navigate's graph version: the newest the node has (a staged patch's, else the graph's).
constexpr uint32_t kNewestGraph = 0xFFFFFFFFu;

// One partition of a StageVersions call: its next version is built from `base`.
struct VersionStage {
  uint32_t partition = 0;
  uint32_t base = 0;
  uint32_t next = 0;
};

struct StageResult {
  uint32_t partition = 0;
  bool changed = false;  // false: nothing named it, no version was installed
  uint64_t added = 0;    // postings added and removed
  uint64_t removed = 0;
  // (list, postings) of every list of the next version whose length changed, and of every list
  // it creates: what decides the next major epoch (U14).
  std::vector<std::pair<uint32_t, uint32_t>> lengths;
};

// What StageVersions changes besides the base lists (parallel arrays; null when empty).
struct VersionEdits {
  // Postings to add: lists[i] gets (ids[i], locs[i]). holders[i] is the node that holds the
  // vector when it is not here (a posting that moves between owners: fetched from there when a
  // query needs it); kNoHolder, or this node's ID, means it must be here. holders may be null.
  const uint32_t* lists = nullptr;
  const uint32_t* ids = nullptr;
  const uint32_t* locs = nullptr;
  const uint16_t* holders = nullptr;
  size_t nadds = 0;
  // Vector IDs deleted from every list.
  const uint32_t* deleted = nullptr;
  size_t ndeleted = 0;
  // Lists the next version creates (a major epoch's split children), with their partitions.
  const uint32_t* created = nullptr;
  const uint32_t* created_parts = nullptr;
  size_t ncreated = 0;
  // Lists the next version no longer has (a split parent, a merged list), postings and all.
  const uint32_t* removed = nullptr;
  size_t nremoved = 0;
};

// One posting list as its owner holds it (GetList): every posting's holder, this node by its ID
// for the vectors it holds.
struct ListPostings {
  std::vector<uint32_t> ids;
  std::vector<uint32_t> locs;
  std::vector<uint16_t> holders;
};

struct GraphState {
  bool loaded = false;
  uint32_t version = 0;   // the version of the graph's bytes
  uint32_t patch = 0;     // the staged patch's version (0: none)
  uint64_t count = 0;     // elements (heads)
  uint64_t capacity = 0;  // room for elements
  uint64_t deleted = 0;   // marked deleted (removed heads stay as routing points)
};

// Where LoadPartition takes what the node does not hold yet.
enum class PQSource {
  // Migration: PQ codes must have been installed with PQPut (else PQMissingError); raw vectors
  // come later, from the raw peer (see LoadPartition).
  kPresent,
  // Bootstrap (the initial deployment, --load): PQ codes and raw vectors are copied from the
  // index's pq_codes.bin and vectors_<layout>.bin -- those the node lacks: none of the codes
  // after PQFromIndex or that a snapshot restored (pq_file), none of the vectors a snapshot
  // restored (raw_reuse). Each file is opened when a code or vector is first read from it.
  kIndex,
  // A generation's partitions after a full rebuild (U14): the codes the node lacks are copied
  // from the generation's pq_codes.bin (one codebook: the same codes), and raw vectors come from
  // the holders the postings record, as with kPresent.
  kGenIndex,
};

struct PQPutResult {
  uint64_t installed = 0;  // new codes (vectors)
  uint64_t skipped = 0;    // already held (or repeated in the batch)
};
using RawPutResult = PQPutResult;

// Fetches n raw vectors (vec_bytes each, in the order of locs) from the data node at `peer`,
// which holds them, into out. Throws on failure. The node server installs one (the peer's
// RAW_GET).
using RawFetcher = std::function<void(const std::string& peer, const uint32_t* locs, size_t n,
                                      uint8_t* out)>;
// Reads the presence bitmap of the data node at `peer` (its RAW_BITMAP: one bit per location,
// 64 per word). Throws on failure. The node server installs one.
using BitmapFetcher = std::function<std::vector<uint64_t>(const std::string& peer)>;
// How busy a data node's device is, as another node polls it (its HOLDER_LOAD: ReadBudgetStats'
// at_ns, read_ns and in_flight). Between two polls, the growth of read_ns over that of at_ns is
// the mean number of reads it had in flight.
struct HolderLoad {
  uint64_t at_ns = 0, read_ns = 0, in_flight = 0;
};
// Polls the data node at `peer` (its HOLDER_LOAD). Throws on failure. The node server installs one.
using LoadFetcher = std::function<HolderLoad(const std::string& peer)>;

// The Remote baseline (NodeOptions::raw_remote): a request to a node of the remote raw-vector tier
// at addr, for the n raw vectors at locs, into out (vec_bytes each, in order).
struct RemoteRequest {
  const std::string* addr = nullptr;
  const uint32_t* locs = nullptr;
  size_t n = 0;
  uint8_t* out = nullptr;
};
// Sends the requests of one re-ranking, at most one per node, every one before it waits for any
// reply, so that the re-ranking waits for its slowest node rather than for their sum; throws on
// any failure. The node server installs one (the tier's RAW_GET).
using RemoteFetcher = std::function<void(const std::vector<RemoteRequest>& reqs)>;

// The Remote baseline's reads (NodeOptions::raw_remote), cumulative; a call that failed counts in
// failed alone.
struct RemoteStats {
  uint64_t nodes = 0;     // the remote tier's nodes (0: the node reads its own raw store)
  uint64_t calls = 0;     // re-rankings (RERANK, SEARCH_LOCAL)
  uint64_t vectors = 0;   // the raw vectors they read: their candidates'
  uint64_t requests = 0;  // requests sent to the tier's nodes
  uint64_t us = 0;        // time the calls waited for them
  uint64_t failed = 0;    // calls whose requests failed
};

// Raw-vector locations held by one node, each with a posting list here that names it
// (parallel arrays).
struct RawRefs {
  uint16_t holder = kNoHolder;
  std::vector<uint32_t> locs;
  std::vector<uint32_t> lists;
};

// One raw vector to bring: its location, the node holding it and a posting list here that names
// it -- an entry of a streamed listing (RawMissingStream, RawHeldByStream).
struct RawRef {
  uint16_t holder = kNoHolder;
  uint32_t loc = 0;
  uint32_t list = 0;
};
using RawSink = std::function<void(const std::vector<RawRef>& refs)>;

// What RawHeldBy found: postings that named the node and whose vector is here now (they name
// this node from now on), and the ones whose vector must be pulled from it.
struct HeldBy {
  uint64_t repointed = 0;
  RawRefs missing;
};

struct FilterStats {
  uint32_t lists = 0;
  uint32_t gathered = 0;  // vector IDs gathered, replicas included
  uint32_t unique = 0;    // distinct IDs scored with PQ
};

// The on-demand fetch path (U9) as the node's stats log samples it: read without waiting for
// the writer, so that a sample shows what queries and the writer are doing while it runs.
// Cumulative, except the ones marked "now".
struct FetchStats {
  uint64_t present = 0;          // now: raw vectors on the SSD
  uint64_t cached = 0;           // now: fetched, not on the SSD yet (served from memory)
  uint64_t queued = 0;           // now: of those, waiting for the writer
  uint64_t queued_peak = 0;
  uint64_t cache_bound = 0;      // the bound on queued, in bytes (NodeOptions::fetch_cache_bytes)
  uint64_t fetched = 0;          // new vectors fetched from peers
  uint64_t fetch_calls = 0;      // calls that missed a vector, fetching it or waiting for another
                                 // fetch of it (RERANK, SEARCH_LOCAL)
  uint64_t coalesced = 0;        // missing vectors a query or a pull (RawPull) waited for instead of
                                 // fetching: another query or pull was fetching them
  uint64_t fetch_us = 0;         // time those callers waited for them, backpressure included
  uint64_t rerouted = 0;         // of fetched, asked of another holder than the one their posting
                                 // records, which had more of this node's fetches in flight
                                 // (LoadHolderBitmaps)
  uint64_t holder_bitmaps = 0;   // now: other nodes' presence bitmaps held (LoadHolderBitmaps)
  uint64_t load_polls = 0;       // holders polled (HOLDER_LOAD), by load only
  uint64_t load_calls = 0;       // fetch calls whose choice went by the holders' polled reads
  uint64_t written = 0;          // installed on the SSD by the writer
  uint64_t write_batches = 0;
  uint64_t write_us = 0;         // writer time in RawStore::Put
  uint64_t sync_installed = 0;   // installed by the fetching caller itself (queue full)
  uint64_t sync_us = 0;
  uint64_t drain_calls = 0;      // DrainWrites calls
  uint64_t drain_waiting = 0;    // now: callers in DrainWrites
  uint64_t drain_us = 0;
  uint64_t rerank_disk = 0;      // RERANK candidates read from the SSD
  uint64_t rerank_mem = 0;       // RERANK candidates re-ranked from memory
  uint64_t added = 0;            // inserted vectors received (RawAdd, U14)
  uint64_t added_queued = 0;     // now: of those, not on the SSD yet (served from memory)
  uint64_t added_written = 0;    // installed on the SSD by the writer
  uint64_t added_wait_us = 0;    // time RawAdd callers waited for room in the buffer
  uint64_t pending_recounts = 0; // scans of the resident postings for the pending count
  uint64_t pending_us = 0;
  uint64_t extra = 0;            // now: vectors each extra request may bring (SetFetchExtra; 0 = off)
  uint64_t extra_queued = 0;     // extra requests queued, one per query and holder
  uint64_t extra_dropped = 0;    // of those, dropped: the queue was full, or the fetch cache was half
                                 // full when their turn came
  uint64_t extra_requests = 0;   // extra requests sent to holders
  uint64_t extra_failed = 0;     // of those, failed
  uint64_t extra_fetched = 0;    // vectors they brought (in fetched too)
  uint64_t extra_us = 0;         // time the extras' worker spent on them
  // A task migration's (SetFetchExtra with refill): the vectors a request the worker sends on its
  // own may bring (now; 0: none), those requests, the time the worker waited for room in the fetch
  // cache, and whether no posting here names a holder of `from` any more (now: 1 = done).
  uint64_t extra_refill = 0;
  uint64_t extra_refills = 0;
  uint64_t extra_wait_us = 0;
  uint64_t extra_done = 0;
  // Raw vectors that came from each peer, by what asked for them: a query's fetch (RERANK,
  // SEARCH_LOCAL), a pull (RawPull: a stream's or a drain's) or an extra request (FetchExtra). A
  // transfer between data nodes is counted once, here at the node that receives it, so the nodes'
  // counts together give who sent how much to whom (a scale-out's old -> new nodes).
  struct From {
    uint16_t node = 0;  // the peer's node ID
    uint64_t query = 0, pull = 0, extra = 0;
  };
  std::vector<From> from;  // ascending node IDs
};

class NodeEngine {
 public:
  static std::unique_ptr<NodeEngine> Open(const NodeOptions& opts);
  virtual ~NodeEngine() = default;

  // Staging. LoadGraph/LoadPartition may run concurrently with queries. LoadGraph loads the
  // build's graph (version 0) with room for graph_headroom more elements.
  virtual void LoadGraph(const std::string& path) = 0;
  // A graph transfer between entries, from memory to memory (U16, fusion/graph_image.h). The
  // source: bytes [off, off + n) of its graph at `version` in hnswlib's index format, fewer at
  // the end; returns the format's size, and *stamp, which changes whenever this node's graph
  // does, so that a transfer in chunks can tell its bytes all come from one graph.
  // NotResidentError if the graph is not at `version` here, or only through a staged patch (a
  // transfer sends a merged graph).
  virtual uint64_t ReadGraph(uint32_t version, uint64_t off, size_t n, std::vector<uint8_t>* out,
                             uint64_t* stamp) const = 0;
  // The destination: the next bytes of a graph in that format, built as they arrive; off 0
  // starts a new one and drops a partial one (with n = 0, only drops it). Returns the bytes in.
  virtual uint64_t PutGraph(uint64_t off, const uint8_t* p, size_t n) = 0;
  // Once all `size` bytes are in, the graph they make replaces this node's, at `version`, with
  // room for graph_headroom more elements as LoadGraph's.
  virtual void InstallGraph(uint32_t version, uint64_t size) = 0;
  // Full rebuild (U14): moves the node to `generation`, the index at index_dir (fusion_build's
  // output) partitioned as in partitions_dir (rtier_segment's). The node must hold no partition;
  // its graph and a staged patch are dropped, and the generation's manifest, PQ code file and
  // assignment rule replace the current ones -- the PQ codes and raw vectors stay. Refused, with
  // nothing changed, unless the generation has the same codebook, dimensions and page geometry
  // and its lists fit max_list_len and the candidate buffers. max_candidates is the postings
  // the generation's max_nprobe longest lists hold (0 = not given): a node whose buffers were
  // sized for its lists (NodeOptions::max_candidates) needs it, since it sees none of the
  // generation's lists before they arrive.
  virtual void SwitchGeneration(uint32_t generation, const std::string& index_dir,
                                const std::string& partitions_dir, uint32_t max_candidates) = 0;
  void SwitchGeneration(uint32_t generation, const std::string& index_dir, const std::string& partitions_dir) {
    SwitchGeneration(generation, index_dir, partitions_dir, 0);
  }
  virtual uint32_t generation() const = 0;
  virtual bool has_graph() const = 0;
  virtual GraphState graph_state() const = 0;

  // Graph patches (U14 major epochs, fusion/graph_patch.h). StageGraphPatch stages a patch from
  // the graph's version to the next one next to the graph, which it leaves alone: Navigate of the
  // next version searches through the patch, Navigate of the current one the graph alone. A
  // patch staged again replaces the staged one.
  virtual void StageGraphPatch(const uint8_t* patch, size_t n) = 0;
  // Merges the staged patch of `version` into the graph in place, once no search of the version
  // before it can come any more (the grace period): searches through the patch go on meanwhile,
  // and searches of the old version are refused from then on. A no-op if the graph is at
  // `version` already.
  virtual void MergeGraphPatch(uint32_t version) = 0;
  // Unstages the patch of `version`; false if it was not staged.
  virtual bool DropGraphPatch(uint32_t version) = 0;
  // The router's side (the update controller's own node, which holds the authoritative graph and
  // stages no patch): inserts the heads `labels` (list IDs; vecs: dim() elements of dtype() each)
  // and marks the heads `deleted` deleted -- they stay as routing points, never a result -- then
  // returns the patch from the graph's version to `version` (the next one). Refused, with
  // nothing changed, if the graph has no room left (graph_headroom), a label exists, or a
  // deleted head is unknown or deleted already.
  virtual std::vector<uint8_t> EditGraph(uint32_t version, const uint32_t* labels, const void* vecs,
                                         uint32_t nnew, const uint32_t* deleted, uint32_t ndeleted) = 0;
  // The router's decisions for a major epoch, on PQ codes (pq_m() bytes each), so that no raw
  // vector is read. SplitCodes: a balanced 2-means of n codes (n >= 2); side[i] is 0 or 1, and
  // heads[s] the index of the member closest to side s's mean, the child's head as the build
  // chooses heads. NearestHeads: the nearest head of each code on the graph (deleted heads are
  // never a result), searched with width ef.
  virtual void SplitCodes(const uint8_t* codes, uint32_t n, uint8_t* side, uint32_t heads[2]) const = 0;
  virtual void NearestHeads(const uint8_t* codes, uint32_t n, uint32_t ef, uint32_t* lists) const = 0;
  // Loads version `version` of partition p's posting lists from a segment file, replacing that
  // version if it is resident; the partition's other versions stay. Every vector they name must
  // end up with a PQ code on this node (see PQSource); the partition's postings then hold
  // references on those codes.
  // Raw vectors: every key (list, vector) has one current holder. With kIndex the node copies
  // them all and holds them. With kPresent, a vector not on the node is fetched, when a query
  // needs it, from the holder its posting records (partition.h). fallback_holder stands in for
  // postings that record none (a version-2 segment, or one rtier_segment wrote); a vector
  // missing here with no holder at all is a RawMissingError.
  virtual void LoadPartition(uint32_t partition, const std::string& segment_path, PQSource pq,
                             uint32_t version = 0, uint16_t fallback_holder = kNoHolder) = 0;
  // A partition moving between data nodes, from memory to memory as the graph does (the segment
  // image, partition.h). The owner: bytes [off, off + n) of the image of its resident version
  // `version` of partition p, fewer at the end, every posting with its current holder -- this
  // node (SetNodes) for the vectors it holds, the recorded one for the others; returns the
  // image's size, and *stamp, which differs for each segment loaded or built, so that a
  // transfer in chunks can tell its bytes all come from one. NotResidentError if that version
  // is not here.
  virtual uint64_t ReadSegment(uint32_t partition, uint32_t version, uint64_t off, size_t n,
                               std::vector<uint8_t>* out, uint64_t* stamp) const = 0;
  // The next owner: the next bytes of that version's image, built into a received segment as
  // they arrive; off 0 starts it again (with n = 0, only drops it). Returns the bytes in. A
  // received segment is not resident: PQMissing lists the codes it needs, InstallSegment loads
  // it, EvictPartition drops it.
  virtual uint64_t PutSegment(uint32_t partition, uint32_t version, uint64_t off, const uint8_t* p,
                              size_t n) = 0;
  // Loads the received segment of version `version` of partition p, whole, as LoadPartition
  // with kPresent would (every PQ code it needs must be here); the received copy becomes the
  // resident one. On failure (PQMissingError: a code gone since it was listed) it stays
  // received, for another try.
  virtual void InstallSegment(uint32_t partition, uint32_t version) = 0;
  // Evicts every version of the partition; returns false if none was resident. Queries already
  // holding the partition finish on the old copy; its PQ references are dropped when the last
  // one lets go of it. Its codes stay on the node (cached) for a later reconfiguration. The
  // segments of it received and not installed are dropped too (a staging rolled back).
  virtual bool EvictPartition(uint32_t partition) = 0;
  // Partitions with at least one resident version, ascending.
  virtual std::vector<uint32_t> ResidentPartitions() const = 0;
  // Every resident (partition, version), ascending.
  virtual std::vector<std::pair<uint32_t, uint32_t>> ResidentVersions() const = 0;
  // A posting list of a resident version (NotResidentError if it is not here).
  virtual ListPostings GetList(uint32_t list, uint32_t version) const = 0;
  // Update batches (U14). For each of `parts` (resident at its base version), builds the next
  // version of its posting lists: the base lists without the removed ones and with the created
  // ones, plus the added postings that name its lists, minus the deleted IDs. Each list stays
  // sorted by ID; a posting already there is skipped. A partition the batch does not change gets
  // no new version (changed = false); the others are installed as version `next`, replacing that
  // version if it is resident, next to the base version, which keeps serving queries of the
  // current epoch. All or nothing: NotResidentError, PQMissingError (an added vector's code
  // must be here, PQPut), RawMissingError (its raw vector must be here, RawAdd, unless the
  // posting names another holder) or a list longer than max_list_len leave every partition as
  // it was. A posting may only name a list of `parts`.
  virtual std::vector<StageResult> StageVersions(const std::vector<VersionStage>& parts,
                                                 const VersionEdits& edits) = 0;
  // A minor batch: postings added (held here) and IDs deleted.
  std::vector<StageResult> StageVersions(const std::vector<VersionStage>& parts, const uint32_t* lists,
                                         const uint32_t* ids, const uint32_t* locs, size_t nadds,
                                         const uint32_t* deleted, size_t ndeleted) {
    VersionEdits e;
    e.lists = lists;
    e.ids = ids;
    e.locs = locs;
    e.nadds = nadds;
    e.deleted = deleted;
    e.ndeleted = ndeleted;
    return StageVersions(parts, e);
  }
  // Evicts one version of a partition (after the grace period of the epoch that used it);
  // returns false if it was not resident.
  virtual bool DropVersion(uint32_t partition, uint32_t version) = 0;
  // PQ codes of vectors no list will name again (PQStore::Forget): with deleted, the vectors
  // are deleted -- their unreferenced copies are freed now, and the ones a resident version
  // still names are freed with their last reference, never cached; without it, only the
  // unreferenced copies go. Returns how many were freed now.
  virtual size_t ForgetVectors(const uint32_t* ids, size_t n, bool deleted) = 0;
  // The cluster's node IDs: this node's (0: unchanged) and other data nodes' addresses, where
  // it fetches the vectors that postings say they hold. Merged into what it knew.
  virtual void SetNodes(uint16_t self, const std::vector<std::pair<uint16_t, std::string>>& peers) = 0;

  // PQ codes (node-level store). For each group of received segments (PutSegment; one group per
  // source a staging pulls from), named by (partition, version): the vector IDs they name that
  // have no code on this node and are not listed for an earlier group. Asking once for all
  // sources makes every missing code come exactly once, even when several sources could send
  // it. The codes the node already has (live or cached) are protected until the partitions load
  // or PQReleaseStaged, so that making room for the missing ones never drops them.
  // PQMissingStream hands the IDs to sink a segment at a time, as it finds them (sorted within a
  // call, each ID in one call only): the server streams them, and the requester pulls the first
  // while the rest are listed. PQMissing collects them, sorted per group. NotResidentError for a
  // segment not received whole.
  using SegmentKey = std::pair<uint32_t, uint32_t>;  // (partition, version)
  virtual void PQMissingStream(const std::vector<std::vector<SegmentKey>>& groups,
                               const std::function<void(size_t group, const uint32_t* ids, size_t n)>& sink) = 0;
  std::vector<std::vector<uint32_t>> PQMissing(const std::vector<std::vector<SegmentKey>>& groups);
  // Codes of ids (m bytes each) for a peer; PQMissingError if one is not held.
  virtual void PQGet(const uint32_t* ids, size_t n, uint8_t* out) = 0;
  // Installs codes received from a peer (staged until a partition's load names them).
  virtual PQPutResult PQPut(const uint32_t* ids, size_t n, const uint8_t* codes) = 0;
  // Bootstrap: installs the codes the segments at these paths name that this node lacks, from
  // the index's pq_codes.bin, staged as PQPut's (the ones here already are protected), so that
  // their LoadPartition with kIndex reads none. One pass over the file, in its order, a read per
  // stretch that holds some of them: a node's codes are scattered over the whole file (IDs follow
  // the dataset, not the partitions), which a load a partition at a time read code by code.
  virtual PQPutResult PQFromIndex(const std::vector<std::string>& segments) = 0;
  // Ends a staging that did not load: frees the codes installed for it and returns the codes
  // it protected to the cache.
  virtual size_t PQReleaseStaged() = 0;
  virtual PQStats pq_stats() const = 0;

  // Raw vectors (node-level, fusion/raw_store.h). The vectors the newest resident versions of
  // these partitions name that are not on this node, each once with its holder and a list
  // naming it -- what a stream brings (the eager baselines and lazy-stream; the lazy protocol
  // fetches on demand only). RawMissingStream hands them to sink as it finds them, a partition
  // (or a chunk of one) at a time; RawMissing collects them by holder, sorted by location.
  virtual void RawMissingStream(const std::vector<uint32_t>& partitions, const RawSink& sink) = 0;
  std::vector<RawRefs> RawMissing(const std::vector<uint32_t>& partitions);
  // Before a node leaves (U9): of every resident posting whose holder is `holder`, the ones
  // whose vector is here now are made to name this node, and the vectors of the others go to
  // sink, each once, to be pulled from it (RawPull); returns how many postings it repointed.
  // Once they are pulled, no posting here names the node. RawHeldBy collects them, sorted.
  // First the node's presence bitmap is dropped (LoadHolderBitmaps) and the fetches asked of it
  // through that bitmap are waited for: then no fetch here needs the node once it has left.
  virtual uint64_t RawHeldByStream(uint16_t holder, const RawSink& sink) = 0;
  HeldBy RawHeldBy(uint16_t holder);
  // Which of locs[0..n) are not on this node (sorted, without duplicates): the stream asks
  // again before each batch, so that what queries fetched meanwhile is not sent twice.
  virtual std::vector<uint32_t> RawAbsent(const uint32_t* locs, size_t n) const = 0;
  // Vectors at locs for a peer (vec_bytes each), from this node's own store: a peer asks the
  // holder, so there is no chain to follow. RawMissingError for one that is not here.
  virtual void RawGet(const uint32_t* locs, size_t n, uint8_t* out) = 0;
  // Installs vectors streamed from a peer.
  virtual RawPutResult RawPut(const uint32_t* locs, size_t n, const uint8_t* vecs) = 0;
  // Installs inserted vectors at their (new) locations (U14). They are kept in memory and served
  // from there at once; the writer puts them on the SSD in the background, after the vectors
  // fetched for queries and within update_write_bps, and not at all while update writes are
  // paused. Blocks while update_buffer_bytes of them are waiting: backpressure on the sender.
  virtual RawPutResult RawAdd(const uint32_t* locs, size_t n, const uint8_t* vecs) = 0;
  // Holds back (or resumes) writing inserted vectors, e.g. while the node stages a
  // reconfiguration, whose transfers go first.
  virtual void PauseUpdateWrites(bool paused) = 0;
  // The stream without the agents in its path: of locs[0..n) (lists[i] names locs[i]), fetches
  // the vectors this node lacks -- not on the SSD and not fetched by a query already -- from the
  // holders their postings in lists[i] record, data node to data node as RERANK does, installs
  // them as RawPut does (counted as streamed, not as fetched on demand), and makes those
  // postings name this node. One a query is fetching comes with that fetch, and a query that
  // misses one of them meanwhile waits for this pull. RawMissingError if one has no holder.
  virtual RawPutResult RawPull(const uint32_t* locs, const uint32_t* lists, size_t n) = 0;
  // FetchExtra (U9): from now on, each request a query's fetch sends to one of the holders
  // `from` (every holder if empty) is followed by one more, of up to n vectors the query did not
  // ask for -- of the lists it fetched through, those whose postings name that holder, in list
  // order -- which a background worker sends after the query's own, into the fetch cache. The
  // query does not wait for it: the requests queue up to a bound, past which they are dropped,
  // and one runs only while the fetch cache is less than half full, so that the extras never
  // put a query's fetch past the bound. It claims what it asks for, as a query's fetch does, and
  // waits for no other fetch. n = 0 turns it off: the queue is emptied, and the call returns
  // once the request in flight has ended.
  //
  // With refill > 0 -- a task migration, whose source stays until it holds nothing this node
  // lacks, and is not drained -- the vectors still at the holders `from` (not empty) all come,
  // in the background: a request that finds fewer than n in its lists takes the rest from the
  // other postings naming that holder, in partition and posting order; when no request is
  // queued, the worker sends one of up to refill vectors on its own, so that the queue never
  // runs dry before they are all here; and at the fetch cache's half it waits for the writer
  // instead of dropping the request. Postings naming those holders whose vector is here come to
  // name this node on the way. Once a whole pass over the resident postings finds none naming
  // them whose vector is missing, the worker stops (fetch_stats().extra_done). Queries never wait
  // for any of it: their own fetches go first, straight to the holders.
  virtual void SetFetchExtra(uint32_t n, const std::vector<uint16_t>& from, uint32_t refill) = 0;
  // Which raw vectors the node holds (on the SSD, or fetched and not written yet): one bit per
  // location, 64 per word -- what a full rebuild places the new partitions by (U14).
  virtual std::vector<uint64_t> RawBitmap() const = 0;
  // Syncs the raw vectors on the SSD and saves their presence bits next to raw_file
  // (RawStore::SaveBitmap; one fetched and still in memory is not among them), for a node
  // started later with raw_reuse on a copy of both: a warmup snapshot. Returns how many there are.
  virtual uint64_t RawSave() = 0;
  // Saves every PQ code this node holds to path, durably (PQStore::Save), for a node started
  // later with it as pq_file: the rest of a warmup snapshot. Returns how many.
  virtual uint64_t PQSave(const std::string& path) = 0;
  // A snapshot that waits for nothing, or (settle) one taken once the vectors fetched before
  // the call are on the SSD: with no query fetching, cached is then 0.
  virtual RawStats raw_stats(bool settle) const = 0;
  virtual FetchStats fetch_stats() const = 0;
  virtual ReadBudgetStats read_budget_stats() const = 0;  // zeros without --read-iops
  virtual RawCacheStats raw_cache_stats() const = 0;      // zeros without a read cache
  // How the node fetches raw vectors on demand (without one it cannot).
  virtual void SetRawFetcher(RawFetcher fetcher) = 0;
  // The Remote baseline: how the node reads raw vectors from the remote tier (without one it
  // cannot), whether it reads them from there (NodeOptions::raw_remote), and its reads.
  virtual void SetRemoteFetcher(RemoteFetcher fetcher) = 0;
  virtual bool raw_remote() const = 0;
  virtual RemoteStats remote_stats() const = 0;
  // Where else a missing raw vector can be fetched from (protocol lazy-balanced): the presence
  // bitmaps of these data nodes (RawBitmap, at the addresses SetNodes gave) replace the ones held
  // for them. A fetch then asks, of the nodes holding a vector -- the one its posting records and
  // those whose bitmap has it -- the one with the fewest of this node's fetches in flight as it
  // starts, the recorded one on a tie (with none in flight anywhere, the fetches are lazy's): a
  // holder slowed by its own queries keeps more of them in flight, so the fetches move to holders
  // with reads to spare. A bitmap read earlier only misses vectors,
  // since no node drops a raw vector it has held: it never names a node that cannot serve one.
  // by_load (protocol lazy-balanced-global): the choice goes by how busy each holder's device is
  // instead, as the node polls them (HOLDER_LOAD, every NodeOptions::holder_load_ms while it is
  // fetching): a fetch goes to another holder only if the recorded one has more than twice its
  // reads in flight, and one more. Without a recent poll of the recorded holder and of another
  // holder of the vector, the fewest in flight decides, as without by_load. Returns the bytes read.
  virtual uint64_t LoadHolderBitmaps(const std::vector<uint16_t>& nodes, bool by_load = false) = 0;
  // How the node reads other nodes' bitmaps (without one, LoadHolderBitmaps fails).
  virtual void SetBitmapFetcher(BitmapFetcher fetcher) = 0;
  // How the node polls other nodes' reads (without one, a choice by load never has a poll).
  virtual void SetLoadFetcher(LoadFetcher fetcher) = 0;

  // Primitives. `query` points to dim() elements of dtype(). Worker `w` must be used by one
  // thread at a time. ef = 0 means 2 * nprobe (as in fusion::Engine). Navigate searches the
  // graph version the query's epoch names (NotResidentError if this node does not have it). In
  // Filter and Rerank, versions[i] is the version of lists[i]'s partition that the query sees
  // (its epoch's); NotResidentError if that version is not resident. versions = nullptr means
  // each partition's newest resident version.
  virtual uint32_t Navigate(const void* query, uint32_t nprobe, uint32_t ef, uint32_t* lists,
                            uint32_t graph = kNewestGraph) = 0;
  virtual uint32_t Filter(int w, const void* query, const uint32_t* lists, const uint32_t* versions,
                          uint32_t nlists, uint32_t topn, uint32_t* ids, float* dists,
                          FilterStats* st) = 0;
  // Exact distances for all `n` IDs (no early stop: fixed-n re-ranking); keeps the k best.
  // Every ID must be named by a partition loaded here (NotResidentError). `lists` are the
  // query's lists on this node (those its FILTER gathered from): a raw vector not on the node
  // is fetched first, through a list among them that names it, from the holder that posting
  // records (RawMissingError if that fails), and the posting names this node from then on. A
  // vector another query is fetching already is waited for, not fetched twice. Fetched vectors
  // are re-ranked from memory, kept for other queries until a background writer has put them on
  // the SSD: a fetch waits for the holder, not for the write. The server fetches before it takes
  // the worker (FetchForRerank), so that the worker waits for neither.
  virtual uint32_t Rerank(int w, const void* query, const uint32_t* ids, uint32_t n, uint32_t k,
                          const uint32_t* lists, const uint32_t* versions, uint32_t nlists,
                          uint32_t* out_ids, float* out_dists, RerankStats* st) = 0;
  // Rerank's fetch on its own, with no engine worker (same arguments, same errors). A re-ranking
  // whose vectors are elsewhere waits for their holders, and a worker held meanwhile would be
  // lost to the node's FILTERs and other RERANKs -- all of a new node's warm-up (U9). Returns how
  // many vectors it installed; *fetch_us (may be null) gets the time it waited.
  virtual uint32_t FetchForRerank(const uint32_t* ids, uint32_t n, const uint32_t* lists,
                                  const uint32_t* versions, uint32_t nlists, double* fetch_us) = 0;
  // The Remote baseline's re-ranking (NodeOptions::raw_remote), in the two steps the server runs.
  // ReadRemote, holding no engine worker -- a read that waits for the network must not keep one
  // from the node's FILTERs, as a fetch does not -- copies the raw vectors of ids (vec_bytes()
  // each, in order) into vecs, from the nodes of the remote tier that hold their pages, one
  // request per node, all at once (RawMissingError if one fails); it keeps none. RerankVectors, on
  // worker w, keeps the k best of them by exact distance: the answer Rerank gives a node holding
  // them (fixed n, (distance, id) order). Every ID must be named by a partition loaded here
  // (NotResidentError). They add to *st: ReadRemote its wait for the tier (io_us; the node reads
  // no page itself, pages_read), RerankVectors the candidates (reranked). In this mode Rerank and
  // SearchLocal run both steps on their worker.
  virtual void ReadRemote(const uint32_t* ids, uint32_t n, uint8_t* vecs, RerankStats* st) = 0;
  virtual uint32_t RerankVectors(int w, const void* query, const uint32_t* ids, const uint8_t* vecs, uint32_t n,
                                 uint32_t k, uint32_t* out_ids, float* out_dists, RerankStats* st) = 0;
  // The posting lists the index's build would have given each of n vectors (`vecs`, dim()
  // elements of dtype() each), and their PQ codes: the routing of inserted vectors (U14), by
  // the build's own rule and parameters (index meta: replicas, closure_eps, the assignment's
  // candidates and search width) on this node's navigation graph, so that an insert lands
  // where the build would have put it. lists gets assign_replicas() entries per vector, padded
  // with kInvalidId; codes gets pq_m() bytes per vector. Needs the graph (NoGraphError).
  virtual void Assign(const void* vecs, uint32_t n, uint32_t* lists, uint8_t* codes) = 0;
  virtual uint32_t assign_replicas() const = 0;
  virtual uint32_t pq_m() const = 0;
  // Size of the vector-ID space (NodeOptions::max_vectors, at least the index's vectors).
  virtual uint64_t id_capacity() const = 0;
  // Navigate + Filter + Rerank on this node, on each partition's newest version; every probed
  // list must be resident.
  virtual uint32_t SearchLocal(int w, const void* query, const SearchParams& p, uint32_t* ids,
                               float* dists, QueryStats* st) = 0;

  virtual DType dtype() const = 0;
  virtual uint32_t dim() const = 0;
  virtual uint64_t size() const = 0;
  virtual uint32_t num_lists() const = 0;
  virtual uint32_t num_partitions() const = 0;
  virtual int num_workers() const = 0;
  virtual const NodeOptions& options() const = 0;
  virtual const char* filter_name() const = 0;
  virtual const std::string& payload() const = 0;
  virtual uint32_t vec_bytes() const = 0;
  virtual std::string Describe() const = 0;
};

}  // namespace fusion
