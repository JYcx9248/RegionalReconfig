// rtier data-node service: fusion::NodeEngine behind the rtier wire protocol.
//
// Prints "READY tcp=<port>" on stdout once it accepts connections (the Go agent and the tests
// wait for that line). SIGINT/SIGTERM stop it.
#include <signal.h>
#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#include "../node/server.h"
#include "cli.h"
#include "fusion/node_engine.h"
#include "fusion/partition.h"

using namespace fusion;

static void Usage() {
  std::fprintf(stderr, R"(usage: rtier_node --index DIR --partitions DIR [options]

  --index DIR            index built by fusion_build
  --partitions DIR       partition directory written by rtier_segment
  --listen HOST:PORT     TCP address (default 127.0.0.1:0 = pick a free port)
  --unix PATH            also listen on a Unix socket
  --graph PATH           load the navigation graph at startup ("index" = <index>/graph.hnsw)
  --load LIST            load these partitions at startup, e.g. "0,1,2" or "all"
  --backend B            cpu | gpu (default cpu)
  --workers N            engine workers = concurrent FILTER/RERANK requests (default 2)
  --max-nprobe M         largest nprobe / lists per request (default 256)
  --max-rerank N         largest top-n / rerank input per request (default 1000)
  --pq-capacity N        PQ codes this node may hold, i.e. its GPU-memory budget in codes
                         (default: every vector of the index)
  --raw-file PATH        this node's raw vectors: a sparse file laid out like the index's page
                         file, created empty (default: an anonymous temporary file)
  --raw-reuse            open --raw-file as it is, with the presence bits RAW_SAVE wrote next to
                         it (PATH.present), instead of empty: a copy of a warmup snapshot, whose
                         vectors the bootstrap then does not copy from the index
  --pq-file PATH         install the PQ codes PQ_SAVE wrote to PATH at startup (the rest of a
                         warmup snapshot): the bootstrap then reads none from the index's
                         pq_codes.bin, which a node opens only to read a code from it
  --layout L             bucket | id (default: the layout the partitions were written for)
  --io B                 auto | uring | aio | pread (default auto)
  --io-depth D           (default 64): each reader's queue depth, and with --peer-reads-first or
                         --own-reads-first the room at the device the second class waits for
  --no-direct            buffered instead of O_DIRECT reads
  --read-iops N          device reads per second this node may issue (default 0 = no limit): a
                         node's own share of an SSD that several nodes use, where no cgroup can
                         set one (fusion/read_budget.h says what counts as a read)
  --peer-reads-first     the reads served to other nodes (RAW_GET) go to the device before this
                         node's own, whose queries get what a transfer leaves: a baseline,
                         copy-then-flip whose stream goes first. Needs no --read-iops: a peer's
                         reads go in as they come, the node's own wait while those leave no room
                         in --io-depth reads at the device (fusion/read_budget.h)
  --own-reads-first      the other way round: this node's own reads (its queries' re-ranking)
                         go in as they come, and the reads it serves to other nodes get the room
                         they leave: a baseline, copy-then-flip whose stream yields to the
                         queries (fusion/read_budget.h)
  --max-vectors N        vector-ID space, with room for inserted vectors (U14; default: the
                         index's vectors)
  --max-pages N          page-file pages, with room for inserted vectors' locations (default: the
                         index's pages)
  --update-buffer-mb N   inserted vectors that may wait in memory for the writer (default 256)
  --update-write-mbps N  MB/s the writer spends on inserted vectors (default 0 = no limit)
  --fetch-cache-share F  the fetch cache's bound -- raw vectors fetched for queries that may wait
                         in memory for the writer before a fetching query installs its own -- as
                         a share of the memory this node may use: its cgroup's limit, else the
                         machine's (an experiment's "FetchCacheShare"; default: 2 GB)
  --raw-cache-share F    the read cache of raw-vector pages in front of the node's raw vectors
                         (re-ranking's reads and those it serves to peers), as a share of the
                         memory this node may use (an experiment's "RawCacheShare"; default 0 =
                         none; fusion/raw_cache.h). Not with --raw-remote
  --raw-remote LIST      the Remote baseline (protocol "remote"): the nodes of the remote raw-vector
                         tier, rtier_rawstore's HOST:PORT for nodes 0, 1, ... comma-separated. Every
                         raw vector a re-ranking needs is read from there, by location, and none is
                         kept here, not even in a read cache: the bootstrap reads no page file
  --max-list-len N       longest posting list a request may gather, with room for inserts
                         (default: the partitions' longest)
  --max-candidates N     the filter's candidate buffers, in postings per request, for lists that
                         never change: the postings of the max-nprobe longest lists (rtier-client
                         max-candidates; default: max-nprobe x max-list-len). The node then takes
                         no update batch, and a rebuild must say what its generation's lists need
  --graph-headroom F     room for the heads and lists major epochs add, as a fraction of the
                         build's (default 0.2)
  --gpu G                GPU device (default 0)
  --stats-file PATH      append a stats line (JSON) every --stats-ms: per-operation counters, the
                         on-demand fetch path's and the read budget's, stamped with
                         CLOCK_MONOTONIC seconds ("t")
  --stats-ms MS          (default 1000)
  --stream-batch N       entries per frame of a streamed listing (PQ_MISSING, RAW_MISSING,
                         RAW_HELD_BY; default 1048576): tests stream a small index in many
                         frames
)");
}

int main(int argc, char** argv) {
  const std::set<std::string> flags = {"no-direct", "raw-reuse", "peer-reads-first", "own-reads-first", "help"};
  // Descriptors grow with the cluster: a connection from each aggregator's client, one to each
  // holder per concurrent fetch. A login shell's soft limit, often 1024, runs out at a few dozen
  // nodes; the hard limit is the node's to use.
  rlimit files{};
  if (::getrlimit(RLIMIT_NOFILE, &files) == 0 && files.rlim_cur < files.rlim_max) {
    files.rlim_cur = files.rlim_max;
    ::setrlimit(RLIMIT_NOFILE, &files);
  }
  try {
    Args a(argc, argv, flags);
    if (a.Flag("help") || !a.Has("index") || !a.Has("partitions")) {
      Usage();
      return a.Flag("help") ? 0 : 2;
    }
    NodeOptions o;
    o.index_dir = a.Required("index");
    o.partitions_dir = a.Required("partitions");
    o.layout = a.Str("layout", "");
    o.raw_file = a.Str("raw-file", "");
    o.raw_reuse = a.Flag("raw-reuse");
    o.pq_file = a.Str("pq-file", "");
    const std::string backend = a.Str("backend", "cpu");
    FUSION_CHECK(backend == "cpu" || backend == "gpu", "unknown backend %s", backend.c_str());
    o.device = backend == "gpu" ? FilterDevice::kGpu : FilterDevice::kCpu;
    o.num_workers = static_cast<int>(a.U64("workers", 2));
    o.max_nprobe = static_cast<uint32_t>(a.U64("max-nprobe", 256));
    o.max_rerank = static_cast<uint32_t>(a.U64("max-rerank", 1000));
    o.pq_capacity = a.U64("pq-capacity", 0);
    o.io = ParseIoBackend(a.Str("io", "auto"));
    o.io_depth = static_cast<uint32_t>(a.U64("io-depth", 64));
    o.direct_io = !a.Flag("no-direct");
    o.read_iops = a.U64("read-iops", 0);
    o.peer_reads_first = a.Flag("peer-reads-first");
    o.own_reads_first = a.Flag("own-reads-first");
    FUSION_CHECK(!(o.peer_reads_first && o.own_reads_first), "--peer-reads-first or --own-reads-first, not both");
    o.max_vectors = a.U64("max-vectors", 0);
    o.max_pages = a.U64("max-pages", 0);
    o.update_buffer_bytes = a.U64("update-buffer-mb", 256) << 20;
    o.update_write_bps = a.U64("update-write-mbps", 0) * 1000000;
    if (a.Has("fetch-cache-share")) {
      const double share = std::stod(a.Str("fetch-cache-share", ""));
      FUSION_CHECK(share > 0 && share <= 1, "--fetch-cache-share %g: want a share of memory in (0, 1]", share);
      const uint64_t memory = MemoryLimitBytes();
      FUSION_CHECK(memory > 0, "--fetch-cache-share: the memory this node may use is unknown");
      o.fetch_cache_bytes = std::max<uint64_t>(static_cast<uint64_t>(share * static_cast<double>(memory)), 1);
      Log("fetch cache: at most %.2f GB, %g of the %.2f GB this node may use", o.fetch_cache_bytes / 1e9, share,
          memory / 1e9);
    }
    for (std::string rest = a.Str("raw-remote", ""); !rest.empty();) {
      const size_t comma = rest.find(',');
      const std::string addr = rest.substr(0, comma);
      FUSION_CHECK(addr.rfind(':') != std::string::npos, "--raw-remote: %s is not HOST:PORT", addr.c_str());
      o.raw_remote.push_back(addr);
      rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
    }
    {
      // A share of what the node may use, so that one setting fits every machine. Off by default
      // since 2026-12-01: the experiments run without it (it came, 2026-11-28, for a Remote with a
      // cache, which the baseline no longer is).
      const double share = std::stod(a.Str("raw-cache-share", "0"));
      FUSION_CHECK(share >= 0 && share < 1, "--raw-cache-share %g: want a share of memory in [0, 1)", share);
      const uint64_t memory = share > 0 && o.raw_remote.empty() ? MemoryLimitBytes() : 0;
      FUSION_CHECK(memory > 0 || share == 0 || !o.raw_remote.empty(),
                   "--raw-cache-share: the memory this node may use is unknown");
      o.raw_cache_bytes = static_cast<uint64_t>(share * static_cast<double>(memory));
      if (!o.raw_remote.empty())
        Log("raw-vector read cache: none (a node on the remote raw-vector tier keeps nothing it reads)");
      else if (o.raw_cache_bytes)
        Log("raw-vector read cache: %.2f GB, %g of the %.2f GB this node may use", o.raw_cache_bytes / 1e9, share,
            memory / 1e9);
      else
        Log("raw-vector read cache: none%s", share > 0 ? " (the memory this node may use is unknown)" : "");
    }
    o.max_list_len = static_cast<uint32_t>(a.U64("max-list-len", 0));
    const uint64_t max_cand = a.U64("max-candidates", 0);
    FUSION_CHECK(max_cand < 0xFFFFFFFFull, "--max-candidates %llu: want fewer than 2^32 postings",
                 static_cast<unsigned long long>(max_cand));
    o.max_candidates = static_cast<uint32_t>(max_cand);
    o.graph_headroom = a.Has("graph-headroom") ? std::stod(a.Str("graph-headroom", "0.2")) : 0.2;
    o.gpu_device = static_cast<int>(a.U64("gpu", 0));
    const std::string listen = a.Str("listen", "127.0.0.1:0");
    const std::string unix_path = a.Str("unix", "");
    const std::string graph = a.Str("graph", "");
    const std::string load = a.Str("load", "");
    const std::string stats_file = a.Str("stats-file", "");
    const uint64_t stats_ms = std::max<uint64_t>(a.U64("stats-ms", 1000), 10);
    const uint64_t stream_batch = a.U64("stream-batch", rtier::kStreamBatch);
    a.WarnUnused(flags);

    // Block the stop signals in every thread; one thread waits for them.
    sigset_t sigs;
    sigemptyset(&sigs);
    sigaddset(&sigs, SIGINT);
    sigaddset(&sigs, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &sigs, nullptr);

    auto engine = NodeEngine::Open(o);
    if (!graph.empty())
      engine->LoadGraph(graph == "index" ? JoinPath(o.index_dir, files::kGraph) : graph);
    if (!load.empty()) {
      std::vector<uint64_t> parts;
      if (load == "all") {
        for (uint32_t p = 0; p < engine->num_partitions(); ++p) parts.push_back(p);
      } else {
        parts = ParseUintList(load);
      }
      // Bootstrap: PQ codes and raw vectors come from the index, the codes in one pass.
      std::vector<std::string> segs;
      for (uint64_t p : parts)
        segs.push_back(JoinPath(o.partitions_dir, partfiles::SegmentName(static_cast<uint32_t>(p))));
      engine->PQFromIndex(segs);
      for (size_t i = 0; i < parts.size(); ++i)
        engine->LoadPartition(static_cast<uint32_t>(parts[i]), segs[i], PQSource::kIndex);
    }
    std::fprintf(stderr, "%s", engine->Describe().c_str());

    rtier::NodeServer server(engine.get());
    server.SetStreamBatch(stream_batch);
    const size_t colon = listen.rfind(':');
    FUSION_CHECK(colon != std::string::npos, "--listen wants HOST:PORT");
    const int port = server.ListenTcp(listen.substr(0, colon), std::stoi(listen.substr(colon + 1)));
    if (!unix_path.empty()) server.ListenUnix(unix_path);

    std::thread stopper([&] {
      int sig = 0;
      sigwait(&sigs, &sig);
      server.Stop();
    });
    stopper.detach();

    // The stats log: CLOCK_MONOTONIC is the clock of the experiment scripts (Python's
    // time.monotonic), so samples line up with the load without trusting the wall clock.
    std::atomic<bool> serving{true};
    std::thread stats;
    struct JoinStats {  // also when Serve throws
      std::atomic<bool>& serving;
      std::thread& t;
      ~JoinStats() {
        serving = false;
        if (t.joinable()) t.join();
      }
    } join_stats{serving, stats};
    if (!stats_file.empty()) {
      FILE* f = std::fopen(stats_file.c_str(), "a");
      FUSION_CHECK(f != nullptr, "cannot open %s", stats_file.c_str());
      stats = std::thread([&server, &serving, f, stats_ms] {
        auto next = std::chrono::steady_clock::now();
        while (serving.load()) {
          timespec ts;
          clock_gettime(CLOCK_MONOTONIC, &ts);
          std::fprintf(f, "{\"t\":%.3f,%s\n", ts.tv_sec + ts.tv_nsec / 1e9, server.StatsJson().c_str() + 1);
          std::fflush(f);
          next += std::chrono::milliseconds(stats_ms);
          while (serving.load() && std::chrono::steady_clock::now() < next)
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min<uint64_t>(stats_ms, 50)));
        }
        std::fclose(f);
      });
    }

    std::printf("READY tcp=%d\n", port);
    std::fflush(stdout);
    server.Serve();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
