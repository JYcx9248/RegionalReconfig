// rtier_rawstore: a node of the Remote baseline's raw-vector tier (protocol "remote";
// engine/node/raw_server.h). It serves the raw vectors on the pages of its partitions of the index's
// page file (fusion/raw_remote.h) to the data nodes' re-rankings, by location (RAW_GET), read as a
// data node reads its own. In a tier of several nodes it reads the pages' partitions from the
// partition directory's page_part.bin (rtier_segment --page-map).
//
// Prints "READY tcp=<port> t=<CLOCK_MONOTONIC seconds>" on stdout once it accepts connections: the
// port for the data nodes (rtier_node --raw-remote), the time for a runner on another machine to
// put the node's stats log on its own clock. SIGINT/SIGTERM stop it.
#include <signal.h>
#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#include "../node/raw_server.h"
#include "cli.h"
#include "fusion/partition.h"
#include "fusion/raw_remote.h"

using namespace fusion;

static void Usage() {
  std::fprintf(stderr, R"(usage: rtier_rawstore --index DIR --partitions DIR [--node I --nodes N] [options]

  --index DIR            index built by fusion_build: its page file (vectors_<layout>.bin) is served
  --partitions DIR       partition directory written by rtier_segment: the page layout and geometry
                         the data nodes' locations refer to, and, with --nodes above 1, the
                         partition of every page (page_part.bin, rtier_segment --page-map)
  --pages FILE           serve this page file instead: a copy laid out as the index's that holds at
                         least this node's pages at their offsets
  --node I, --nodes N    this node's place in a tier of N (default 0 of 1): it serves the raw
                         vectors on the pages of the I-th of N contiguous ranges of partitions, as N
                         data nodes hold them at deployment (P / N partitions each, one more on each
                         of the first P mod N), each page read once per request, and refuses the
                         others (fusion/raw_remote.h)
  --listen HOST:PORT     TCP address (default 127.0.0.1:0 = pick a free port)
  --io B                 auto | uring | aio | pread (default auto)
  --io-depth D           each connection's reader's queue depth (default 64), as rtier_node's
  --no-direct            buffered instead of O_DIRECT reads
  --read-iops N          device reads per second this node may issue (default 0 = no limit), as
                         rtier_node's
  --raw-cache-share F    the read cache of pages in front of the page file, as a share of the memory
                         this node may use (default 0 = none), as rtier_node's
  --stats-file PATH      append a stats line (JSON) every --stats-ms: vectors and pages served, the
                         read cache, the device reads, stamped with CLOCK_MONOTONIC seconds ("t")
  --stats-ms MS          (default 1000)
)");
}

static double Monotonic() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(int argc, char** argv) {
  const std::set<std::string> flags = {"no-direct", "help"};
  // A connection from every data node for each re-ranking it has in flight: more descriptors than
  // a login shell's soft limit allows at a few dozen nodes.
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
    const std::string index = a.Required("index");
    const std::string parts = a.Required("partitions");
    const PartitionManifest man = PartitionManifest::Load(parts);
    rtier::RawServerOptions o;
    o.pages = a.Str("pages", JoinPath(index, files::LayoutVectors(man.layout)));
    o.layout = man.raw;
    o.node = static_cast<uint32_t>(a.U64("node", 0));
    o.nodes = static_cast<uint32_t>(a.U64("nodes", 1));
    o.partitions = man.num_partitions;
    // What this node holds, so that a run's log shows the placement: a range of partitions, and
    // their pages. One node holds every page: it needs no table, and a directory made without one
    // serves it.
    uint64_t my_pages = o.layout.num_pages;
    uint32_t first = 0, last = man.num_partitions;  // [first, last)
    if (o.nodes > 1) {
      FUSION_CHECK(man.num_partitions >= o.nodes, "%u partitions cannot cover a tier of %u nodes",
                   man.num_partitions, o.nodes);
      o.page_part = LoadPagePartitions(parts, man);
      auto mine = [&](uint32_t p) { return RemoteNode(p, o.nodes, man.num_partitions) == o.node; };
      my_pages = static_cast<uint64_t>(std::count_if(o.page_part.begin(), o.page_part.end(), mine));
      while (first < man.num_partitions && !mine(first)) ++first;
      for (last = first; last < man.num_partitions && mine(last);) ++last;
    }
    o.io = ParseIoBackend(a.Str("io", "auto"));
    o.io_depth = static_cast<uint32_t>(a.U64("io-depth", 64));
    o.direct = !a.Flag("no-direct");
    o.read_iops = a.U64("read-iops", 0);
    {
      // A share of what the node may use, as rtier_node's: one setting fits every machine; none by
      // default, as on a data node.
      const double share = std::stod(a.Str("raw-cache-share", "0"));
      FUSION_CHECK(share >= 0 && share < 1, "--raw-cache-share %g: want a share of memory in [0, 1)", share);
      const uint64_t memory = share > 0 ? MemoryLimitBytes() : 0;
      FUSION_CHECK(memory > 0 || share == 0, "--raw-cache-share: the memory this node may use is unknown");
      o.cache_bytes = static_cast<uint64_t>(share * static_cast<double>(memory));
    }
    const std::string listen = a.Str("listen", "127.0.0.1:0");
    const std::string stats_file = a.Str("stats-file", "");
    const uint64_t stats_ms = std::max<uint64_t>(a.U64("stats-ms", 1000), 10);
    a.WarnUnused(flags);

    sigset_t sigs;
    sigemptyset(&sigs);
    sigaddset(&sigs, SIGINT);
    sigaddset(&sigs, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &sigs, nullptr);

    rtier::RawServer server(o);
    std::vector<uint32_t>().swap(o.page_part);  // the server keeps its own: 4 bytes a page
    const size_t colon = listen.rfind(':');
    FUSION_CHECK(colon != std::string::npos, "--listen wants HOST:PORT");
    const int port = server.ListenTcp(listen.substr(0, colon), std::stoi(listen.substr(colon + 1)));
    std::fprintf(stderr, "node %u of a raw-vector tier of %u: %s, %llu pages of %u bytes, %u-byte vectors, read "
                 "cache %.2f GB; it holds partitions %u-%u of the %u, %llu of the pages\n",
                 o.node, o.nodes, o.pages.c_str(), static_cast<unsigned long long>(o.layout.num_pages),
                 o.layout.page_size, o.layout.vec_bytes, o.cache_bytes / 1e9, first, last - 1, man.num_partitions,
                 static_cast<unsigned long long>(my_pages));

    std::thread stopper([&] {
      int sig = 0;
      sigwait(&sigs, &sig);
      server.Stop();
    });
    stopper.detach();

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
          std::fprintf(f, "{\"t\":%.3f,%s\n", Monotonic(), server.StatsJson().c_str() + 1);
          std::fflush(f);
          next += std::chrono::milliseconds(stats_ms);
          while (serving.load() && std::chrono::steady_clock::now() < next)
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min<uint64_t>(stats_ms, 50)));
        }
        std::fclose(f);
      });
    }

    std::printf("READY tcp=%d t=%.6f\n", port, Monotonic());
    std::fflush(stdout);
    server.Serve();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
