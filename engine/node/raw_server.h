// A node of the Remote baseline's raw-vector tier (rtier_rawstore, protocol "remote"): it serves
// raw vectors by location (RAW_GET, as a holder serves a lazy fetch) -- those on the pages of its
// partitions (fusion/raw_remote.h) -- to the data nodes' re-rankings. Only the vectors asked for
// cross the network.
//
// It reads them as a data node reads its own for re-ranking: whole pages, each distinct page of a
// request once, with O_DIRECT (fusion/page_reader.h) at the same queue depth, counted, and with a
// rate limited, by a read budget (fusion/read_budget.h), behind a read cache of pages only if it
// is given one, as a data node is (fusion/raw_cache.h; none by default). So a re-ranking costs the
// same device reads wherever its raw vectors are -- on the data node (lazy, copy-then-flip) or
// here -- and the two differ in where those reads happen. Direct reads, not the buffered ones a holder serves its
// peers with: the operating system's page cache would come to hold every page of the node's
// partitions, a cache with no bound. It holds no posting list, PQ code or graph, and takes no write: the
// dataset is static (protocol "remote" refuses update batches and rebuilds).
//
// One thread per connection, as the data node's server, each with a page reader of its own (a
// reader serves one thread): a request's pages go to the device together, up to the queue depth at
// a time. The data nodes keep connections open (rtier::PeerPool), so a connection's reader is set
// up once.
#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "fusion/layout.h"
#include "fusion/page_reader.h"
#include "fusion/raw_cache.h"
#include "fusion/read_budget.h"
#include "wire.h"

namespace rtier {

struct RawServerOptions {
  std::string pages;             // the page file: the index's vectors_<layout>.bin, or a copy holding this node's pages
  fusion::RawLayout layout;      // its geometry, the one the data nodes' locations refer to: the index's pages
  uint32_t node = 0, nodes = 1;  // this node's place in the tier (fusion/raw_remote.h)
  // The partition of every page (the partition directory's page_part.bin) and how many partitions
  // there are (its manifest's), which place the pages on the tier's nodes: needed with nodes > 1,
  // where they decide which locations this node serves.
  std::vector<uint32_t> page_part;
  uint32_t partitions = 0;
  fusion::IoBackend io = fusion::IoBackend::kAuto;
  uint32_t io_depth = 64;
  bool direct = true;            // O_DIRECT, as a data node's re-ranking reads
  uint64_t cache_bytes = 0;      // the read cache; 0 = none
  uint64_t read_iops = 0;        // device reads a second; 0 = no limit
};

class RawServer {
 public:
  explicit RawServer(const RawServerOptions& o);
  ~RawServer();
  RawServer(const RawServer&) = delete;
  RawServer& operator=(const RawServer&) = delete;

  // Binds a listening socket. Port 0 picks a free port; the bound port is returned.
  int ListenTcp(const std::string& host, int port);
  // Accepts connections until Stop(); returns once every connection thread has ended.
  void Serve();
  void Stop();

  // Handles one request frame on a connection of its own (tests).
  Frame Handle(const Frame& req);

  std::string InfoJson() const;
  // One line of the node's stats log (rtier_rawstore --stats-file): what INFO says but the setup.
  std::string StatsJson() const;

 private:
  struct Conn;  // a connection's page reader and buffers
  std::unique_ptr<Conn> NewConn() const;
  Frame HandleOn(const Frame& req, Conn* c);
  // RAW_GET: the vectors at locs (on this node's pages) into out, vec_bytes each; returns the
  // pages it read.
  uint64_t ReadVectors(const std::vector<uint32_t>& locs, uint8_t* out, Conn* c);
  void AcceptLoop(int listen_fd);
  void ServeConnection(int fd, uint64_t id);

  const RawServerOptions opts_;
  std::unique_ptr<fusion::PageFile> file_;
  std::unique_ptr<fusion::RawCache> cache_;
  std::unique_ptr<fusion::ReadBudget> budget_;
  fusion::IoBackend backend_ = fusion::IoBackend::kAuto;  // what the readers got
  std::atomic<bool> stop_{false};
  std::vector<int> listen_fds_;
  std::mutex conn_mu_;
  std::set<int> conn_fds_;                         // open connections (shut down by Stop)
  std::map<uint64_t, std::thread> conn_threads_;  // by connection; joined by Serve
  std::vector<uint64_t> conn_ended_;              // whose thread has ended, to join
  uint64_t next_conn_ = 0;
  std::atomic<uint64_t> connections_{0};  // open now
  std::atomic<uint64_t> requests_{0}, errors_{0}, vectors_{0}, pages_{0}, busy_us_{0};
};

}  // namespace rtier
