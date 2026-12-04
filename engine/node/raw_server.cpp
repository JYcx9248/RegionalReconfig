#include "raw_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <numeric>

#include "fusion/raw_remote.h"

namespace rtier {

namespace {

// Pages per read call: a connection's aligned buffer, which its reader fills a queue depth at a time.
constexpr uint32_t kChunkPages = 256;

}  // namespace

struct RawServer::Conn {
  std::unique_ptr<fusion::PageReader> reader;
  fusion::AlignedBuffer buf;  // kChunkPages pages, aligned for O_DIRECT
  std::vector<uint8_t*> bufs;
};

RawServer::RawServer(const RawServerOptions& o) : opts_(o) {
  const fusion::RawLayout& L = o.layout;
  FUSION_CHECK(o.nodes >= 1 && o.node < o.nodes, "node %u of a tier of %u nodes", o.node, o.nodes);
  FUSION_CHECK(o.nodes == 1 || o.page_part.size() == L.num_pages,
               "a tier of %u nodes is placed by partition: the partition of each of the %llu pages, not %zu",
               o.nodes, static_cast<unsigned long long>(L.num_pages), o.page_part.size());
  // As data nodes at deployment, each node of the tier holds a range of at least one partition.
  FUSION_CHECK(o.nodes == 1 || o.partitions >= o.nodes, "%u partitions cannot cover a tier of %u nodes",
               o.partitions, o.nodes);
  for (uint32_t p : o.page_part)
    FUSION_CHECK(p < o.partitions, "a page of partition %u, of %u partitions", p, o.partitions);
  FUSION_CHECK(L.page_size > 0 && L.page_size % 512 == 0 && L.vec_bytes > 0 && L.vectors_per_page > 0 &&
                   static_cast<uint64_t>(L.vec_bytes) * L.vectors_per_page <= L.page_size,
               "page geometry: %u-byte pages of %u %u-byte vectors", L.page_size, L.vectors_per_page, L.vec_bytes);
  file_ = std::make_unique<fusion::PageFile>(o.pages, L.page_size, o.direct);
  FUSION_CHECK(file_->num_pages() >= L.num_pages, "%s holds %llu pages of %u bytes, the index %llu", o.pages.c_str(),
               static_cast<unsigned long long>(file_->num_pages()), L.page_size,
               static_cast<unsigned long long>(L.num_pages));
  cache_ = std::make_unique<fusion::RawCache>(o.cache_bytes, L.page_size);
  budget_ = std::make_unique<fusion::ReadBudget>(o.read_iops);
  backend_ = NewConn()->reader->backend();
}

RawServer::~RawServer() { Stop(); }

std::unique_ptr<RawServer::Conn> RawServer::NewConn() const {
  auto c = std::make_unique<Conn>();
  // A hit reaches neither the read budget nor the device, as on a data node.
  c->reader = fusion::CachedPageReader(
      fusion::ChargedPageReader(fusion::MakePageReader(*file_, opts_.io, opts_.io_depth), budget_.get()), cache_.get());
  const size_t ps = opts_.layout.page_size;
  c->buf = fusion::AllocAligned(4096, kChunkPages * ps);
  for (uint32_t i = 0; i < kChunkPages; ++i) c->bufs.push_back(c->buf.get() + i * ps);
  return c;
}

int RawServer::ListenTcp(const std::string& host, int port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) throw std::runtime_error(std::string("socket: ") + std::strerror(errno));
  const int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    ::close(fd);
    throw std::runtime_error("bad listen address " + host);
  }
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 || ::listen(fd, 512) < 0) {
    const std::string err = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error(fusion::StrFormat("listen on %s:%d: %s", host.c_str(), port, err.c_str()));
  }
  socklen_t alen = sizeof(addr);
  ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen);
  listen_fds_.push_back(fd);
  return ntohs(addr.sin_port);
}

void RawServer::Serve() {
  std::vector<std::thread> threads;
  for (int fd : listen_fds_) threads.emplace_back([this, fd] { AcceptLoop(fd); });
  for (auto& t : threads) t.join();
  std::map<uint64_t, std::thread> conns;
  {
    std::lock_guard<std::mutex> l(conn_mu_);
    conns.swap(conn_threads_);
  }
  for (auto& kv : conns) kv.second.join();
}

void RawServer::Stop() {
  if (stop_.exchange(true)) return;
  for (int fd : listen_fds_) ::shutdown(fd, SHUT_RDWR);
  std::lock_guard<std::mutex> l(conn_mu_);
  for (int fd : conn_fds_) ::shutdown(fd, SHUT_RDWR);  // unblocks recv; the thread closes fd
}

void RawServer::AcceptLoop(int listen_fd) {
  while (!stop_) {
    const int fd = ::accept(listen_fd, nullptr, nullptr);
    if (fd < 0) {
      if (stop_ || errno == EBADF || errno == EINVAL) break;  // listener shut down
      if (errno != EINTR) std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    const int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::lock_guard<std::mutex> l(conn_mu_);
    if (stop_) {
      ::close(fd);
      break;
    }
    for (uint64_t id : conn_ended_) {
      const auto it = conn_threads_.find(id);
      if (it == conn_threads_.end()) continue;
      it->second.join();
      conn_threads_.erase(it);
    }
    conn_ended_.clear();
    const uint64_t id = next_conn_++;
    try {
      conn_threads_.emplace(id, std::thread([this, fd, id] { ServeConnection(fd, id); }));
      conn_fds_.insert(fd);
    } catch (const std::exception& e) {  // no thread to be had: this connection is refused
      fusion::Log("connection refused: %s", e.what());
      ::close(fd);
    }
  }
  ::close(listen_fd);
}

void RawServer::ServeConnection(int fd, uint64_t id) {
  connections_.fetch_add(1, std::memory_order_relaxed);
  try {
    const std::unique_ptr<Conn> c = NewConn();
    Frame req;
    while (!stop_ && ReadFrame(fd, &req)) WriteFrame(fd, HandleOn(req, c.get()));
  } catch (const std::exception& e) {
    if (!stop_) fusion::Log("connection closed: %s", e.what());
  }
  connections_.fetch_sub(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> l(conn_mu_);
  conn_fds_.erase(fd);
  ::close(fd);
  conn_ended_.push_back(id);
}

Frame RawServer::Handle(const Frame& req) {
  const std::unique_ptr<Conn> c = NewConn();
  return HandleOn(req, c.get());
}

uint64_t RawServer::ReadVectors(const std::vector<uint32_t>& locs, uint8_t* out, Conn* c) {
  const fusion::RawLayout& L = opts_.layout;
  const size_t vb = L.vec_bytes;
  // In location order: the pages ascending, each read once for all the vectors on it, a chunk of
  // pages at a time.
  std::vector<uint32_t> order(locs.size());
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return locs[a] < locs[b]; });
  std::vector<uint32_t> chunk;  // its distinct pages, ascending
  uint64_t pages = 0;
  for (size_t i = 0; i < order.size();) {
    chunk.clear();
    size_t j = i;  // the chunk's locations: order[i, j)
    for (; j < order.size(); ++j) {
      const uint32_t p = L.page(locs[order[j]]);
      if (!chunk.empty() && chunk.back() == p) continue;
      if (chunk.size() == kChunkPages) break;
      chunk.push_back(p);
    }
    c->reader->Read(chunk.data(), c->bufs.data(), static_cast<uint32_t>(chunk.size()));
    size_t k = 0;  // the place of the location's page in chunk
    for (size_t m = i; m < j; ++m) {
      const uint32_t loc = locs[order[m]];
      while (chunk[k] != L.page(loc)) ++k;
      std::memcpy(out + order[m] * vb, c->bufs[k] + static_cast<size_t>(L.slot(loc)) * vb, vb);
    }
    pages += chunk.size();
    i = j;
  }
  return pages;
}

Frame RawServer::HandleOn(const Frame& req, Conn* c) {
  Frame resp;
  resp.type = req.type;
  resp.flags = kFlagResponse;
  resp.req_id = req.req_id;
  resp.epoch = req.epoch;
  fusion::Timer timer;
  try {
    BodyReader r(req.body.data(), req.body.size());
    BodyWriter w;
    switch (req.type) {
      case kPing:
        break;
      case kInfo: {
        const std::string s = InfoJson();
        w.PutBytes(s.data(), s.size());
        break;
      }
      case kRawGet: {
        const fusion::RawLayout& L = opts_.layout;
        const uint32_t vb = L.vec_bytes;
        const uint32_t n = r.Get<uint32_t>();
        if (n > kMaxRawBatch || static_cast<uint64_t>(n) * vb > kMaxFrameBytes / 2)
          throw std::invalid_argument("RAW_GET batch too large");
        if (r.remaining() != static_cast<size_t>(n) * 4) throw std::invalid_argument("RAW_GET: locations do not match n");
        std::vector<uint32_t> locs(n);
        if (n) std::memcpy(locs.data(), r.Bytes(static_cast<size_t>(n) * 4), static_cast<size_t>(n) * 4);
        // A location on another node's page means a data node routes with another tier, or by
        // another table of the pages' partitions: refused, so that no node reads, or caches, what it
        // does not hold.
        const uint64_t total = L.locations();
        for (uint32_t loc : locs) {
          if (loc >= total)
            throw std::invalid_argument(fusion::StrFormat("raw-vector location %u out of range (%llu locations)", loc,
                                                          static_cast<unsigned long long>(total)));
          if (opts_.nodes == 1) continue;
          const uint32_t page = L.page(loc), part = opts_.page_part[page];
          const uint32_t node = fusion::RemoteNode(part, opts_.nodes, opts_.partitions);
          if (node != opts_.node)
            throw std::invalid_argument(fusion::StrFormat(
                "raw-vector location %u is on page %u, of partition %u, node %u's of the tier of %u, not this "
                "one's (%u)",
                loc, page, part, node, opts_.nodes, opts_.node));
        }
        w.buf.resize(4 + static_cast<size_t>(n) * vb);
        std::memcpy(w.buf.data(), &vb, 4);
        const uint64_t pages = ReadVectors(locs, w.buf.data() + 4, c);
        requests_.fetch_add(1, std::memory_order_relaxed);
        vectors_.fetch_add(n, std::memory_order_relaxed);
        pages_.fetch_add(pages, std::memory_order_relaxed);
        break;
      }
      default:
        throw std::invalid_argument(fusion::StrFormat(
            "unknown operation 0x%02x (a node of the remote raw-vector tier serves PING, INFO and RAW_GET)", req.type));
    }
    resp.body = std::move(w.buf);
  } catch (const std::invalid_argument& ex) {
    resp.status = kBadRequest;
    resp.body.assign(ex.what(), ex.what() + std::strlen(ex.what()));
  } catch (const std::exception& ex) {
    resp.status = kInternal;
    resp.body.assign(ex.what(), ex.what() + std::strlen(ex.what()));
  }
  if (resp.status != kOk) errors_.fetch_add(1, std::memory_order_relaxed);
  busy_us_.fetch_add(static_cast<uint64_t>(timer.Us()), std::memory_order_relaxed);
  return resp;
}

std::string RawServer::InfoJson() const {
  const fusion::RawLayout& L = opts_.layout;
  std::string s = fusion::StrFormat(
      "{\"role\":\"rawstore\",\"node\":%u,\"nodes\":%u,\"pages_file\":\"%s\",\"page_size\":%u,\"vec_bytes\":%u,"
      "\"vectors_per_page\":%u,\"num_pages\":%llu,\"io\":\"%s\",\"io_depth\":%u,\"direct\":%s,\"pid\":%d,",
      opts_.node, opts_.nodes, opts_.pages.c_str(), L.page_size, L.vec_bytes, L.vectors_per_page,
      static_cast<unsigned long long>(L.num_pages), fusion::IoBackendName(backend_), opts_.io_depth,
      file_->direct() ? "true" : "false", static_cast<int>(::getpid()));
  return s + StatsJson().substr(1);
}

std::string RawServer::StatsJson() const {
  auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  const fusion::RawCacheStats c = cache_->Stats();
  const fusion::ReadBudgetStats r = budget_->Stats();
  const uint64_t vectors = vectors_.load(std::memory_order_relaxed);
  return fusion::StrFormat(
      "{\"served\":{\"requests\":%llu,\"vectors\":%llu,\"pages\":%llu,\"bytes\":%llu,\"errors\":%llu,"
      "\"busy_us\":%llu,\"connections\":%llu},"
      "\"raw_cache\":{\"capacity\":%llu,\"bytes\":%llu,\"hits\":%llu,\"misses\":%llu,\"evicted\":%llu},"
      "\"reads\":{\"budget\":%llu,\"charged\":%llu,\"wait_us\":%llu}}",
      u(requests_.load(std::memory_order_relaxed)), u(vectors), u(pages_.load(std::memory_order_relaxed)),
      u(vectors * opts_.layout.vec_bytes), u(errors_.load(std::memory_order_relaxed)),
      u(busy_us_.load(std::memory_order_relaxed)), u(connections_.load(std::memory_order_relaxed)), u(c.capacity),
      u(c.bytes), u(c.hits), u(c.misses), u(c.evicted), u(r.reads_per_sec), u(r.charged), u(r.wait_us));
}

}  // namespace rtier
