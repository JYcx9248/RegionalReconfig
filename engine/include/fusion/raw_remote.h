// The Remote baseline's raw-vector tier (protocol "remote"): a separate set of raw-store nodes
// (rtier_rawstore, engine/node/raw_server.h) holds every raw vector and serves those of every
// re-ranking, so that no reconfiguration moves a raw vector. A data node keeps none of what it
// reads from the tier (NodeOptions::raw_remote), as Koala's workers keep nothing they read from
// their remote state store.
//
// The tier is sharded by page, each page on one node: hash(page) mod nodes, a vector going with
// its page (its location's). A data node routes each vector to its node itself, as Koala's
// workers route each key to one server of their remote store by a hash of the key -- no entry
// point, no extra hop. A hash spreads every list's pages, the hot partitions' too, over all the
// nodes, so the tier is never skewed the way the data nodes' disks are by their partitions
// (Amazon 300M: the busiest of 4 data nodes reads 1.67 times an even share).
#pragma once

#include <cstdint>

namespace fusion {

// The node, of a tier of `nodes`, that holds page p.
inline uint32_t RemoteNode(uint32_t page, uint32_t nodes) {
  // splitmix64's finalizer: the consecutive pages of a list land on unrelated nodes.
  uint64_t x = page;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  x ^= x >> 31;
  return static_cast<uint32_t>(x % nodes);
}

}  // namespace fusion
