// The Remote baseline's raw-vector tier (protocol "remote"): a separate set of raw-store nodes
// (rtier_rawstore, engine/node/raw_server.h) holds every raw vector and serves those of every
// re-ranking, so that no reconfiguration moves a raw vector. A data node keeps none of what it
// reads from the tier (NodeOptions::raw_remote), as Koala's workers keep nothing they read from
// their remote state store.
//
// The tier's N nodes hold the partitions the way N data nodes hold them at deployment: contiguous
// ranges of partition IDs, P / N each and one more on each of the first P mod N nodes -- the split
// of EvenPolicy.Initial (internal/placement/policy.go), which this must stay in step with. The
// baseline then differs from the system in one thing only, where the raw vectors are: the same
// partitions, placed the same way on as many nodes (user, 2026-12-04). Not partition i on node
// i mod N: partition IDs follow the partitioner's bisection, so a hot region is a run of IDs, which
// the data nodes' ranges keep on one node and i mod N would spread over the whole tier. A raw vector
// is stored once while the postings of several partitions name it, so it goes with the partition of
// its primary list (the list whose bucket the layout put it in), and a page, which a store reads
// whole, with the vector in its lowest occupied slot; a page with none goes with the page before it
// (PagePartitions, fusion/partition.h; the table is the partition directory's page_part.bin). A
// data node routes each vector to its node itself, by its location's page, as Koala's workers route
// each key to one server of their remote store -- no entry point, no extra hop. Until 2026-12-04,
// in every Remote run up to 2026-12-03, the tier hashed pages over its nodes instead.
#pragma once

#include <cstdint>

namespace fusion {

// The node, of a tier of `nodes`, that holds the pages of `partition`, one of `partitions`; needs
// partition < partitions and nodes <= partitions (EvenPolicy refuses fewer partitions than nodes).
inline uint32_t RemoteNode(uint32_t partition, uint32_t nodes, uint32_t partitions) {
  const uint32_t base = partitions / nodes, rem = partitions % nodes;
  const uint32_t big = rem * (base + 1);  // the partitions of the first rem nodes, one more each
  return partition < big ? partition / (base + 1) : rem + (partition - big) / base;
}

}  // namespace fusion
