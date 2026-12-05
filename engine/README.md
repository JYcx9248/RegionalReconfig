# FusionANNS reimplementation

A from-the-paper reimplementation of

> Bing Tian et al. **Towards High-throughput and Low-latency Billion-scale Vector Search via
> CPU/GPU Collaborative Filtering and Re-ranking.** FAST '25.

The authors have not released code, so everything here is written from the paper's
description. Where the paper leaves details open, the choice made is listed under
[Departures from the paper](#departures-from-the-paper).

**Status**

- The CPU pipeline is covered by unit tests and end-to-end runs, and is clean under
  AddressSanitizer and UBSan.
- The GPU backend has run on an RTX 3060 Laptop (sm_86, CUDA 12.6, under WSL2) and on A100s
  (native Linux): `fusion_selftest` matches the CPU backend on synthetic codes, on 1000
  BIGANN-1M queries and on a real 1024-dimensional index (identical candidates), `fusion_search`
  gives the same recall on both backends, and the end-to-end tests pass with the cluster's nodes
  on the GPU (`RTIER_E2E_BACKEND=gpu`). On a new GPU, run `fusion_selftest` first.
- On the A100 (a 1M-vector Wikipedia index, nprobe 64, n 200) the GPU filter scales with
  concurrent queries: 164 us per query at 1 thread, 175 us at 16 (the CPU filter 646 -> 810 us).
  It is a small part of a query there -- re-ranking's 200 page reads take 2.6-3.7 ms, navigation
  1.1-1.9 ms -- so the GPU backend adds 15-20% QPS on one node. Under WSL2 it did not scale (0.38
  ms at 1 thread, 3.4 ms at 8): each query issues its own small transfers and kernels on its own
  stream with no lock on the path, and the GPU paravirtualization serialized them.
- Real data so far: BIGANN prefixes (1M, 10M, 20M) and Wikipedia chunks embedded at 1024
  dimensions (15.5M float32 vectors, one per page); `scripts/download_subset.py` also fetches
  SPACEV1B and DEEP1B prefixes.

## What is implemented

| Paper | Code |
|---|---|
| §3.1 Hierarchical balanced clustering, posting lists ≈ 10% of N | `src/clustering.cpp` |
| §3.1 Boundary replication (Eq. 2), at most 8 lists per vector | `src/assignment.cpp` |
| §3.1 Navigation graph over list centroids (host memory) | `src/assignment.cpp` (hnswlib) |
| §3.1 Posting lists that store vector IDs only (host memory) | `PostingLists` in `include/fusion/index_meta.h` |
| §3.1 PQ codes of all vectors pinned in GPU memory | `src/pq.cpp`, `src/gpu_filter.cu` |
| §3.2 CPU/GPU collaborative filtering (Fig. 7, steps 1–8) | `src/engine.cpp`, `src/gpu_filter.cu`, `src/cpu_filter.cpp` |
| §3.3 Heuristic re-ranking (Algorithm 1) | `src/rerank.cpp` |
| §3.4 Similarity-aware SSD layout (buckets + page packing) | `src/layout.cpp` |
| §3.4 Intra- and inter-mini-batch I/O dedup, direct I/O | `src/rerank.cpp`, `src/page_reader.cpp` |
| §4 Contention-free GPU memory pool, per-query streams, parallel ID dedup | `src/gpu_filter.cu` |
| §5 Benchmarks and ablations (Figs. 9–12) | `tools/fusion_search.cpp`, `scripts/run_bigann.sh` |

Tiers at query time:

| Tier | Contents |
|---|---|
| Host memory | Navigation graph over list heads, vector-ID posting lists, vector → (page, slot) map (rtier's data nodes: none -- the posting lists carry the locations) |
| GPU memory | PQ codes of all vectors (host memory with `--backend cpu`) |
| SSD | Raw vectors in 4 KB pages, read with `O_DIRECT` through io_uring, Linux AIO or pread |

## rtier additions

This copy of the engine is part of rtier (see the repository root). Additions:

| File | What |
|---|---|
| `include/fusion/partition.h`, `src/partition.cpp` | partition directory: manifest (with the page geometry), list -> partition map, per-partition posting-list segments (version 3: each posting is a vector ID, its raw vector's canonical location and the node that holds the vector; version 2 still loads) with CRC-32; optionally the page -> partition map (`page_part.bin`, `PagePartitions`, 2026-12-04: the partition of the primary list of the vector in each page's lowest occupied slot, a page with none taking the page before it's), which only the Remote baseline's tier of several nodes and its data nodes read |
| `include/fusion/node_engine.h`, `src/node_engine.cpp` | `NodeEngine`: posting lists held per partition (load/evict while queries run), each partition possibly at several versions (`Filter` / `Rerank` name the version their epoch sees), update batches (U14: `StageVersions` builds a partition's next version next to the current one -- inserts appended, deleted IDs dropped, all or nothing; `DropVersion`; `ForgetVectors`), room for inserted vectors (`--max-vectors`, `--max-pages`) and longer lists (`--max-list-len`; a segment with a longer list is refused at load), candidate buffers sized for lists that never change (`--max-candidates`: the postings of the `max_nprobe` longest, instead of `max_nprobe` x `--max-list-len`; such a node refuses `StageVersions` and a generation whose longest lists need more), major epochs (U14: `StageVersions` also creates and removes lists, and adds postings that name another holder; `GetList`; lists created later are learned from staging or from the segments that hold them; the router's `EditGraph`, `SplitCodes` and `NearestHeads`; graph patches staged, searched through, merged; `Navigate` of a graph version; room for heads and lists, `--graph-headroom`), full rebuilds (U14: `SwitchGeneration` moves a node that holds no partition to another generation of the index -- the generation's manifest, list registry, PQ code file and assignment rule replace the current ones, refused unless the codebook and page geometry match; `RawBitmap`; `PQSource::kGenIndex` loads a generation's partition with the PQ codes from its index and the raw vectors from the holders), `Assign` (routes a vector by the build's own rule and gives its PQ code) and `RawAdd` (inserted vectors served from memory, written by the background writer after fetched ones, pausable), node-level PQ codes and raw vectors (fetched on demand, after a migration, from the holder each posting records), navigation graph loadable after startup, primitives `Navigate` / `Filter` / `Rerank` / `SearchLocal` |
| `include/fusion/graph_patch.h`, `src/graph_patch.cpp` | graph patches (U14 major epochs): the bytes a graph edit changed (whole level-0 records and upper link lists of the changed elements, and the graph's globals), a search through a patch staged next to the graph that is step by step hnswlib's search of the patched graph, and the merge in place |
| `include/fusion/graph_image.h`, `src/graph_image.cpp` | the navigation graph in hnswlib's index format from and to memory, for a graph transfer between entries that writes no file at either end (U16): `GraphImage` reads any range of a loaded graph's image, byte for byte what the vendored hnswlib's `saveIndex` writes, without serializing it first; `GraphLoader` builds a graph from the image's bytes in order as they arrive, as `loadIndex` builds it from the file (`NodeEngine::ReadGraph`, `PutGraph`, `InstallGraph`; ops `GRAPH_GET`, `GRAPH_PUT`, `GRAPH_INSTALL`) |
| `include/fusion/partition.h`, `src/partition.cpp` (segment images) | a partition's posting lists from and to memory, the graph's path for a move (2026-11-07): the segment image is the segment format without its checksum; `ReadSegmentImage` reads any range of a resident segment's, every posting with its current holder (the node's own ID for the vectors it holds), and `SegmentLoader` builds a segment from the bytes in order as they arrive, checking the header, list order and lengths as they come. The node keeps what it receives apart from the resident partitions until it is installed (`NodeEngine::ReadSegment`, `PutSegment`, `InstallSegment`; ops `SEGMENT_GET`, `SEGMENT_PUT`, `SEGMENT_INSTALL`; `PQ_MISSING` lists the codes of received segments, by partition and version; `EVICT_PARTITION` drops them too). `SAVE_PARTITION`, which wrote a moved partition as a file, is retired (0x33 stays unused) |
| `include/fusion/pq_store.h`, `src/pq_store.cpp` | node-level PQ store: one code per vector, reference-counted by resident postings, capacity = the node's PQ budget (`Forget` frees deleted vectors' codes, and marks the ones a version still names so that they are freed with it, never cached); also where a vector's raw-vector location is looked up; a warmup snapshot of the codes (`Save`, `Restore`: every code held in ID order, refused unless the codebook, code size, IDs and size match) |
| `include/fusion/raw_store.h`, `src/raw_store.cpp` | node-level raw vectors: a sparse local copy of the page file at the canonical offsets, one presence bit per location; the bits saved next to the file (`SaveBitmap`, `RAW_SAVE`) and a store opened again on the file and its bits (`rtier_node --raw-reuse`): an experiment's warmup snapshot; `Sync` (`RAW_SYNC`), the `fdatasync` that ends a stream or a drain |
| `include/fusion/layout.h` (`RawLayout`), `src/rerank.cpp` | page geometry and locations; re-ranking by location (the layout-map variant stays for `fusion::Engine`); each mini-batch's pages go to the reader in location order, and a data node's RERANK, which re-ranks every candidate, reads them in one mini-batch (2026-12-05): adjacent pages submitted in order merge into one device read: at saturation 1.23-1.33 pages per read against 1.08 in PQ order, and 2 data nodes answer 6-10% more queries on Wikipedia (`results/cloudlab-gpu/2026-12-05/sorted-reads`) |
| `include/fusion/raw_cache.h`, `src/raw_cache.cpp` | a data node's read cache of raw-vector pages, in front of its raw store as of a black box: re-ranking's reads (`CachedPageReader`) and the store's `Get` for peers (`RAW_GET`) look there first and keep what they read; CLOCK eviction, sharded; `RawStore::Put` drops the pages it wrote before it sets their presence bits, and a ticket taken before a read keeps a page read before a write out (stats `raw_cache`) |
| `include/fusion/raw_remote.h`, `node/raw_server.{h,cpp}`, `tools/rtier_rawstore.cpp` | the Remote baseline's raw-vector tier (protocol "remote", 2026-12-01): `rtier_rawstore` serves raw vectors by location (`RAW_GET`, the format a holder answers a lazy fetch in), node I of a tier of N those on the pages of the I-th of N contiguous ranges of partitions (`RemoteNode(p, N, P)`: P / N partitions each, one more on each of the first P mod N nodes, the split of `EvenPolicy.Initial`, `internal/placement/policy.go`), refusing the others -- the partitions as N data nodes hold them at deployment, so that the baseline differs from the system only in where the raw vectors are (user, 2026-12-04; not i mod N, which would spread a hot region, a run of partition IDs along the partitioner's bisection, over every node; until 2026-12-04, in every Remote run up to 2026-12-03, by a hash of the page), each page with the partition of the partition directory's `page_part.bin` (`rtier_segment --page-map`), which a tier of more than one node and its data nodes read at their start; it reads as a data node reads for re-ranking -- whole pages, each distinct page of a request once, O_DIRECT through a page reader of each connection's own at `--io-depth`, counted by a read budget (`--read-iops`), behind a read cache of pages only if `--raw-cache-share` gives one (none by default, as on a data node) -- and sends back only the vectors asked for; prints `READY tcp=<port> t=<CLOCK_MONOTONIC>`; stats log of vectors and pages served, cache and reads (`--stats-file`). A data node on it (`rtier_node --raw-remote ADDR,...`, `NodeOptions::raw_remote`) holds no raw vector, not even in a read cache: a bootstrap copies none and opens no page file, no posting names a holder (a partition coming back names none either), and it refuses what would bring it raw vectors (`RAW_PUT`, `RAW_ADD`, `RAW_PULL`, `RAW_MISSING`, `RAW_HELD_BY`, FetchExtra, update batches, generation switches). `ReadRemote` reads every candidate's vector from the tier -- one request per tier node, its locations ascending, every request sent before a reply is read (`PeerPool::RawGets`, connections kept for 1024 in flight per node), on the RERANK's connection thread, holding no engine worker -- and `RerankVectors` keeps the k best from memory on a worker, the answer a node holding the vectors gives (INFO and stats `remote`: calls, vectors, requests, bytes, wait, failures) |
| `include/fusion/read_budget.h`, `src/read_budget.cpp` | a data node's device reads -- re-ranking's page reads, the fetch writer's read-backs and the `RAW_GET` reads the page cache misses (probed with `RWF_NOWAIT`): counted always (stats `reads`: `charged`, `peer`), limited to a rate only by `rtier_node --read-iops`, for several nodes on one SSD where no cgroup can limit each one's read IOPS (no experiment sets one since 2026-11-12); `--peer-reads-first` lets the `RAW_GET` reads to the device as they come, the node's own waiting while those leave no room in `--io-depth` reads there (with none there, they go in as they come), with or without a rate, for a baseline: copy-then-flip whose stream the queries yield to; `--own-reads-first` the other way round, the node's own reads going in as they come and the `RAW_GET` reads in windows of the room they leave (`--io-depth`/8 at least: `peer_batch`, `RawStore::Get`), each read giving its place back as it is done (`Admission::Done`), for the baseline whose stream yields to the queries (until 2026-12-02 the first class waited for room too: a re-ranking's batch took the whole depth, and the queries lost 23-27% of their capacity with an order, stream or none) |
| `node/wire.h`, `node/server.{h,cpp}` | rtier wire protocol server (same framing as the Go side, `internal/frame`), and `PeerPool`, the connections a data node uses to fetch raw vectors from another (`RAW_GET`; at most 16 idle per peer, and `rtier_node` raises its open-files limit to the hard limit at startup; a query's fetch fails after 30 s without an answer, while a stream's or a drain's pull (`RAW_PULL`) has a pool of its own without a timeout, 2026-12-02: with `--own-reads-first` a holder whose queries keep its device busy admits a peer's reads only when they let up, minutes under load, and the agent's step timeout bounds the stream); INFO also reports the node's generation and process ID (its agent samples the process); `RAW_TRAFFIC` counts the raw-vector bytes sent and received (the stats log's `raw_bytes`; no agent polls it since 2026-11-08, when the navigation graph stopped waiting for raw vectors, U16); the listings (`PQ_MISSING`, `RAW_MISSING`, `RAW_HELD_BY`) stream their replies (`node/stream.h`: frames of about `kStreamBatch` = 1M entries, each sent when full, when its first entry has waited `kStreamLingerMs` = 100 ms, or as the last), listed by the engine a segment or partition at a time with a bitmap that gives out each entry once (`PQMissingStream`, `RawMissingStream`, `RawHeldByStream`; `PQMissing`, `RawMissing` and `RawHeldBy` collect them); `PQ_FROM_INDEX` installs a bootstrap's PQ codes in one pass over `pq_codes.bin`, staged until the partitions load (`PQFromIndex`); `PQ_SAVE` writes every PQ code the node holds to a path the request names, for a warmup snapshot; `FETCH_EXTRA` sets U9's FetchExtra (`SetFetchExtra`) |
| `tools/rtier_node.cpp` | data-node service; prints `READY tcp=<port>` when listening; `--raw-file` for its raw vectors (`--raw-reuse`: as they are, with the presence bits `RAW_SAVE` wrote); `--pq-file` installs the PQ codes `PQ_SAVE` wrote at startup; `--stats-file` appends a JSON line of counters every `--stats-ms` (CLOCK_MONOTONIC); `--read-iops` limits its device reads' rate (`--peer-reads-first`: the reads it serves peers go to the device first); `--stream-batch` the frame size of the streamed listings (tests) |
| `tools/rtier_segment.cpp` | applies a list -> partition assignment (choosing it is open question U2); writes every posting's location in `--layout`; `--page-map` adds `page_part.bin`, the partition of every page, to a partition directory written before (the Remote baseline's tier of several nodes, 2026-12-04) |
| `tools/fusion_gt.cpp` (`--stride`, `--index`, `--exclude`, `--insert`) | ground truth for every S-th query only (row r is query r*S): a query file longer than a run has some all through it. `--index DIR` reads the base from an index's page file through its layout map, in page order, when the base file is gone (U11's worst-case queries, drawn from that file by `scripts/data/sample_queries.py`); the answer is the same. Each query scans a block of the base that fits the caches: at 1024-d floats the 32K-row block before was memory-bound (113 s against 40 s for 200K vectors and 10K queries). `--exclude IDS,...` and `--insert FILE@FIRST_ID,...` give the ground truth of a data version after update batches (U14): the base without the deleted vectors (text or uint32-array ID lists, as `rtier-updater -deletes` reads them) and with the inserted ones under the IDs the update controller gave them; `scripts/score_answers.py` scores a run's answers against the version of their epoch |
| `include/fusion/builder.h`, `src/builder.cpp`, `tools/fusion_build.cpp` (`--from-index`, `--exclude`, `--insert`), `tools/version_scan.h` | the next generation of a data version after update batches (U14 full rebuild): the version's vectors -- the index's, without the deleted ones, with the inserted ones -- wait in a rows file in ID order while the build re-clusters them as usual, and the outputs name vector IDs: postings, heads and primary are mapped back from rows, `pq_codes.bin` is indexed by ID (the kept codebook, the update controller's encoder), and the layout map is the index's plus the inserted vectors' locations; the page file is the index's. The settings come from the index's `meta.txt`. `version.json` records the batches' files (CRC-32), first IDs and locations. `version_scan.h` is the scan `fusion_gt` shares: a base file or an index's page file, without excluded IDs, with insert files |
| `include/fusion/dataset.h`, `src/dataset.cpp`, `src/clustering.cpp`, `src/layout.cpp`, `tools/fusion_build.cpp` (`--memory-gb`) | a base larger than memory (the Amazon corpus: 230 GB on a shared server with less than 100 GB free). The base is read with pread, never mapped, and every range read is dropped from the page cache; the page file, the PQ codes and the posting lists are synced and dropped once written. The build holds at most `--memory-gb` of base vectors (default 16): a clustering node whose rows exceed it is split with its rows streamed from the file, and the other nodes are clustered in batches that fit, each batch's rows read in one pass by ID. Assignment, PQ encoding and `fusion_gt` read the base in 256 MB chunks. The page file is written in windows of that size, each window's vectors read by ID, under a temporary name until complete: a resumed build skips the stages whose files exist. The index is the one built in memory, byte for byte while the base fits in the budget. Beyond it the heads are the same, in another order |
| `tests/test_node.cpp` | partition files, streamed replies (frames sent full, lingering and last; a failed write stops the listing; the listings over the wire in small frames), primitives (two-node split == single-node answer), partition versions, inserted vectors (`Assign` == the build's lists and codes, new IDs and locations, paused writes, backpressure), update batches (next version next to the current one, all or nothing, saved, dropped, deleted codes freed with their last version, never cached), PQ store (with deleted codes), PQ migration between two nodes, a bootstrap's PQ codes in one pass (the codes a load per partition copies, staged until they load, released if they do not), raw store (and its snapshot: saved, reopened, copied, refused for other geometries, cut short or damaged, removed when the file starts empty), raw-vector migration (on demand from the holder each posting records, from two holders at once, coalesced, streamed, a leaving node drained, on nodes whose index has no page file), FetchExtra (an extra request per query and holder that is on, of the first vectors of the query's lists not here, not waited for by the query and waited for by one that misses its vectors; none for other holders, none when off or with the fetch cache half full), a RERANK's fetch holding no worker (a FILTER runs on a one-worker node meanwhile), read budget (pacing, what is charged, peers first with and without a rate, reads counted with no limit, same answers under a binding budget), wire protocol, graph transfers (the image == `saveIndex`'s file at every offset; built in pieces of any size == `loadIndex`'s graph; between two nodes chunk by chunk; refused versions, bytes out of order, partial graphs dropped), graph patches (the patch's version searched through it == the router's edited graph, the graph's version alone; merged in place under queries; a later entry gets the merged graph from memory; refused patches and edits change nothing; the router's split and nearest heads), list edits (a split inside the partition == the parent's FILTER answer, a merge into another owner's list re-ranked there by a one-hop fetch, new lists learned from a segment, refused edits change nothing), generations (two nodes switch to a second generation built with the first one's codebook and layout -- refused while a partition is resident or for another codebook -- keep their PQ codes and raw vectors, load the new partitions with holders, and answer as a node built on the second generation, fetching from each other) |

Behavior changes to the original engine, both for deterministic results across nodes:

- `HeuristicRerank` keeps the k best by (distance, id); before, a candidate tying the current
  k-th distance was dropped, so the kept set depended on candidate order.
- `HeuristicRerank` reads each mini-batch's pages in location order (2026-12-05, for the SSD's
  sake): which candidates a mini-batch holds, and so the early stop, is unchanged.
- The GPU filter sorts one 64-bit key (distance bits << 32 | id) with `cub::DeviceRadixSort::SortKeys`
  instead of `SortPairs` on distances, so ties break by ID exactly like the CPU backend
  (`fusion_selftest` checks it).

PQ codes are node-level (`include/fusion/pq_store.h`, `src/pq_store.cpp`; the decided part of
U1): a data node holds one code per vector named by its resident posting lists, in slots of a
buffer sized to its budget (`--pq-capacity`, the HBM budget). A resident segment (a partition's
version) holds one reference per vector it names, however many of its postings do, so a code
shared by several resident lists or partitions is stored once. A code is live while a resident
segment names it, staged while a staging needs it, and cached after its partitions moved away:
vectors are immutable, so it stays valid and is kept until a later `PQ_PUT` needs the room (then
cached codes are dropped in slot order; live and staged ones never are). A deleted vector's code
is freed with its last version instead (`Forget`, U14).
A load (`LOAD_PARTITION`, `SEGMENT_INSTALL`, and the versions `StageVersions` builds) never sorts
the postings: it finds the segment's distinct vectors with a bit per vector ID and sorts only
the first posting of each, takes their references under the store's lock in ID order
(`PQStore::Ref`, whose slots then come mostly in order too), and resolves each posting's slot
(`PQStore::SlotOf`) and holder (the raw store's presence bits and a view of the fetch cache,
`HeldView`) outside it. The reclaimer gives the references back by the slots the segment kept
(`ref_slots`), and RERANK finds its candidates' locations without the lock (`Locate`).
Concurrent `PQ_PUT`s install side by side: `PQStore::Put` claims each new ID with a CAS (the
ID reads as absent until its slot is published), takes the lock only to hand out the slots and
count them, and writes the codes, the GPU mirror's copy and finally the slots (release) outside
it. A Put that meets another's claim waits for that code (only after it has published its own
claims, so no two Puts wait for each other; if the other fails, it installs the code itself),
and returns once every code it was given is here: loads of a next generation's partitions
(`FillFromIndex`, 8 at once) reference their codes right after their Put, and while a Put
skipped another's claims instead, a full rebuild's load failed now and then (`PQMissingError`,
until 2026-11-17). On a laptop at the scale below, 49M codes in 62K Puts: 3.7 s one at a time,
as under the lock, 1.15 s four at once, 0.75 s eight (under the lock, any number took 3.6-3.9 s).
At Amazon 300M's scale (37M postings over 7M vectors a partition, 49M codes on the node), on a
laptop: a load 3.4 s instead of 27 -- 20 of which went to sorting the postings' locations and
binary-searching each posting's among them, 5.7 to a reference per posting under the lock --
four loads at once 5.6 s, a reclaim 0.3 s instead of 1.9, and a query's `Locate` never waits
(at most 1.6 ms while they ran). The agent loads 8 partitions at once (`loadStreams`).
Codes arrive through `PQ_MISSING` / `PQ_PUT` (a peer's `PQ_GET`) or, when bootstrapping, from
the index's `pq_codes.bin` -- which a node opens only when it first reads a code from it -- or
from a warmup snapshot of the node's own codes, installed at its start (`--pq-file`: the file
`PQ_SAVE` wrote, `PQStore::Restore`; INFO counts them, `pq.restored`). Both filter backends address codes by slot in this mode
(`FilterConfig::slot_addressed`) and still order results by (distance, id); `fusion_selftest`
checks slot addressing against ID addressing.

Raw vectors are node-level too (`include/fusion/raw_store.h`, `src/raw_store.cpp`; the other
decided part of U1). Every vector has a canonical location in the index's page file,
`page * vectors_per_page + slot` (`RawLayout` in `include/fusion/layout.h`), and `rtier_segment`
writes it into the segment next to every vector ID. A data node keeps the vectors it holds in its
own sparse file laid out like the whole page file (`--raw-file`; an anonymous temporary file by
default) with a presence bit per location, and finds a candidate's location through the PQ store,
which records it with the code when a partition loads -- so no node has a vector -> page map, and
the index's page file is read only to bootstrap (`PQSource::kIndex`, `--load`), for the vectors
the node lacks: none when it starts on a warmup snapshot (`--raw-reuse`: its raw file as it is,
with the presence bits `RAW_SAVE` synced and wrote next to it, `<raw-file>.present`; a store that
starts empty removes them; INFO counts what it restored, `raw.restored`). Its PQ codes come from
the snapshot too (`--pq-file`), or else from `pq_codes.bin` before the loads, all of them in one
pass in file order (`PQ_FROM_INDEX`; a load per partition read them code by code). Pages may have
empty slots (the bucket layout packs tails of other lists into them); only present slots are
read. After a migration a partition loads without its raw vectors (U9). Every posting records the
holder of its vector -- the node that stores it, a `u16` node ID (segment version 3; 0 = none) --
so each key (list, vector) has one current holder: the owner if it has the vector, else the node
the posting names. In memory a posting that says "here" holds `kSelfHolder`, and only the owner's
copy of a list is valid: a partition moves from its owner's memory with the owner's own ID
there (`SEGMENT_GET`, below), and a load makes each posting whose vector is here say "here" and
refuses a segment that names no other holder for a vector this node lacks. Data nodes
know each other by node ID (`SET_NODES`, from the agents). `Rerank` / `SearchLocal` fetch a
vector a query needs before reading pages, when the query first needs it and only then: RERANK
requests carry the query's lists on the node, the engine finds each missing candidate in one of
them, fetches it from the holder that posting records (`RAW_GET`, through the server's
`PeerPool`; one hop, since a holder has the vector; one request per holder, every holder at
once) and makes that posting say "here" -- the one key it fetched for; other lists that name the vector keep a holder that still has it. Queries
that miss a vector another one is fetching wait for that fetch (`coalesced` in the fetch stats),
and so do a stream's and a drain's pulls (`RAW_PULL`), which the queries wait for in turn: each
call claims what it fetches, fetches it, and only then waits for the claims of the others, so two
calls never wait for each other (`Claims`).
A posting is made to say "here" only once its vector is present or in the fetch cache, and every
presence check looks at both under the cache's lock, since the writer marks a vector present
before it drops it from the cache. A fetched vector is re-ranked from memory: it stays in a
node-level fetch cache, served to queries and peers from there, until a background writer has
installed it. The writer takes everything queued at once and writes whole pages with `O_DIRECT`,
reading back first only the pages that already hold vectors (batched, Linux AIO), so its installs
never touch the page cache: buffered writes of single vectors made the kernel read each uncached
page synchronously under the file's inode lock, which the queries' direct reads of the same file
then waited for, and left dirty pages that a direct read had to write back first (with a slow
writer a lazy scale-out ran below capacity for minutes after its warm-up;
`results/bigann10m-spatial-scaleout/lazy-diag`). Bulk installs -- bootstrap and streams -- stay buffered. A
bootstrap's batches fill a page over several requests: the page cache combines them per page, where
whole-page direct writes made bootstrap three times longer. A stream's pages come whole and in the
file's order (the agent pulls a holder's vectors by location, a page in one request,
`rawPuller`), and `PutBuffered` writes a page that holds nothing yet whole, adjacent such pages in
one `pwrite` (2026-12-02): every buffered write takes the file's inode lock, which the kernel's
writeback holds while it allocates blocks, and a write per page left a new node spinning on that
lock for a third of its CPU time with its SSD a quarter busy (c240g5, XFS: an unloaded Wikipedia
4 -> 8 copy 234 s, 199 s in location order, 141 s with the runs; `results/bulk-write-2026-12-01`).
Direct writes of the runs gain nothing there: a write into the sparse file allocates its blocks
either way, in the writer's thread instead of the writeback's, at several times the cost where the
file system's free space is fragmented. The lazy-stream baseline also streams the rest in: `RAW_MISSING` lists each missing
vector once, grouped by the holder a posting records, and `RAW_PULL` has the data node fetch them
from those holders and install them as a stream's batch (or the agents carry them: the holder's
`RAW_GET` over the bulk channel, `RAW_PUT`, with `RAW_CHECK` before each batch dropping what
queries fetched meanwhile). A node that leaves is drained the same way first: `RAW_HELD_BY` makes
the postings naming it whose vector is here say "here" and lists the others, which `RAW_PULL`
brings. A stream and a drain end with `RAW_SYNC` (2026-12-04; `RawStore::Sync`, an `fdatasync` of
the raw file): their installs go through the page cache, and when the last write returns the kernel
still holds part of the copy in memory, up to a tenth of the machine's memory by default, which a
node that flipped then wrote out while it served (Amazon 300M on c240g5: 17 GB, 9 minutes, its
RERANK ten times slower meanwhile). The op takes no worker and no lock; a Remote data node, which
holds no raw vector, refuses it. A pull and a query may fetch the same vector at once (the second install is a no-op);
either one that finds the posting already saying "here" takes the vector as arrived. With `FETCH_EXTRA` (`SetFetchExtra`;
U9's FetchExtra, which the controller turns on only where nodes go away), each request a query's
fetch sends to one of the named holders is followed by one more of up to n vectors the query did
not ask for: of the lists it fetched through, in their newest versions here, the postings that
name that holder and whose vector is neither here nor being fetched, in list order (`QueueExtra`,
one per query and holder). One background worker sends them, in the order queued, into the fetch
cache as a query's fetch would (`PullExtra`); the query does not wait for them. They queue up to
`kExtraQueue` = 256 requests, past which new ones are dropped, and one runs only while the fetch
cache is less than half full, so that the extras never put a query's fetch past its bound. A
request claims what it asks for, as a query's fetch does, and waits for no other fetch: a query
that misses one of its vectors meanwhile waits for that request, and fails if it fails, as after
any fetch it waited for. Turning it off (n = 0) empties the queue and returns once the request in
flight has ended. The stats count them (`fetch.extra`: queued, dropped, requests, failed,
fetched -- also in `fetched` -- and the worker's time). With a refill (`FETCH_EXTRA`'s second
field, > 0: a task migration, whose source is not drained) every vector still only at the named
holders comes: a request that finds fewer than n in its lists takes the rest from the holder's
other postings, from where its last request left off, in partition and posting order
(`FillFromCursor`: the postings naming it whose vector is on the SSD are made to say "here" on the
way); while nothing is queued the worker sends requests of up to refill vectors on its own, a
holder at a time; at the cache's half it waits for the writer (`RoomForExtra`) instead of dropping
the request; and once a whole pass meets no posting naming the holders whose vector is missing,
it stops and INFO says so (`fetch.extra.done`, with `refill`, `refills` and `wait_us`). Nothing is
dropped: the vectors of partitions that move away stay, like cached PQ codes, so the old owner
can serve the peers whose postings name it, and a partition that comes back needs no transfer.

Known limits of the PQ path:
- The GPU backend keeps no host copy of the node's codes (U15, decided 2026-11-23), which saves
  capacity × m bytes of DRAM: a Put hands its codes to the filter
  (`StoreCodes`), and a peer's PQ_GET or a snapshot's PQ_SAVE reads them back from the device
  (`LoadCodes`: a gather kernel and a D2H copy, in batches of 64K codes, under the store's lock).
  A migration source thus serves its peers over the PCIe link its queries use. The CPU backend
  keeps the host copy it filters from.
- `PQStore::slot_of_` is a dense `int32` array indexed by vector ID, so it is sized by the whole
  dataset rather than by what the node holds: 4 MB at 1M vectors, 400 MB at 100M, 4 GB at 1B.
  That is the one place the engine breaks the rule that no per-node structure should be sized by
  the dataset, and it exists only because posting lists overlap (a vector lands in r ≈ 7.3 of
  them), so a node that owns several partitions has to answer "do I already hold this code, and
  in which slot". The staging path uses it (the `PQ_MISSING` set difference, `PQ_PUT`, the
  loads), and RERANK reads it without the lock to find each candidate's location (`Locate`).
  The replacement is a
  vector-ID-sorted `(id, slot)` array: binary search for a single lookup and a merge for the set
  difference, which is what `PQ_MISSING` computes anyway. It costs 8 B per resident vector, so it
  wins below 50% residency -- at the ~40% a billion-vector eight-node cluster would see it saves
  under 1 GB, at the 20% a locality-aware U2 could reach it saves about 2.4 GB, and under random
  grouping (~62%) it loses. Worth doing once U2 is settled or the dataset passes ~100M vectors;
  confined to `include/fusion/pq_store.h` and `src/pq_store.cpp`, since `slot_of_` is private and
  reached only through the "is it here" and "which slot" entry points. A paged two-level array
  does not help: vector IDs do not correlate with partitions, so a node's vectors are spread
  almost uniformly over the ID space and every page gets touched.
- Released segments drop their references on a background reclaimer thread, not on the query
  that let go of them last.
- A load, and a PQ listing, mark the vectors they meet in a bitmap of the whole ID space while
  they run (37.5 MB at 300M vectors, 125 MB at a billion; `loadStreams` loads at once), and a
  resident segment keeps the slots of its distinct vectors (4 B each, about a fifth of its
  postings' IDs at Amazon 300M).
- `PQ_MISSING` protects the codes it counts as present, so the load that follows finds them;
  `PQ_ABSENT` would only mean a bug, and the agent then lists and pulls again (up to three
  rounds).
- `PQ_RELEASE` (rollback of a staging) is node-wide: it frees every code installed for a staging
  and not yet used, and returns protected codes to the cache. The agent stops a staging still
  running before a rollback releases.

Known limits of the raw-vector path:
- Holders are kept per posting (2 B per posting, in memory and in the segment: with r ≈ 7.3
  postings per vector, 15 MB per million vectors over the cluster, 25% on top of the 8 B of ID
  and location). A missing vector is found by scanning the postings of the request's lists, only
  when something is missing.
- `raw.pending` (named by resident partitions, neither here nor fetched): the locations the
  resident partitions name are collected into a bitmap after a load or an eviction (one pass
  over the resident postings); INFO counts with a word-wise pass over it and the presence bits.
  INFO waits for nothing: fetched vectors still in memory count as `cached`, and the settle flag
  (tests) first waits for the writer. INFO counts the fetch cache by its size and takes every
  cached vector as named (2026-11-22): looking through it under the cache's lock, twice a second
  for the metrics, held up the queries at a new node once millions of vectors waited for its
  SSD (re-ranking 31 -> 290 ms, Amazon 300M without locality). Until the writer drops them, the
  few vectors the SSD holds already count as cached too.
- A re-ranking that must fetch waits for the round trip -- the slowest one when its misses lie
  at several holders, since those requests run at once (a short-lived thread for each holder but
  the first) -- and so does one that waits for another query's fetch of the same vector. A
  RERANK waits on its connection's thread and takes an engine worker only once it has the
  vectors (`FetchForRerank`, 2026-10-20), so the node's FILTERs and other RERANKs keep the
  workers meanwhile, and the aggregators' clients give RERANKs connection slots of their own, so
  FILTERs do not wait behind them for a connection either (`internal/nodeclient`);
  `SEARCH_LOCAL` (tests, a single node) still fetches holding its worker,
  since its candidates come from its own FILTER. With the lazy protocol this lasts for as long
  as queries meet vectors that have not moved. A query that misses a vector a stream or a drain
  is pulling waits for that pull's request (2026-10-28): a few ms, since the agents keep a
  request to about `RawBatchBytes` (1 MB), against fetching the vector again. A pull takes its
  claims a holder at a time, so one holder's failure leaves the others' vectors to the queries.
  A stream through the agents (`RawPath` agent: `PULL_RAW`, then `RAW_PUT`) claims nothing: a
  vector it brings while a query fetches it still comes twice.
- A peer's `RAW_GET` puts its device reads in flight together (2026-10-20): a read-ahead hint
  (`POSIX_FADV_WILLNEED`) for each page the cache lacks, then the buffered reads, at most 256 per
  request at a time. 200 vectors on random uncached pages take about 3 ms, against 29-38 ms read
  one after another (this laptop's disk, with and without a read budget). What this changes end
  to end is not measured yet. The reads stay buffered on purpose: reading the pages with
  `O_DIRECT` all at once instead (tried 2026-09-30; patch kept outside the repo) made things worse
  on BIGANN-10M, 2 -> 3. The old owners were at their read-IOPS cap during the scale-out, so their
  reads queued in the cgroup throttle whatever the queue depth, and `O_DIRECT` lost the page-cache
  hits and the readahead the buffered reads got: copy-then-flip's stream took 45 s instead of
  31 s, and lazy's backlog peaked at 3.8K instead of 2.9K. A holder at its read cap gains less
  from reads in flight together, since they add no reads per second.
- The read budget charges only the reads a probe finds missing from the page cache, so the
  kernel's read-ahead reads past it uncharged. Scattered vectors get none, since the kernel reads
  random accesses as asked, but sorted, dense batches do -- a stream's -- so a stream can read
  somewhat more than its budget. How much depends on the device's `read_ahead_kb` (8 MB on this
  laptop's virtual disk).
- Installing a vector on a page that already holds vectors reads that page back first (list
  tails share pages, and the slots of other vectors must be written back unchanged): one read per
  such page, from the node's own read IOPS. The writer's rounds let the vectors of one page that
  different queries fetched share it. One installer at a time (bootstrap, stream, writer).
- The read cache (`include/fusion/raw_cache.h`, 2026-11-28) holds whole pages, keyed by page, in
  at most `NodeOptions::raw_cache_bytes` (`rtier_node --raw-cache-share`, a share of
  `MemoryLimitBytes`; none by default since 2026-12-01, 5% before), in up to 64 shards with a clock
  each. Re-ranking reads through a
  `CachedPageReader` around its charged reader, so a hit is never charged; `RawStore::Get` looks
  up a page at a time and reads the misses whole -- a page's runs from one read. A page enters with
  its reference bit clear, so pages read once (a stream's, a worst-case query's) go first. Write
  versions are striped over 65,536 counters: a write voids the tickets of its stripe's pages,
  which can cost a reader a page it does not keep, never a stale one. A node's pages of
  partitions that moved away stay until the clock evicts them.
- The fetch cache holds at most `NodeOptions::fetch_cache_bytes` of vectors waiting for the
  writer; past that, the fetching query installs its vectors itself (backpressure on the query
  path). The bound is 2 GB unless `rtier_node --fetch-cache-share` sets it as a share of the
  memory the node may use (`MemoryLimitBytes`: its cgroup's limit, else the machine's; an
  experiment's `"FetchCacheShare"`, 5% in the CloudLab GPU experiments since 2026-11-16), and
  the stats report it (`fetch.cache_bound`). Until 2026-11-04 the bound was 64 MB. That is 16,384 vectors of 4 KB. On CloudLab's SATA SSDs, the writer installed
  6.6-8.6K vectors/s at best, below what the new owners of the hottest partitions fetched right
  after a flip, so the cache sat at the bound for 29-50 s. Each query then waited for its own
  writes, 100-1000 ms per fetch. The lab server's shared NVMe touched the bound for 0-5 s only.
  The bound counts the vectors' bytes. Each cached vector also takes about 100 B of bookkeeping,
  which is little for 4 KB vectors but about doubles the memory for 128-byte ones. The writer's
  rate is the real limit: a larger working set or a slower disk reaches the bound again.
- There is no disk budget: a node keeps every vector it has held (the counterpart of the PQ
  budget does not exist yet), and the local file has the page file's full logical size, sparse.
- The Remote baseline's tier (`rtier_rawstore`) opens the whole page file and serves the pages of
  its range of partitions: a node's disk holds the whole file, though its reads, cache and device
  time are its partitions' pages' alone. A page goes whole with one partition, that of the vector
  in its lowest occupied slot (`page_part.bin`), so a page that packs the tails of several
  partitions' buckets is served by the node whose range holds that partition, the vectors of the
  others' lists on it included, even where their partitions are in another node's range. Where the
  buckets are shorter than a page (the small test indexes) most pages are such pages; with one
  vector per page (Wikipedia) none is. A
  data node keeps nothing it reads from the tier, so two re-rankings that need one vector each ask
  for it, as clients of a store do; a page holding several vectors of one request is read once.
  The tier reads with O_DIRECT where a holder serves a lazy fetch with buffered reads: the page
  cache would come to hold every page of a tier node's partitions. It serves the index's pages
  only: no update batch.
- Presence lives in memory: a node starts empty unless it is started with `--raw-reuse` on a raw
  file whose bits `RAW_SAVE` wrote (an experiment's warmup snapshot); nothing saves them on its
  own, so a node that crashes starts empty.

`fusion_tests`, `rtier_node_tests` and the rtier end-to-end tests (run against an ASan/UBSan
build of `rtier_node`, including a shutdown under load) are clean under the sanitizers.

## Build

You need CMake ≥ 3.18, a C++17 compiler with OpenMP, and Linux. CUDA ≥ 11 and liburing are
optional.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/fusion_tests        # unit + small end-to-end tests (CPU)
./build/fusion_selftest     # GPU vs CPU filtering on synthetic codes
```

| Option | Default | Effect |
|---|---|---|
| `-DFUSION_CUDA=AUTO\|ON\|OFF` | `AUTO` | Build the GPU backend when a CUDA compiler is found |
| `-DCMAKE_CUDA_ARCHITECTURES=…` | `native` | e.g. `70` for V100 (the paper's GPU), `80` A100, `89` L40/4090, `90` H100. CUDA 13 no longer supports `70`. |
| `-DCMAKE_CUDA_HOST_COMPILER=g++-12` | – | If nvcc rejects your default GCC |
| `-DFUSION_NATIVE=OFF` | `ON` | Drop `-march=native` when building for another machine |

## Quick start

```sh
python3 scripts/download_subset.py --dataset bigann --n 10000000 --out data/
./build/fusion_build    --base data/bigann-10M.u8bin --out idx-bigann-10M --layout both
./build/fusion_selftest --index idx-bigann-10M --queries data/bigann-query.u8bin
./build/fusion_search   --index idx-bigann-10M --queries data/bigann-query.u8bin \
                        --gt data/bigann-10M-gt.ibin \
                        --nprobe 16,32,64,128 --rerank 50,100,200 --threads 16 --csv results.csv
```

`scripts/run_bigann.sh` runs the whole flow: build, tests, data, ground truth, index,
self-test, parameter sweep, thread scaling and ablations. Set `DATASET=deep|msspacev` and
`N=...` to change the data. For prefix sizes without official ground truth, use
`fusion_gt` (brute force). Without real data, `scripts/make_synthetic.py` generates a
clustered stand-in.

## Parameters

Build (`fusion_build --help`):

| Flag | Default | Source |
|---|---|---|
| `--centroid-ratio` | 0.1 | Paper: posting lists ≈ 10% of vectors |
| `--replicas` | 8 | Paper: at most 8 lists per vector |
| `--closure-eps` | 10 | Eq. 2; value from SPANN (ε₁ = 10), so almost every vector reaches 8 lists (the paper's "8×" expansion) |
| `--rng` | off | SPANN's RNG pruning of replicas. Not mentioned in FusionANNS; cuts replication to about 2× |
| `--hnsw-m` | 32 | Level-0 degree 64, matching the paper's "top-k (typically 64)" graph neighbours |
| `--pq-m` | dim/8 (dim/4 if dim is not a multiple of 8) | Not given in the paper. With 1B codes in a 32 GB V100 it must be ≲ 30 B/vector |
| `--layout` | bucket | `id` is the unoptimized layout, for ablations; `both` builds both |
| `--memory-gb` | 16 | rtier: base vectors held in memory at once (clustering batches, page-file windows). A smaller budget means more passes over the base. Heads come out in another order once the base exceeds it |

Search (`fusion_search --help`):

| Flag | Default | Notes |
|---|---|---|
| `--nprobe` (m), `--rerank` (n) | 64, 100 | The two knobs the paper tunes per dataset and recall target |
| `--eps`, `--beta`, `--batch` | 0.1, 1, k | Algorithm 1 settings from the paper. Raise `--beta` if early stopping costs too much recall |
| `--ef` | 2 × nprobe | Graph search width, specific to this implementation |
| `--backend gpu\|cpu` | gpu if available | The CPU backend is the paper's "MI (CPU)" variant |
| `--io`, `--io-depth`, `--no-direct` | auto, 64 | auto tries io_uring, then AIO, then pread |

Output columns per query: `cand` IDs gathered (with replicas), `unique` after dedup,
`batches` mini-batches re-ranked, `reranked` exact distances, `reads` SSD page reads,
`merged` reads saved within a mini-batch, `bufhit` reads saved by the per-query DRAM buffer,
and the mean time of each stage.

### Ablations (Figure 12)

| Variant | Flags |
|---|---|
| MI (CPU) | `--backend cpu --layout id --no-heuristic --no-io-dedup` |
| MI (GPU) | `--backend gpu --layout id --no-heuristic --no-io-dedup` |
| MI (GPU) + HR | `--backend gpu --layout id --no-io-dedup` |
| FusionANNS | `--backend gpu --layout bucket` |

## Departures from the paper

Some details are not in the paper; others were changed on purpose.

1. **Navigation graph.** This uses HNSW (hnswlib) over the list heads. The paper uses SPTAG's
   graph. Either one only has to return the top-m centroids.
2. **Clustering.** This uses recursive k-means with k-means++ seeding, a size-balance penalty
   and merging of tiny clusters. SPANN uses SPTAG's BKT-based head selection. Each list's head
   is the member vector closest to its mean, as in SPANN.
3. **Replication.** Eq. 2 is implemented with SPANN's ε₁ = 10 and RNG off by default (see
   Parameters). The build log prints the replication factor you actually get.
4. **Page packing.** The paper's "max-min algorithm" cites a paper on Elias-Fano index
   compression, so the method is unspecified. This uses largest-first best-fit on bucket
   tails. Tails are never split.
5. **GPU kernels.** This uses a lock-free `atomicCAS` hash table and one thread per candidate,
   with the distance table in shared memory, then a CUB radix sort. The paper describes a
   spinlock hash table and one thread per PQ dimension plus a coordinator thread.
6. **I/O.** Each mini-batch's page reads are submitted together. The paper only says
   "direct I/O".
7. **DRAM buffer.** Following Fig. 8, the buffer is per query: pages read by earlier
   mini-batches of the same query are reused. There is no cross-query page cache.
8. **Stop rule.** Algorithm 1 is checked only once the heap holds k results. With the paper's
   batch = k this changes nothing.
9. **Recall.** A result that ties the k-th ground-truth distance counts as a hit. This matters
   for integer data such as SIFT.

## Sanity results (synthetic, 1M × 128 uint8, CPU backend, 2-core VM)

These are **not** comparable to the paper's numbers. They only show that each technique moves
the metric it should.

| Variant (nprobe 64, rerank 200, PQ 32 B, 7.3 replicas/vector) | Recall@10 | SSD reads/query | QPS (2 threads) |
|---|---|---|---|
| MI (CPU): no HR, no dedup, `id` layout | 0.980 | 200 | 796 |
| + heuristic re-ranking | 0.837 | 35.5 | 2847 |
| + I/O dedup with `bucket` layout (full FusionANNS, CPU filter) | 0.837 | 20.5 | 3424 |
| I/O dedup with `id` layout (no similarity layout) | 0.837 | 35.5 | 2909 |
| `bucket` layout + dedup, heuristic off | 0.980 | 59.9 | 1582 |

With `--beta 3` recall rises to 0.917 at 6 mini-batches, versus 20 with the heuristic off.

On this synthetic data, PQ reconstruction error (≈ 38K) is larger than the 10th-neighbour
distance (≈ 25K). That noise is what makes Algorithm 1 stop early and lose recall. As a
check, the PQ implementation's error matches Faiss's `ProductQuantizer` on the same data
(38.1K vs 38.2K). Measure the recall/work trade-off on real datasets.

## Limitations

- L2 distance only; vectors of at most 4 KB (at least one per page). Updates (U14): batches of
  inserts and deletes, major epochs (splits and merges, with graph patches) and full rebuilds to
  a next generation work, but the ID and location spaces do not grow beyond the room left at
  startup (`--max-vectors`, `--max-pages`), inserted vectors' writes are not charged to the read
  budget, and deleted vectors' pages are not freed.
- One GPU per engine.
- The builder keeps N × 8 assignment IDs in RAM during the build, and N × `--pq-m` bytes of PQ
  codes; base vectors only up to `--memory-gb`.
- hnswlib stores a hash map entry per head, which adds several GB at 100M heads.

## Repository layout

```
include/fusion/   public headers (engine.h is the query API)
src/              library sources (gpu_filter.cu is the CUDA backend)
tools/            fusion_build, fusion_search, fusion_gt, fusion_selftest
tests/            unit and end-to-end tests
scripts/          dataset download, synthetic data, end-to-end run script
third_party/      hnswlib v0.8.0 (Apache-2.0), vendored unmodified
```

hnswlib's SSE prefetch code reads a few bytes past a link list. AddressSanitizer reports this
benign read, so add `-DNO_MANUAL_VECTORIZATION` when building with sanitizers.
