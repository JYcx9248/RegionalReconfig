package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"sync"
	"time"

	"rtier/internal/config"
	"rtier/internal/ctrl"
	"rtier/internal/navgraph"
	"rtier/internal/nodeclient"
	"rtier/internal/partitioning"
	"rtier/internal/placement"
	"rtier/internal/protocol"
	"rtier/internal/transfer"
)

// stepTimeout is the longest a long step may take inside the agent (config StepTimeout).
func (a *Agent) stepTimeout() time.Duration {
	if d := a.cfg.StepTimeout.Duration; d > 0 {
		return d
	}
	return 30 * time.Minute
}

func (a *Agent) registerHandlers(c *ctrl.Conn) {
	c.Handle(protocol.StageAggregatorM, a.handleStageAggregator)
	c.Handle(protocol.StagePartitionsM, a.handleStagePartitions)
	c.Handle(protocol.StageGraphM, a.handleStageGraph)
	c.Handle(protocol.StageRawM, a.handleStageRaw)
	c.Handle(protocol.DrainRawM, a.handleDrainRaw)
	c.Handle(protocol.FetchExtraM, a.handleFetchExtra)
	c.Handle(protocol.InstallEpochM, a.handleInstallEpoch)
	c.Handle(protocol.WaitDrainedM, a.handleWaitDrained)
	c.Handle(protocol.EvictM, a.handleEvict)
	c.Handle(protocol.DropVersionsM, a.handleDropVersions)
	c.Handle(protocol.GraphPatchM, a.handleGraphPatch)
	c.Handle(protocol.SetAdmissionM, a.handleSetAdmission)
	c.Handle(protocol.WaitIdleM, a.handleWaitIdle)
	c.Handle(protocol.SwitchGenerationM, a.handleSwitchGeneration)
	c.Handle(protocol.RawBitmapM, a.handleRawBitmap)
	c.Handle(protocol.QuerySampleM, a.handleQuerySample)
	c.Handle(protocol.NodeStatusM, a.handleStatus)
	c.Handle(protocol.ShutdownM, func(context.Context, json.RawMessage) (any, error) {
		time.AfterFunc(100*time.Millisecond, a.Stop)
		return struct{}{}, nil
	})
}

// StageAggregator: connect to every node of the given table that this node's roles in it reach,
// so the first queries after the flip do not pay connection setup (Koala:
// waitAllInboundPeersToConnect): as an aggregator, to every data node; as an entry, to every
// other aggregator, which it forwards queries to. A peer already connected is left alone: its
// queries keep the connections open, and a scale-out comes under load, when a ping would queue
// behind them in the pool. A new one gets the whole pool at once -- for a data node, a
// connection for every slot of both kinds, FILTER's and RERANK's (Preconnect) -- every peer in
// parallel, so the burst after the flip finds its connections open. The controller calls it
// on the aggregators of the next epoch, and on the nodes it makes entries, before the flip
// that does (promoteEntries).
func (a *Agent) handleStageAggregator(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.StageAggregatorReq](body)
	if err != nil || req.Table == nil {
		return nil, fmt.Errorf("bad StageAggregator request: %v", err)
	}
	a.learn(req.Table)
	var (
		wg    sync.WaitGroup
		mu    sync.Mutex
		first error
	)
	connect := func(peer string, open int, preconnect func(context.Context) error) {
		if open > 0 {
			return
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			cctx, cancel := context.WithTimeout(ctx, 10*time.Second)
			defer cancel()
			if err := preconnect(cctx); err != nil {
				mu.Lock()
				if first == nil {
					first = fmt.Errorf("%s: %w", peer, err)
				}
				mu.Unlock()
			}
		}()
	}
	t, self := req.Table, a.ID()
	if t.IsAggregator(self) {
		for _, id := range t.Placement.Nodes() {
			n, ok := t.Node(id)
			if !ok {
				return nil, fmt.Errorf("table has no address for node %d", id)
			}
			c := a.peer(n.NodeAddr)
			connect(fmt.Sprintf("data node %d (%s)", id, n.NodeAddr), c.Open(), c.Preconnect)
		}
	}
	if t.IsEntry(self) {
		for _, id := range t.Aggregators {
			if id == self {
				continue
			}
			n, ok := t.Node(id)
			if !ok {
				return nil, fmt.Errorf("table has no address for node %d", id)
			}
			c := a.aggClient(n.QueryAddr)
			connect(fmt.Sprintf("aggregator %d (%s)", id, n.QueryAddr), c.Open(), c.Preconnect)
		}
	}
	wg.Wait()
	if first != nil {
		return nil, first
	}
	if t.IsAggregator(self) {
		a.setReady(config.RoleAggregator)
	}
	return struct{}{}, nil
}

// StagePartitions: bring the partitions' posting lists and the PQ codes they need, and load them
// into the data node. From a peer -- a partition that moves -- the lists come from the owner's
// memory straight into the data node's (PULL_SEGMENT: SEGMENT_GET there, SEGMENT_PUT here), as
// the graph does: queries use them only in memory, so they never go through a disk at either
// end (U16's path). The initial deployment ("local") and a full rebuild's next generation ("gen",
// built outside) load segment files instead.
//
// PQ codes are node-level (the decided part of U1): the data node keeps one copy per vector,
// however many of its posting lists name it. So once the lists are here, the node lists the
// codes it lacks, split by source so that each one is fetched exactly once (PQMissing); every
// source sends just those (PULL_PQ, paced by its token bucket like the lists); they are
// installed (PQPut), and only then are the partitions loaded. For the initial deployment
// ("local" sources) the node reads the codes it lacks from the index instead.
//
// Raw vectors are node-level too, but a partition loads without them (U9): every posting of the
// segment records the node holding its vector, where the data node fetches the ones it lacks on
// demand (the request names the cluster's nodes for that), and StageRaw streams them in. The
// initial deployment copies them from the index instead.
func (a *Agent) handleStagePartitions(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.StagePartitionsReq](body)
	if err != nil {
		return nil, err
	}
	if err := checkVersions(req.Sources); err != nil {
		return nil, err
	}
	a.learnNodes(req.Nodes)
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout())
	defer cancel()
	ctx, finish := a.beginStaging(ctx)
	defer finish()
	start := time.Now()
	var (
		mu    sync.Mutex
		reply protocol.StageReply
	)
	// 1. The posting lists, from all sources in parallel.
	if err := parallel(ctx, len(req.Sources), func(ctx context.Context, i int) error {
		n, err := a.fetchSegments(ctx, req.Sources[i])
		mu.Lock()
		reply.Bytes += n
		mu.Unlock()
		return err
	}); err != nil {
		return nil, err
	}
	// 2. PQ codes, 3. load.
	if err := a.stagePQAndLoad(ctx, req.Sources, &reply); err != nil {
		// Free the codes installed for partitions that did not load, and return the codes this
		// staging protected to the cache. (Every PQ_PUT has been answered by now: they are not
		// cancelled with ctx.)
		rctx, rcancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		if freed, rerr := a.localBulk.PQRelease(rctx); rerr != nil {
			log.Printf("agent %s: releasing staged PQ codes: %v", a.cfg.Name, rerr)
		} else if freed > 0 {
			log.Printf("agent %s: staging failed; released %d staged PQ codes", a.cfg.Name, freed)
		}
		rcancel()
		return nil, err
	}
	reply.Bytes += reply.PQBytes
	a.setReady(config.RoleData)
	a.reg.Counter("bulk.bytes_received").Add(reply.Bytes)
	a.reg.Counter("bulk.pq_codes_received").Add(reply.PQCodes)
	reply.Seconds = time.Since(start).Seconds()
	return reply, nil
}

// beginStaging registers a StagePartitions call so that stopStaging can cancel it and wait for
// it; finish unregisters it.
func (a *Agent) beginStaging(ctx context.Context) (context.Context, func()) {
	ctx, cancel := context.WithCancel(ctx)
	run := &stagingRun{cancel: cancel, done: make(chan struct{})}
	a.mu.Lock()
	a.stagings[run] = struct{}{}
	a.mu.Unlock()
	return ctx, func() {
		cancel()
		a.mu.Lock()
		delete(a.stagings, run)
		a.mu.Unlock()
		close(run.done)
	}
}

// stopStaging cancels every StagePartitions call in flight and waits until they returned (a
// staging the controller gave up on may still be running: controller timeouts do not reach
// the agent's handlers).
func (a *Agent) stopStaging(ctx context.Context) error {
	a.mu.Lock()
	runs := make([]*stagingRun, 0, len(a.stagings))
	for r := range a.stagings {
		runs = append(runs, r)
	}
	a.mu.Unlock()
	for _, r := range runs {
		r.cancel()
	}
	for _, r := range runs {
		select {
		case <-r.done:
		case <-ctx.Done():
			return fmt.Errorf("waiting for a staging to stop: %w", ctx.Err())
		}
	}
	return nil
}

// checkVersions: a source's versions, if any, name one version per partition.
func checkVersions(sources []protocol.Source) error {
	for _, src := range sources {
		if len(src.Versions) != 0 && len(src.Versions) != len(src.Partitions) {
			return fmt.Errorf("source %s: %d versions for %d partitions", src.Addr, len(src.Versions), len(src.Partitions))
		}
	}
	return nil
}

// fetchSegments brings src's partitions, at their versions: from a peer into the data node's
// memory, received until stagePQAndLoad installs them; otherwise their segment files into the
// partition directory.
func (a *Agent) fetchSegments(ctx context.Context, src protocol.Source) (int64, error) {
	if src.Kind == "peer" {
		var total int64
		for i, p := range src.Partitions {
			v := src.VersionOf(i)
			st, err := transfer.PullSegment(ctx, src.Addr, p, v, a.cfg.ChunkBytes, transfer.Data,
				func(ctx context.Context, off int64, data []byte) error {
					_, err := a.localBulk.SegmentPut(ctx, p, v, off, data)
					return err
				})
			total += st.Bytes
			if err != nil {
				// The part that arrived would hold its memory until the partition is evicted: dropped now.
				dctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
				if _, derr := a.localBulk.SegmentPut(dctx, p, v, 0, nil); derr != nil {
					log.Printf("agent %s: dropping a partial segment of partition %d: %v", a.cfg.Name, p, derr)
				}
				cancel()
				return total, fmt.Errorf("partition %d from %s: %w", p, src.Addr, err)
			}
		}
		return total, nil
	}
	var names []string
	for i, p := range src.Partitions {
		files, err := partitioning.FilesAt(a.manifest.Load(), p, src.VersionOf(i))
		if err != nil {
			return 0, err
		}
		names = append(names, files...)
	}
	var st transfer.Stats
	var err error
	switch {
	case src.Kind == "gen" && src.Addr != "":
		// From the controller's bulk port, under src.Dir there; then where the loads look.
		remote := make([]string, len(names))
		for i, n := range names {
			remote[i] = filepath.Join(src.Dir, n)
		}
		if st, err = transfer.Pull(ctx, src.Addr, remote, a.cfg.WorkDir, a.cfg.ChunkBytes, transfer.Data); err == nil {
			for i, n := range names {
				if err = os.Rename(filepath.Join(a.cfg.WorkDir, remote[i]), filepath.Join(a.partDir(), n)); err != nil {
					break
				}
			}
		}
	case src.Kind == "local" || src.Kind == "gen":
		st, err = transfer.CopyLocal(src.Dir, names, a.partDir())
	default:
		err = fmt.Errorf("unknown source kind %q", src.Kind)
	}
	return st.Bytes, err
}

// maxPQRounds bounds how often stagePQAndLoad lists and pulls missing codes again.
const maxPQRounds = 3

// A raw-vector stream (StageRaw: copy-then-flip's copy, lazy-stream's stream; DrainRaw's pulls
// too) pulls each source's vectors in the order of their locations (rawPuller), RawStreams
// requests of about RawBatchBytes in flight per source. On the lab server (4 KB vectors, 2 sources,
// light load) the agent path moved 148 MB/s with one 64 KB request per source -- the stream as it
// was, ~3.3 ms a request whatever reads the sources had to spare -- 162 with one 1 MiB request,
// 272 with two and 406 with four. On BIGANN's 128-byte vectors locally more than one did not
// help: there the installs here bound the stream (RawStore::Put holds one lock, and buffered
// writes to one file take its inode lock). RawStreams stays 2 by default (config.DefaultAgent;
// decided 2026-10-20), and so does the fallback below for a setting of 0.
//
// By default the stream runs data node to data node (RawPath "node"): this node's data node
// pulls each batch from the holders its postings record, with RAW_GET as RERANK fetches. Through the
// agents (RawPath "agent", PULL_RAW) every byte also crossed both agents, which cost a source
// more CPU than the read itself (+0.34-0.46 CPU in its agent against +0.22-0.25 in its data node
// at ~80 MB/s): a handicap of the baselines that the protocol does not need. Only the agent path
// is paced by the token bucket, so a paced agent (TransferRateBytesPerSec) keeps its streams
// there unless RawPath says otherwise.
const (
	defaultRawStreams    = 2
	defaultRawBatchBytes = 1 << 20
)

// rawViaNode: whether StageRaw streams data node to data node (RAW_PULL) or through the agents.
func (a *Agent) rawViaNode() bool {
	switch a.cfg.RawPath {
	case "node":
		return true
	case "agent":
		return false
	}
	return a.cfg.TransferRate <= 0
}

// pullRawViaNode has the data node pull locs (lists[i] names locs[i]) from the holders its
// postings in those lists record, in one request (the puller cut it: a second cut would part a
// page's vectors); Stats counts the vectors it installed (those it held already, fetched by
// queries meanwhile, are skipped by the node itself). No deadline of its own, only the step's:
// with --own-reads-first a holder whose queries keep its device busy admits the pull's reads only
// when they let up, minutes under load.
func (a *Agent) pullRawViaNode(ctx context.Context, locs, lists []uint32, vecBytes int) (transfer.Stats, error) {
	start := time.Now()
	installed, _, err := a.localBulk.RawPull(ctx, locs, lists)
	st := transfer.Stats{Vectors: int64(installed), Bytes: int64(installed) * int64(vecBytes)}
	if err != nil {
		return st, err
	}
	st.Elapsed = time.Since(start)
	return st, nil
}

// loadStreams is how many partitions a staging loads at once. A load is a few passes over the
// partition's postings on one of the data node's cores, bound by memory latency (Amazon 300M: 37M
// postings over 7M vectors a partition), so loads in parallel add up; the data node's PQ store
// takes its lock once per load, over the partition's distinct vectors.
const loadStreams = 8

// stagePQAndLoad brings the PQ codes the fetched partitions need, then loads the partitions,
// loadStreams at once: from a peer, the segments the data node received.
func (a *Agent) stagePQAndLoad(ctx context.Context, sources []protocol.Source, reply *protocol.StageReply) error {
	type load struct {
		p    int
		v    uint32
		mode nodeclient.LoadMode
	}
	var files []load // a bootstrap's, or a full rebuild's: segment files
	var pending []protocol.Source
	for _, src := range sources {
		if src.Kind != "peer" {
			// Bootstrap: the node copies what it lacks from the index. A full rebuild's partitions
			// (U14): the PQ codes from the generation's index, the raw vectors from their holders.
			mode := nodeclient.LoadIndex
			if src.Kind == "gen" {
				mode = nodeclient.LoadGeneration
			} else {
				// The PQ codes of them all first, in one pass over the index's file: a node's codes
				// are scattered over the whole of it, and the loads read them code by code. Not on a
				// node that started on a warmup snapshot's codes (rtier_node --pq-file): it has
				// them, and the pass would only list the segments to find that out; a load reads
				// from the file only a code the snapshot lacks.
				info, err := a.localBulk.Info(ctx)
				if err != nil {
					return fmt.Errorf("INFO before the PQ codes: %w", err)
				}
				if info.PQ.Restored == 0 {
					paths := make([]string, len(src.Partitions))
					for i, p := range src.Partitions {
						paths[i] = a.segmentPath(p, src.VersionOf(i))
					}
					if _, err := a.localBulk.PQFromIndex(ctx, paths); err != nil {
						return fmt.Errorf("PQ codes from the index: %w", err)
					}
				}
			}
			for i, p := range src.Partitions {
				files = append(files, load{p, src.VersionOf(i), mode})
			}
			continue
		}
		pending = append(pending, src)
	}
	if err := parallelLimit(ctx, len(files), loadStreams, func(ctx context.Context, k int) error {
		return a.loadPartition(ctx, files[k].p, files[k].v, files[k].mode)
	}); err != nil {
		return err
	}
	// A code that looked present when listed can be gone by the time its partition loads (it
	// was held only by an evicted partition that a query still used). The load then reports
	// it absent, and the codes of the partitions still to load are listed and pulled again.
	for round := 1; len(pending) > 0; round++ {
		if err := a.pullMissingPQ(ctx, pending, reply); err != nil {
			return err
		}
		type job struct{ src, i int }
		var jobs []job
		for s, src := range pending {
			for i := range src.Partitions {
				jobs = append(jobs, job{s, i})
			}
		}
		absent := make([]bool, len(jobs))
		if err := parallelLimit(ctx, len(jobs), loadStreams, func(ctx context.Context, k int) error {
			src := pending[jobs[k].src]
			err := a.installPartition(ctx, src.Partitions[jobs[k].i], src.VersionOf(jobs[k].i))
			if err != nil && nodeclient.IsPQAbsent(err) && round < maxPQRounds {
				absent[k] = true
				return nil
			}
			return err
		}); err != nil {
			return err
		}
		var retry []protocol.Source
		for s, src := range pending {
			var again []int
			var againV []uint32
			for k, j := range jobs {
				if j.src == s && absent[k] {
					again, againV = append(again, src.Partitions[j.i]), append(againV, src.VersionOf(j.i))
				}
			}
			if len(again) > 0 {
				src.Partitions, src.Versions = again, againV
				retry = append(retry, src)
			}
		}
		pending = retry
	}
	return nil
}

// A staging keeps pqStreams PULL_PQ requests in flight to each source, and pqPutters PQ_PUTs to
// its own data node: a worker hands the codes it pulled to a putter and asks its source for the
// next batch at once, so that neither end waits for the other (the node installs concurrent
// PQ_PUTs side by side, PQStore::Put). With 2 requests per source, each waiting for its own
// PQ_PUT, Amazon 300M's new nodes took 38-44 s for their 49M codes, at 80-110 MB/s, while
// neither end was half busy (2026-11-08).
const (
	pqStreams = 4
	pqPutters = 4
)

// pullMissingPQ has the data node list the PQ codes the sources' partitions need that it lacks
// (each under one source only) and pulls them from those sources as the listing streams in, in
// requests of up to DefaultPQBatch codes: the first codes come while the rest are listed.
func (a *Agent) pullMissingPQ(ctx context.Context, sources []protocol.Source, reply *protocol.StageReply) error {
	groups := make([][]nodeclient.Segment, len(sources))
	for i, src := range sources {
		for j, p := range src.Partitions {
			groups[i] = append(groups[i], nodeclient.Segment{Partition: p, Version: src.VersionOf(j)})
		}
	}
	parent := ctx
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var (
		mu    sync.Mutex
		first error
	)
	fail := func(err error) {
		mu.Lock()
		if first == nil {
			first = err
			cancel()
		}
		mu.Unlock()
	}
	// The PQ_PUTs. Not cancelled with ctx: pullMissingPQ returns once every one has been answered,
	// so that a cleanup that follows a failure (PQ_RELEASE) sees all the codes installed. After a
	// failure the putters only empty their queue.
	type put struct {
		ids   []uint32
		m     int
		codes []byte
	}
	puts := make(chan put, pqPutters)
	var putters sync.WaitGroup
	for range pqPutters {
		putters.Add(1)
		go func() {
			defer putters.Done()
			for pt := range puts {
				if ctx.Err() != nil {
					continue
				}
				pctx, pcancel := context.WithTimeout(context.WithoutCancel(ctx), 2*time.Minute)
				_, _, err := a.localBulk.PQPut(pctx, pt.ids, pt.m, pt.codes)
				pcancel()
				if err != nil {
					fail(fmt.Errorf("installing PQ codes: %w", err))
				}
			}
		}()
	}
	queues := make([]*idQueue, len(sources))
	var workers sync.WaitGroup
	for i := range sources {
		queues[i] = newIDQueue()
		for range pqStreams {
			workers.Add(1)
			go func() {
				defer workers.Done()
				pl := transfer.NewPuller(sources[i].Addr) // one connection for this worker's requests
				defer pl.Close()
				for {
					ids, ok := queues[i].pop()
					if !ok {
						return
					}
					if ctx.Err() != nil {
						continue // after a failure: only empties the queue
					}
					st, err := pl.PullPQ(ctx, ids, 0, func(ids []uint32, m int, codes []byte) error {
						select { // the codes are this batch's own: the putter may keep them
						case puts <- put{ids, m, codes}:
							return nil
						case <-ctx.Done():
							return ctx.Err()
						}
					})
					mu.Lock()
					reply.PQCodes += st.Codes
					reply.PQBytes += st.Bytes
					mu.Unlock()
					if err != nil && ctx.Err() == nil {
						fail(fmt.Errorf("PQ codes from %s: %w", sources[i].Addr, err))
					}
				}
			}()
		}
	}
	if err := a.localBulk.PQMissing(ctx, groups, func(g int, ids []uint32) error {
		for lo := 0; lo < len(ids); lo += transfer.DefaultPQBatch {
			queues[g].push(ids[lo:min(lo+transfer.DefaultPQBatch, len(ids))])
		}
		return nil
	}); err != nil {
		fail(fmt.Errorf("listing the PQ codes to fetch: %w", err))
	}
	for _, q := range queues {
		q.close()
	}
	workers.Wait()
	close(puts)
	putters.Wait()
	if first != nil {
		return first
	}
	// Cancelled from outside once the listing was done: the workers and putters stopped early,
	// and a failed pull or put after that is not recorded as the cause.
	return parent.Err()
}

// idQueue holds the IDs a PQ listing named for one source until that source's workers pull them.
// push never waits: the listing streams from the data node source after source, and a reader
// held up by one source's workers would hold back the IDs of every source listed after it, so
// that the sources took turns (2026-11-08: a new node with 6 partitions from n1 and 2 from n2
// pulled from n2 only once n1 was done). The queue holds at most the IDs of the codes the node
// lacks, 4 bytes each: 196 MB for Amazon 300M's 49M codes per new node, at the worst.
type idQueue struct {
	mu      sync.Mutex
	ready   *sync.Cond
	batches [][]uint32
	closed  bool
}

func newIDQueue() *idQueue {
	q := &idQueue{}
	q.ready = sync.NewCond(&q.mu)
	return q
}

func (q *idQueue) push(ids []uint32) {
	q.mu.Lock()
	q.batches = append(q.batches, ids)
	q.mu.Unlock()
	q.ready.Signal()
}

// close: no more pushes; the workers take what is left, then pop reports the end.
func (q *idQueue) close() {
	q.mu.Lock()
	q.closed = true
	q.mu.Unlock()
	q.ready.Broadcast()
}

// pop takes the oldest batch, waiting for one; false once the queue is closed and empty.
func (q *idQueue) pop() ([]uint32, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for len(q.batches) == 0 && !q.closed {
		q.ready.Wait()
	}
	if len(q.batches) == 0 {
		return nil, false
	}
	b := q.batches[0]
	q.batches[0] = nil // the slice's array outlives the batch
	q.batches = q.batches[1:]
	return b, true
}

// loadPartition loads the segment file of version v of partition p as that version.
func (a *Agent) loadPartition(ctx context.Context, p int, v uint32, mode nodeclient.LoadMode) error {
	if err := a.localLoad.LoadPartition(ctx, p, v, a.segmentPath(p, v), mode); err != nil {
		return fmt.Errorf("load partition %d at version %d: %w", p, v, err)
	}
	a.mu.Lock()
	a.resident[p] = true
	a.mu.Unlock()
	return nil
}

// installPartition loads the segment of version v of partition p the data node received from
// its owner.
func (a *Agent) installPartition(ctx context.Context, p int, v uint32) error {
	if err := a.localLoad.SegmentInstall(ctx, p, v); err != nil {
		return fmt.Errorf("install partition %d at version %d: %w", p, v, err)
	}
	a.mu.Lock()
	a.resident[p] = true
	a.mu.Unlock()
	return nil
}

// segmentPath is where the segment file of version v of partition p goes on this node.
func (a *Agent) segmentPath(p int, v uint32) string {
	path, _ := filepath.Abs(filepath.Join(a.partDir(), partitioning.SegmentNameV(p, v)))
	return path
}

// parallel runs fn(ctx, 0..n-1) concurrently and returns the first error; the context passed
// to fn is cancelled as soon as one call fails.
func parallel(ctx context.Context, n int, fn func(ctx context.Context, i int) error) error {
	return parallelLimit(ctx, n, n, fn)
}

// parallelLimit is parallel with at most limit calls running at once; once one fails, or ctx
// ends, no more start.
func parallelLimit(ctx context.Context, n, limit int, fn func(ctx context.Context, i int) error) error {
	inner, cancel := context.WithCancel(ctx)
	defer cancel()
	var (
		wg    sync.WaitGroup
		mu    sync.Mutex
		first error
	)
	sem := make(chan struct{}, max(limit, 1))
	started := 0
	for ; started < n; started++ {
		select {
		case sem <- struct{}{}:
		case <-inner.Done():
		}
		if inner.Err() != nil {
			break
		}
		i := started
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			if err := fn(inner, i); err != nil {
				mu.Lock()
				if first == nil {
					first = err
					cancel()
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if first == nil && started < n {
		first = ctx.Err() // ended before every call started
	}
	return first
}

// StageRaw: stream in the raw vectors that the listed partitions (loaded already) name and the
// data node lacks -- the lazy half of a migration (U9). Until a vector arrives, a query that
// needs it has the data node fetch it from its holder on demand. The data node lists every
// missing vector once, with the node its postings say holds it, as a stream (RAW_MISSING), and
// once the listing is in, each holder's vectors are pulled in the order of their locations
// (rawPuller); before each request the node checks again what it still lacks, so that a vector a
// query fetched meanwhile is not sent again (only the requests in flight can still bring one
// twice). On the agent path the pulls run at the requested class on the holders' buckets
// (background by default: after the flip, the stream takes only the bandwidth nothing else
// needs); the node path has no bucket and no class.
func (a *Agent) handleStageRaw(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.StageRawReq](body)
	if err != nil {
		return nil, err
	}
	if err := checkVersions(req.Sources); err != nil {
		return nil, err
	}
	class, err := transfer.ParseClass(req.Priority)
	if err != nil {
		return nil, err
	}
	if a.beforeRaw != nil {
		if err := a.beforeRaw(); err != nil {
			return nil, err
		}
	}
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout())
	defer cancel()
	start := time.Now()
	var parts []int
	for _, src := range req.Sources {
		if src.Kind != "peer" {
			return nil, fmt.Errorf("StageRaw: source kind %q: raw vectors are streamed from peers", src.Kind)
		}
		parts = append(parts, src.Partitions...)
	}
	p, err := a.newRawPuller(ctx, class)
	if err != nil {
		return nil, err
	}
	if err := a.localBulk.RawMissing(p.ctx, parts, func(groups []nodeclient.RawRefs) error {
		for _, g := range groups {
			p.add(g)
		}
		return nil
	}); err != nil {
		p.cancel()
		return nil, fmt.Errorf("listing the raw vectors to fetch: %w", err)
	}
	reply, err := p.wait()
	if err == nil {
		err = a.syncRaw(ctx)
	}
	reply.Seconds = time.Since(start).Seconds()
	if err != nil {
		return nil, err
	}
	return reply, nil
}

// syncRaw ends a stream or a drain: it returns once what they brought is on the data node's SSD
// (RAW_SYNC). Their installs go through the page cache, and when the last write returns the
// kernel still holds part of the copy in memory -- up to a tenth of the machine's memory by
// default, about 17 GB on the new owner of Amazon 300M's hottest partitions (c240g5, 192 GB).
// Flipped then, that node wrote it out for 9 minutes while it served, its re-rankings ten times
// slower than the other nodes', and the cluster answered a quarter less than its 8 nodes can
// (results/cloudlab-gpu/2026-12-03/amazon-4to8-1200s). So a copy is done when it is on the new
// node's disk (2026-12-04; from 2026-12-02 until then: when its last write returned), and a
// leaving node may go offline when what it alone held is on the others' disks.
func (a *Agent) syncRaw(ctx context.Context) error {
	start := time.Now()
	if err := a.localBulk.RawSync(ctx); err != nil {
		return fmt.Errorf("syncing the raw vectors: %w", err)
	}
	a.reg.Counter("raw.sync_ms").Add(time.Since(start).Milliseconds())
	return nil
}

// DrainRaw: before nodes leave (U9), take over the raw vectors that this node's postings say
// only they hold, so that they can go offline. Postings naming a leaving node whose vector is
// here already are made to name this node; the others are pulled from it, as StageRaw pulls.
// Then no posting here names it: a second look repoints what the pull brought (the postings of
// other lists naming the same vectors, and what a pull through the agents installed) and must
// find nothing left to pull.
func (a *Agent) handleDrainRaw(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.DrainRawReq](body)
	if err != nil {
		return nil, err
	}
	class, err := transfer.ParseClass(req.Priority)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout())
	defer cancel()
	a.learnNodes(req.Nodes)
	if a.beforeDrain != nil {
		if err := a.beforeDrain(); err != nil {
			return nil, err
		}
	}
	start := time.Now()
	var reply protocol.StageReply
	for _, from := range req.From {
		p, err := a.newRawPuller(ctx, class)
		if err != nil {
			return nil, err
		}
		repointed, err := a.localBulk.RawHeldBy(p.ctx, uint16(from), func(m nodeclient.RawRefs) error {
			p.add(m)
			return nil
		})
		if err != nil {
			p.cancel()
			return nil, fmt.Errorf("draining node %d: %w", from, err)
		}
		st, err := p.wait()
		reply.Repointed += int64(repointed)
		reply.RawVectors += st.RawVectors
		reply.RawBytes += st.RawBytes
		if err != nil {
			return nil, fmt.Errorf("draining node %d: %w", from, err)
		}
		left := 0
		again, err := a.localBulk.RawHeldBy(ctx, uint16(from), func(m nodeclient.RawRefs) error {
			left += len(m.Locs)
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("draining node %d: %w", from, err)
		}
		reply.Repointed += int64(again)
		if left > 0 {
			return nil, fmt.Errorf("draining node %d: %d raw vectors are still only there", from, left)
		}
	}
	if err := a.syncRaw(ctx); err != nil {
		return nil, err
	}
	reply.Seconds = time.Since(start).Seconds()
	return reply, nil
}

func (a *Agent) handleFetchExtra(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.FetchExtraReq](body)
	if err != nil {
		return nil, err
	}
	if req.Extra < 0 || req.Extra > math.MaxUint32 {
		return nil, fmt.Errorf("FetchExtra %d out of range", req.Extra)
	}
	from := make([]uint16, len(req.From))
	for i, id := range req.From {
		from[i] = uint16(id)
	}
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout()) // off waits for the request in flight
	defer cancel()
	if req.Refill < 0 || req.Refill > math.MaxUint32 {
		return nil, fmt.Errorf("FetchExtra refill %d out of range", req.Refill)
	}
	return struct{}{}, a.localBulk.FetchExtra(ctx, uint32(req.Extra), uint32(req.Refill), from)
}

// rawPuller brings raw vectors into the data node once their listing (RAW_MISSING, RAW_HELD_BY)
// is in: each holder's in the order of their locations, in requests of about RawBatchBytes,
// RawStreams at once per holder, data node to data node (RAW_PULL: the data node asks the holders
// its postings record) or through the agents (PULL_RAW from the holder's bulk port, at class on
// its bucket).
//
// The order is for the disk the vectors are written to. A listing names them list by list, each
// at the first posting that names it, and a partition's postings name vectors all over the page
// file (its lists' replicas lie in other lists' buckets). Pulled in that order, a page that holds
// several vectors comes in several requests (2.9 on Amazon 300M, 8.6 on SPACEV-1B) and a
// request writes runs of 1.2 adjacent pages; by location every page comes whole, in one request,
// next to its neighbours (runs of 3-5 pages), so the file system allocates and writes them
// together (results/bulk-write-2026-12-01). Until 2026-10-21 the node sorted the whole listing
// itself, in one frame; streaming it gave the order up, and this brings it back at 8 to 12 bytes
// a listed vector until its range is pulled.
//
// The listing is kept in ranges of the raw file, rawRangePages pages each, and a range is sorted
// when its turn comes, beside the pulls: sorting all of it first would hold them back (25 s on
// a laptop's core for the 149M vectors a new node lists on SPACEV-1B).
//
// The listing names every vector once, so none comes twice -- but for one a query fetches while
// its request is in flight, which is why a request is kept to a fraction of a second at the
// paced rates, and still large enough to amortize the round trip and the check before it.
type rawPuller struct {
	a                 *Agent
	ctx               context.Context
	cancel            context.CancelFunc
	class             transfer.Class
	viaNode           bool
	batch             int    // locations per request
	perPage           uint64 // locations per page of the raw file
	vecBytes, streams int
	start             time.Time

	// By holder, then by range of the raw file, as listed: a location << 32 | a list that names it.
	listed map[uint16][][]uint64

	mu    sync.Mutex
	reply protocol.StageReply
	first error
}

func (a *Agent) newRawPuller(ctx context.Context, class transfer.Class) (*rawPuller, error) {
	streams, batchBytes := a.cfg.RawStreams, a.cfg.RawBatchBytes
	if streams <= 0 {
		streams = defaultRawStreams
	}
	if batchBytes <= 0 {
		batchBytes = defaultRawBatchBytes
	}
	vecBytes := 0
	if info, err := a.localBulk.Info(ctx); err == nil {
		vecBytes = info.Raw.VecBytes
	}
	batch := transfer.DefaultRawBatch
	if vecBytes > 0 {
		batch = max(64, batchBytes/vecBytes)
	}
	viaNode := a.rawViaNode()
	if viaNode && vecBytes <= 0 {
		return nil, errors.New("the data node does not report its raw-vector size")
	}
	ctx, cancel := context.WithCancel(ctx)
	return &rawPuller{a: a, ctx: ctx, cancel: cancel, class: class, viaNode: viaNode, batch: batch,
		perPage: max(1, a.manifest.Load().VectorsPerPage), vecBytes: vecBytes, streams: streams,
		start: time.Now(), listed: map[uint16][][]uint64{}}, nil
}

// rawRangePages is how many pages of the raw file a range of a puller's listing covers.
const rawRangePages = 1 << 16

// add takes a frame of the listing: g's vectors, to pull from their holder (wait). The listing
// calls it from one goroutine.
func (p *rawPuller) add(g nodeclient.RawRefs) {
	ranges := p.listed[g.Holder]
	for i, loc := range g.Locs {
		r := int(uint64(loc) / p.perPage / rawRangePages)
		for r >= len(ranges) {
			ranges = append(ranges, nil)
		}
		ranges[r] = append(ranges[r], uint64(loc)<<32|uint64(g.Lists[i]))
	}
	p.listed[g.Holder] = ranges
}

// eachRawRequest cuts a holder's listing (ranges, in the file's order, each as listed) into
// requests in the order of the locations and hands them to send until it returns false. A
// request ends after batch locations, and then at the end of the page the last of them is on,
// since a page that two requests shared would be written twice; a range's last request ends
// with the range, which ends with a page. A range is sorted in place when it is reached and
// dropped when it is sent.
func eachRawRequest(ranges [][]uint64, batch int, perPage uint64, send func(locs, lists []uint32) bool) {
	for r, keys := range ranges {
		slices.Sort(keys)
		for lo := 0; lo < len(keys); {
			hi := min(lo+batch, len(keys))
			for hi < len(keys) && (keys[hi]>>32)/perPage == (keys[hi-1]>>32)/perPage {
				hi++
			}
			locs, lists := make([]uint32, hi-lo), make([]uint32, hi-lo)
			for i, k := range keys[lo:hi] {
				locs[i], lists[i] = uint32(k>>32), uint32(k)
			}
			if !send(locs, lists) {
				return
			}
			lo = hi
		}
		ranges[r] = nil
	}
}

// pullFrom pulls a holder's listing from it, streams requests in flight.
func (p *rawPuller) pullFrom(holder uint16, ranges [][]uint64) {
	q := make(chan nodeclient.RawRefs)
	var wg sync.WaitGroup
	for range p.streams {
		wg.Add(1)
		go func() {
			defer wg.Done()
			p.run(q)
		}()
	}
	eachRawRequest(ranges, p.batch, p.perPage, func(locs, lists []uint32) bool {
		select {
		case q <- nodeclient.RawRefs{Holder: holder, Locs: locs, Lists: lists}:
			return true
		case <-p.ctx.Done(): // a pull failed, or the step's time is up
			return false
		}
	})
	close(q)
	wg.Wait()
}

func (p *rawPuller) run(q chan nodeclient.RawRefs) {
	var pl *transfer.Puller // the agent path: this worker's connection to the holder, kept across its requests
	defer func() {
		if pl != nil {
			pl.Close()
		}
	}()
	for r := range q {
		if p.ctx.Err() != nil {
			continue // after a failure: only empties the queue
		}
		var st transfer.Stats
		var err error
		switch {
		case p.viaNode:
			st, err = p.a.pullRawViaNode(p.ctx, r.Locs, r.Lists, p.vecBytes)
		default:
			if pl == nil {
				pl, err = p.puller(r.Holder)
			}
			if err == nil {
				st, err = p.pull(pl, r)
			}
		}
		p.mu.Lock()
		p.reply.RawVectors += st.Vectors
		p.reply.RawBytes += st.Bytes
		if err != nil && p.first == nil {
			p.first = fmt.Errorf("raw vectors from node %d: %w", r.Holder, err)
			p.cancel()
		}
		p.mu.Unlock()
	}
}

// puller is a connection to holder's bulk port.
func (p *rawPuller) puller(holder uint16) (*transfer.Puller, error) {
	n, ok := p.a.nodeInfo(placement.NodeID(holder))
	if !ok {
		return nil, errors.New("this agent does not know the node's address")
	}
	return transfer.NewPuller(n.BulkAddr), nil
}

// pull brings r's vectors through the agents, on pl.
func (p *rawPuller) pull(pl *transfer.Puller, r nodeclient.RawRefs) (transfer.Stats, error) {
	ctx := p.ctx
	still := func(locs []uint32) ([]uint32, error) { return p.a.localBulk.RawAbsent(ctx, locs) }
	return pl.PullRaw(ctx, r.Locs, len(r.Locs), p.class, still, func(locs []uint32, vb int, vecs []byte) error {
		pctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
		defer cancel()
		_, _, err := p.a.localBulk.RawPut(pctx, locs, vb, vecs)
		return err
	})
}

// wait pulls what was listed, from every holder at once, and returns what the pulls brought.
func (p *rawPuller) wait() (protocol.StageReply, error) {
	// What the pulls waited for: the listing.
	p.a.reg.Counter("bulk.raw_listing_ms").Add(time.Since(p.start).Milliseconds())
	var wg sync.WaitGroup
	for holder, ranges := range p.listed {
		wg.Add(1)
		go func() {
			defer wg.Done()
			p.pullFrom(holder, ranges)
		}()
	}
	wg.Wait()
	p.listed = nil
	p.mu.Lock()
	first := p.first
	if first == nil {
		first = p.ctx.Err() // the step's time ran out between two requests
	}
	p.mu.Unlock()
	p.cancel()
	reply := p.reply
	reply.Bytes = reply.RawBytes
	p.a.reg.Counter("bulk.bytes_received").Add(reply.RawBytes)
	p.a.reg.Counter("bulk.raw_vectors_received").Add(reply.RawVectors)
	return reply, first
}

// StageGraph: the navigation graph for this node's data node (the entry role's prerequisite).
// Queries search it only in memory, so it never goes through a disk here: from a peer it comes
// from that entry's memory, at the epoch's graph version with the patches of major epochs (U14)
// merged in it, straight into the data node's, which builds it as the bytes arrive. The pull runs
// at the priority the controller asks for -- background by default: then it moves nothing while
// its source or this node stages posting lists or PQ codes (graphYield), and does not wait for
// raw vectors. A local source is the index's own file: a bootstrap, which the data node reads
// where it lies.
func (a *Agent) handleStageGraph(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.StageGraphReq](body)
	if err != nil {
		return nil, err
	}
	class, err := transfer.ParseClass(req.Priority)
	if err != nil {
		return nil, err
	}
	if a.beforeGraph != nil {
		if err := a.beforeGraph(); err != nil {
			return nil, err
		}
	}
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout())
	defer cancel()
	var st transfer.Stats
	switch req.Source.Kind {
	case "local":
		if req.Graph != 0 {
			return nil, fmt.Errorf("graph version %d: an index directory holds only the build's graph", req.Graph)
		}
		path, _ := filepath.Abs(filepath.Join(req.Source.Dir, navgraph.File))
		fi, err := os.Stat(path)
		if err != nil {
			return nil, err
		}
		start := time.Now()
		if err := a.localBulk.LoadGraph(ctx, path); err != nil {
			return nil, err
		}
		st = transfer.Stats{Files: 1, Bytes: fi.Size(), Elapsed: time.Since(start)}
	case "peer":
		var gate func(context.Context) error // this end's half of the yield; the source holds its own
		if class == transfer.Background {
			gate = a.yield.Wait
		}
		st, err = transfer.PullGraph(ctx, req.Source.Addr, req.Graph, a.cfg.ChunkBytes, class, gate,
			func(ctx context.Context, off int64, data []byte) error {
				_, err := a.localBulk.GraphPut(ctx, off, data)
				return err
			})
		if err == nil {
			err = a.localBulk.GraphInstall(ctx, req.Graph, st.Bytes)
		}
		if err != nil {
			// The part that arrived would hold its memory until the next graph: dropped now.
			if _, derr := a.localBulk.GraphPut(context.WithoutCancel(ctx), 0, nil); derr != nil {
				log.Printf("agent: dropping a partial graph: %v", derr)
			}
			return nil, err
		}
	default:
		return nil, fmt.Errorf("unknown source kind %q", req.Source.Kind)
	}
	a.setReady(config.RoleEntry)
	a.reg.Counter("bulk.bytes_received").Add(st.Bytes)
	return protocol.StageReply{Bytes: st.Bytes, Seconds: st.Elapsed.Seconds()}, nil
}

// GraphPatch (U14 major epochs): once no query searches the graph without the patch -- the
// controller calls this after the grace period -- the entry merges it in place: queries
// searching through the patch go on meanwhile. A later entry's graph transfer then takes the
// merged graph from memory. With Drop (a commit that did not flip), it unstages it.
func (a *Agent) handleGraphPatch(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.GraphPatchReq](body)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout()) // a merge in place grows with the graph
	defer cancel()
	if req.Drop {
		_, err := a.localBulk.PatchDrop(ctx, req.Version)
		return struct{}{}, err
	}
	return struct{}{}, a.localBulk.PatchMerge(ctx, req.Version) // a no-op when merged already (a retry)
}

func (a *Agent) handleInstallEpoch(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.InstallEpochReq](body)
	if err != nil || req.Table == nil {
		return nil, fmt.Errorf("bad InstallEpoch request: %v", err)
	}
	a.learn(req.Table)
	if a.beforeInstall != nil {
		a.beforeInstall(req.Table.Epoch)
	}
	if err := a.tracker.Install(req.Table); err != nil {
		return nil, err
	}
	log.Printf("agent %s: installed epoch %d", a.cfg.Name, req.Table.Epoch)
	return struct{}{}, nil
}

func (a *Agent) handleWaitDrained(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.WaitDrainedReq](body)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout())
	defer cancel()
	return struct{}{}, a.tracker.WaitDrained(ctx, req.Epoch)
}

// Evict: drop partitions from the data node -- every version of their lists, and what it
// received of them -- and delete the segment files a bootstrap or a rebuild put here. The
// controller calls this only after the grace period, so no query can still route here for them. Their PQ codes and raw vectors stay on the data node as a cache (vectors
// are immutable: an update deletes and inserts, U14): a later reconfiguration that brings them
// back needs no transfer, and the new owner can still fetch the raw vectors from here.
func (a *Agent) handleEvict(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.EvictReq](body)
	if err != nil {
		return nil, err
	}
	// An eviction drops a reference per posting (the PQ store's reclaimer): a whole partition
	// takes seconds at a billion vectors, past a request's default timeout.
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout())
	defer cancel()
	if req.ReleaseStagedPQ {
		// Rollback of an aborted staging: stop a staging still running here first, so that it
		// neither loads a partition after this eviction nor installs codes after the release.
		if err := a.stopStaging(ctx); err != nil {
			return nil, err
		}
	}
	for _, p := range req.Partitions {
		if _, err := a.localBulk.EvictPartition(ctx, p); err != nil {
			return nil, err
		}
		files, err := partitioning.Files(a.manifest.Load(), p)
		if err != nil {
			return nil, err
		}
		later, err := filepath.Glob(filepath.Join(a.partDir(), partitioning.SegmentVersionsGlob(p)))
		if err != nil {
			return nil, err
		}
		for _, f := range files {
			later = append(later, filepath.Join(a.partDir(), f))
		}
		for _, f := range later {
			if err := os.Remove(f); err != nil && !os.IsNotExist(err) {
				return nil, err
			}
		}
		a.mu.Lock()
		delete(a.resident, p)
		a.mu.Unlock()
	}
	if req.ReleaseStagedPQ {
		if _, err := a.localBulk.PQRelease(ctx); err != nil {
			return nil, err
		}
	}
	return struct{}{}, nil
}

// forgetBatch bounds the IDs of one FORGET (its frame).
const forgetBatch = 1 << 22

// DropVersions: an update batch's reclaim on this node (U14), after the grace period of the
// epochs that read the replaced versions. First the deleted vectors: their PQ codes go now
// where nothing names them, and the ones the replaced versions name are marked, so that they go
// with those versions below instead of becoming cached codes -- a deleted vector is no cache.
// Then the replaced versions go, with the segment file a bootstrap left for one; the partitions
// stay resident at their newer versions.
func (a *Agent) handleDropVersions(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.DropVersionsReq](body)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout()) // as an eviction: a reference per posting
	defer cancel()
	for lo := 0; lo < len(req.Deleted); lo += forgetBatch {
		if _, err := a.localBulk.ForgetVectors(ctx, req.Deleted[lo:min(lo+forgetBatch, len(req.Deleted))], true); err != nil {
			return nil, fmt.Errorf("freeing the PQ codes of deleted vectors: %w", err)
		}
	}
	for _, pv := range req.Versions {
		if _, err := a.localBulk.DropVersion(ctx, pv.Partition, pv.Version); err != nil {
			return nil, fmt.Errorf("drop partition %d at version %d: %w", pv.Partition, pv.Version, err)
		}
		if err := os.Remove(a.segmentPath(pv.Partition, pv.Version)); err != nil && !os.IsNotExist(err) {
			return nil, err
		}
	}
	return struct{}{}, nil
}

func (a *Agent) handleSetAdmission(ctx context.Context, body json.RawMessage) (any, error) {
	req, err := ctrl.Decode[protocol.SetAdmissionReq](body)
	if err != nil {
		return nil, err
	}
	a.paused.Store(req.Paused)
	return struct{}{}, nil
}

func (a *Agent) handleWaitIdle(ctx context.Context, _ json.RawMessage) (any, error) {
	ctx, cancel := context.WithTimeout(ctx, a.stepTimeout())
	defer cancel()
	return struct{}{}, a.tracker.WaitIdle(ctx)
}

func (a *Agent) handleStatus(ctx context.Context, _ json.RawMessage) (any, error) {
	st := protocol.NodeStatus{ID: a.ID(), Name: a.cfg.Name, Paused: a.paused.Load(), Ready: map[string]bool{}}
	if t := a.tracker.Current(); t != nil {
		st.Epoch = t.Epoch
	}
	a.mu.Lock()
	for r, ok := range a.ready {
		st.Ready[r] = ok
	}
	for p := range a.resident {
		st.Resident = append(st.Resident, p)
	}
	a.mu.Unlock()
	sort.Ints(st.Resident)
	if info, err := a.localBulk.Info(ctx); err == nil {
		st.GraphLoaded = info.GraphLoaded
		st.Graph, st.GraphPatch = info.Graph.Version, info.Graph.Patch
		st.Generation = info.Generation
		st.RawFetched = info.Raw.FetchedOnDemand()
		st.RawFetchedBytes = st.RawFetched * uint64(info.Raw.VecBytes)
		st.ExtraDone, st.ExtraFetched = info.Fetch.Extra.Done, info.Fetch.Extra.Fetched
		for _, pv := range info.Versions {
			st.Versions = append(st.Versions, protocol.PartitionVersion{Partition: int(pv[0]), Version: pv[1]})
		}
	}
	return st, nil
}
