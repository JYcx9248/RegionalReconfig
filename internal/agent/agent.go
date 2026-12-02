// Package agent is the per-node agent (Go) that sits next to the C++ data-node service.
//
// It is Koala's worker with the dataflow parts removed (worker/worker.go,
// worker/controlPlane.go): it registers with the controller, executes control commands
// (stage, install epoch, drain, evict), serves client queries as an entry node, aggregates
// queries, serves its files to peers over the bulk-transfer port, and reports metrics.
//
// Roles and their readiness (staged in this order when a node joins):
//
//	aggregator  connections to the data nodes of the next epoch      StageAggregator
//	data        its partitions' posting lists and PQ codes loaded     StagePartitions
//	entry       the navigation graph, from an entry's memory           StageGraph
//
// A role is active once the controller installs an epoch that lists the node in that role. The
// raw vectors of a data node's new partitions are not a readiness condition: its rtier_node
// fetches the ones a query needs on demand from the holders their postings record (the lazy
// protocol, which moves nothing else); the baselines stream the rest in with StageRaw
// (lazy-stream after the flip, copy-then-flip before it), and DrainRaw takes over, before a
// scale-in returns, what only the nodes that leave hold.
package agent

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"rtier/internal/config"
	"rtier/internal/ctrl"
	"rtier/internal/epoch"
	"rtier/internal/metrics"
	"rtier/internal/nodeclient"
	"rtier/internal/partitioning"
	"rtier/internal/placement"
	"rtier/internal/protocol"
	"rtier/internal/query"
	"rtier/internal/syncflag"
	"rtier/internal/transfer"
)

// Options holds test hooks.
type Options struct {
	// Strategy overrides cfg.Strategy. Tests inject a fake here; production leaves it nil
	// (the global top-n strategy is open question U5).
	Strategy query.Strategy
	// Selector overrides cfg.Selector (tests).
	Selector query.Selector
	// BeforeInstall, when set, runs before the agent installs an epoch. Tests hold it to make
	// this node install an epoch later than the others.
	BeforeInstall func(epoch uint64)
	// BeforeGraph, when set, runs before the agent fetches the navigation graph; an error
	// fails the staging. Tests hold it to delay the graph, or fail it.
	BeforeGraph func() error
	// BeforeRaw, when set, runs before the agent streams raw vectors in (StageRaw); an error
	// fails it. Tests hold it so that queries must fetch raw vectors on demand.
	BeforeRaw func() error
	// BeforeDrain, when set, runs before the agent drains the nodes that leave (DrainRaw); an
	// error fails it. Tests hold it so that queries fetch from those nodes meanwhile.
	BeforeDrain func() error
}

// Agent is one node's agent.
type Agent struct {
	cfg config.Agent
	// The manifest of the index generation the node runs (U14 full rebuild: SwitchGeneration).
	manifest   atomic.Pointer[partitioning.Manifest]
	generation atomic.Uint32
	tracker    *epoch.Tracker
	agg        *query.Aggregator
	selector   query.Selector
	limiter    *transfer.TokenBucket
	bulk       *transfer.Server
	yield      *graphYield // the graph's transfers wait while data moves here (U16)
	reg        *metrics.Registry
	// The local data node, twice. Queries (NAVIGATE, and FILTER/RERANK through peer) use local;
	// everything else -- serving peers' pulls, installing what arrives, loads, evictions, INFO --
	// uses localBulk, so that it never waits for one of local's connections behind a backlog of
	// queries (a raw-vector stream served through local crawled at a few MB/s under an
	// open-loop overload while the data node answered each request in under a millisecond).
	local     *nodeclient.Client
	localBulk *nodeclient.Client
	// Loads of partitions (LOAD_PARTITION, SEGMENT_INSTALL), loadStreams at once: each holds its
	// connection for seconds, and has one of its own, so that serving peers and INFO never wait
	// behind a staging's loads.
	localLoad *nodeclient.Client

	beforeInstall func(epoch uint64) // test hooks (Options)
	beforeGraph   func() error
	beforeRaw     func() error
	beforeDrain   func() error

	id         atomic.Uint32
	paused     atomic.Bool
	info       epoch.NodeInfo
	conn       *ctrl.Conn
	cancel     context.CancelFunc
	Registered *syncflag.SyncFlag // signaled once the controller assigned an ID

	mu       sync.Mutex
	ready    map[string]bool
	resident map[int]bool
	addrs    map[placement.NodeID]epoch.NodeInfo
	peers    map[string]*nodeclient.Client // data-node clients by address
	aggs     map[string]*query.Client      // remote aggregators by query address
	stagings map[*stagingRun]struct{}      // StagePartitions calls in flight

	sampleMu   sync.Mutex // recent client queries (keep), for a planner's window
	sample     []protocol.SampledQuery
	sampleNext int
}

// stagingRun is one StagePartitions call in flight; a rollback stops it before cleaning up.
type stagingRun struct {
	cancel context.CancelFunc
	done   chan struct{}
}

// New validates the configuration and prepares an agent; Run starts it.
func New(cfg config.Agent, opts Options) (*Agent, error) {
	for name, v := range map[string]string{
		"ControllerAddr": cfg.Controller, "-node": cfg.NodeAddr,
		"PartitionsDir": cfg.PartitionsDir, "-work": cfg.WorkDir,
	} {
		if v == "" {
			return nil, fmt.Errorf("agent: %s is required", name)
		}
	}
	// A listing (PQ_MISSING, RAW_MISSING, RAW_HELD_BY) holds one connection to the data node for
	// as long as it streams, and the pulls a PQ listing feeds meanwhile need another for their
	// PQ_PUT: with a single slot the two would wait for each other until a timeout.
	if cfg.NodeConns < 2 {
		return nil, fmt.Errorf("agent: NodeConns is %d: at least 2", cfg.NodeConns)
	}
	m, err := partitioning.LoadManifest(cfg.PartitionsDir)
	if err != nil {
		return nil, err
	}
	strategy := opts.Strategy
	if strategy == nil {
		if strategy, err = query.NewStrategy(cfg.Strategy); err != nil {
			// Keep running as a data node; queries fail loudly with this error.
			log.Printf("agent %s: %v; this node cannot aggregate queries", cfg.Name, err)
			strategy = failingStrategy{err}
		}
	}
	selector := opts.Selector
	if selector == nil {
		if selector, err = query.NewSelector(cfg.Selector); err != nil {
			return nil, err
		}
	}
	adapter, err := transfer.NewAdapter(cfg.TransferAdapter, cfg.TransferRate)
	if err != nil {
		return nil, err
	}
	rate, err := adapter.Rate(transfer.Observation{})
	if err != nil {
		return nil, err
	}
	switch cfg.RawPath {
	case "", "node", "agent":
	default:
		return nil, fmt.Errorf("agent: RawPath %q: want \"node\" or \"agent\"", cfg.RawPath)
	}
	a := &Agent{
		cfg:           cfg,
		tracker:       epoch.NewTracker(),
		selector:      selector,
		beforeInstall: opts.BeforeInstall,
		beforeGraph:   opts.BeforeGraph,
		beforeRaw:     opts.BeforeRaw,
		beforeDrain:   opts.BeforeDrain,
		limiter:       transfer.NewTokenBucket(rate, 0),
		reg:           metrics.NewRegistry(),
		Registered:    syncflag.NewSyncFlag(),
		ready:         map[string]bool{},
		resident:      map[int]bool{},
		addrs:         map[placement.NodeID]epoch.NodeInfo{},
		peers:         map[string]*nodeclient.Client{},
		aggs:          map[string]*query.Client{},
		stagings:      map[*stagingRun]struct{}{},
	}
	a.manifest.Store(m)
	a.agg = &query.Aggregator{Nodes: a, Strategy: strategy}
	a.bulk = &transfer.Server{Root: cfg.WorkDir, Limiter: a.limiter, ChunkBytes: cfg.ChunkBytes}
	a.yield = &graphYield{dataMoving: a.dataMoving, poll: graphPoll,
		// Every wait, at either end: how much later the graph arrived for the data.
		waited: func(d time.Duration) { a.reg.Counter("graph.yield_ms").Add(d.Milliseconds()) }}
	a.bulk.Yield = func() error {
		// A pull being served has no context of its own: a wait ends at the step timeout.
		ctx, cancel := context.WithTimeout(context.Background(), a.stepTimeout())
		defer cancel()
		return a.yield.Wait(ctx)
	}
	// The graph a new entry pulls from here comes from the data node's memory, where queries
	// search it, and so do the posting lists of a partition that moves to another node: no file
	// of either is kept for peers (U16).
	a.bulk.Graph = func(ctx context.Context, version uint32, off int64, n int) ([]byte, int64, uint64, error) {
		return a.localBulk.GraphGet(ctx, version, off, n)
	}
	a.bulk.Segment = func(ctx context.Context, p int, v uint32, off int64, n int) ([]byte, int64, uint64, error) {
		return a.localBulk.SegmentGet(ctx, p, v, off, n)
	}
	return a, nil
}

// Counter returns the current value of one of the agent's counters (e.g. "entry.forwarded").
func (a *Agent) Counter(name string) int64 { return a.reg.Counter(name).Load() }

// ID is the node ID assigned at registration.
func (a *Agent) ID() placement.NodeID { return placement.NodeID(a.id.Load()) }

// Info is how other nodes reach this node (valid after registration).
func (a *Agent) Info() epoch.NodeInfo { return a.info }

// Run starts the agent and blocks until ctx ends or the controller connection is lost.
func (a *Agent) Run(ctx context.Context) error {
	ctx, cancel := context.WithCancel(ctx)
	a.cancel = cancel
	defer cancel()
	if err := os.MkdirAll(a.partDir(), 0o755); err != nil {
		return err
	}

	a.local = nodeclient.New(a.cfg.NodeAddr, a.cfg.NodeConns)
	defer a.local.Close()
	a.localBulk = nodeclient.New(a.cfg.NodeAddr, a.cfg.NodeConns)
	defer a.localBulk.Close()
	a.localLoad = nodeclient.New(a.cfg.NodeAddr, loadStreams)
	defer a.localLoad.Close()
	info, err := a.waitForNode(ctx)
	if err != nil {
		return err
	}
	if m := a.manifest.Load(); info.NumPartitions != m.NumPartitions || info.Payload != m.Payload {
		return fmt.Errorf("agent: data node %s serves %d partitions (%s), manifest says %d (%s)",
			a.cfg.NodeAddr, info.NumPartitions, info.Payload, m.NumPartitions, m.Payload)
	}

	qln, err := net.Listen("tcp", a.cfg.QueryListen)
	if err != nil {
		return err
	}
	defer qln.Close()
	bln, err := net.Listen("tcp", a.cfg.BulkListen)
	if err != nil {
		return err
	}
	defer bln.Close()
	a.info = epoch.NodeInfo{
		Name:      a.cfg.Name,
		NodeAddr:  a.cfg.NodeAddr,
		QueryAddr: a.advertise(qln.Addr()),
		BulkAddr:  a.advertise(bln.Addr()),
	}
	a.bulk.PQ = func(ctx context.Context, ids []uint32) (int, []byte, error) {
		return a.localBulk.PQGet(ctx, ids) // peers staging our partitions pull their PQ codes
	}
	a.bulk.Raw = func(ctx context.Context, locs []uint32) (int, []byte, error) {
		// ... and stream the raw vectors we hold: within a step's timeout, not the node client's
		// 30 s, since with --own-reads-first our queries hold a stream's reads until they let up.
		ctx, cancel := context.WithTimeout(ctx, a.stepTimeout())
		defer cancel()
		return a.localBulk.RawGet(ctx, locs)
	}
	go a.bulk.Serve(bln)
	go a.serveQueries(ctx, qln)

	conn, err := ctrl.Dial(ctx, a.cfg.Controller)
	if err != nil {
		return fmt.Errorf("agent: controller %s: %w", a.cfg.Controller, err)
	}
	a.conn = conn
	defer conn.Close()
	a.registerHandlers(conn)
	conn.Start()
	var reply protocol.RegisterReply
	if err := conn.Call(ctx, protocol.RegisterM, protocol.Register{Name: a.cfg.Name, Info: a.info}, &reply); err != nil {
		return fmt.Errorf("agent: register: %w", err)
	}
	a.id.Store(uint32(reply.ID))
	a.info.ID = reply.ID
	// The data node records this ID as the holder of the raw vectors it holds, in the segments
	// it writes at a hand-off.
	if err := a.localBulk.SetNodes(ctx, uint16(reply.ID), nil); err != nil {
		return fmt.Errorf("agent: telling the data node its ID: %w", err)
	}
	log.Printf("agent %s: registered as node %d (query %s, bulk %s, data node %s)",
		a.cfg.Name, reply.ID, a.info.QueryAddr, a.info.BulkAddr, a.cfg.NodeAddr)
	a.Registered.Signal()

	go a.reportMetrics(ctx)
	go a.forwardStats(ctx)
	go a.sampleLoop(ctx)
	select {
	case <-ctx.Done():
		return nil
	case <-conn.Done():
		if ctx.Err() != nil {
			return nil
		}
		return fmt.Errorf("agent: lost the controller: %v", conn.Err())
	}
}

// Stop ends Run.
func (a *Agent) Stop() {
	if a.cancel != nil {
		a.cancel()
	}
}

func (a *Agent) waitForNode(ctx context.Context) (*nodeclient.Info, error) {
	deadline := time.Now().Add(60 * time.Second)
	for {
		cctx, cancel := context.WithTimeout(ctx, 2*time.Second)
		info, err := a.localBulk.Info(cctx)
		cancel()
		if err == nil {
			return info, nil
		}
		if ctx.Err() != nil || time.Now().After(deadline) {
			return nil, fmt.Errorf("agent: data node %s not reachable: %w", a.cfg.NodeAddr, err)
		}
		time.Sleep(200 * time.Millisecond)
	}
}

func (a *Agent) advertise(addr net.Addr) string {
	host, port, _ := net.SplitHostPort(addr.String())
	if a.cfg.AdvertiseHost != "" {
		host = a.cfg.AdvertiseHost
	} else if ip := net.ParseIP(host); ip != nil && ip.IsUnspecified() {
		host = "127.0.0.1"
	}
	return net.JoinHostPort(host, port)
}

func (a *Agent) partDir() string { return filepath.Join(a.cfg.WorkDir, "partitions") }

// learn records node addresses from a table.
func (a *Agent) learn(t *epoch.Table) { a.learnNodes(t.Nodes) }

// learnNodes records node addresses and gives the data node the data nodes' among them: where
// the holders its postings record are.
func (a *Agent) learnNodes(nodes map[placement.NodeID]epoch.NodeInfo) {
	if len(nodes) == 0 {
		return
	}
	a.mu.Lock()
	for id, n := range nodes {
		a.addrs[id] = n
	}
	book := make(map[uint16]string, len(a.addrs))
	for id, n := range a.addrs {
		if id != a.ID() {
			book[uint16(id)] = n.NodeAddr
		}
	}
	a.mu.Unlock()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := a.localBulk.SetNodes(ctx, 0, book); err != nil {
		log.Printf("agent %s: giving the data node the node addresses: %v", a.cfg.Name, err)
	}
}

// nodeInfo is what the agent knows of how to reach node id.
func (a *Agent) nodeInfo(id placement.NodeID) (epoch.NodeInfo, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	n, ok := a.addrs[id]
	return n, ok
}

// Client implements query.Nodes: the data-node client of node id.
func (a *Agent) Client(id placement.NodeID) (*nodeclient.Client, error) {
	a.mu.Lock()
	n, ok := a.addrs[id]
	a.mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("agent: unknown node %d", id)
	}
	return a.peer(n.NodeAddr), nil
}

func (a *Agent) peer(addr string) *nodeclient.Client {
	if addr == a.cfg.NodeAddr {
		return a.local
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	c, ok := a.peers[addr]
	if !ok {
		c = nodeclient.New(addr, a.cfg.NodeConns)
		a.peers[addr] = c
	}
	return c
}

func (a *Agent) aggClient(addr string) *query.Client {
	a.mu.Lock()
	defer a.mu.Unlock()
	c, ok := a.aggs[addr]
	if !ok {
		c = query.NewClient(addr, a.cfg.NodeConns)
		a.aggs[addr] = c
	}
	return c
}

func (a *Agent) setReady(role string) {
	a.mu.Lock()
	a.ready[role] = true
	a.mu.Unlock()
}

func (a *Agent) reportMetrics(ctx context.Context) {
	iv := a.cfg.MetricsInterval.Duration
	if iv <= 0 {
		iv = 5 * time.Second
	}
	a.reg.Gauge("bulk.bytes_sent", func() float64 { return float64(a.bulk.BytesSent.Load()) })
	a.reg.Gauge("epoch", func() float64 {
		if t := a.tracker.Current(); t != nil {
			return float64(t.Epoch)
		}
		return 0
	})
	a.reg.Gauge("partitions.resident", func() float64 {
		a.mu.Lock()
		defer a.mu.Unlock()
		return float64(len(a.resident))
	})
	// PQ codes held by the data node: its GPU-memory footprint, and how much of it is cache
	// kept from partitions that moved away (sampled before each report).
	var pqResident, pqCached atomic.Uint64
	a.reg.Gauge("pq.codes_resident", func() float64 { return float64(pqResident.Load()) })
	a.reg.Gauge("pq.codes_cached", func() float64 { return float64(pqCached.Load()) })
	// Raw vectors: held, still missing after a migration, and how many queries had to fetch on
	// demand -- the warm-up of a lazy reconfiguration (U9).
	var rawPresent, rawPending, rawFetched, rawStreamed atomic.Uint64
	a.reg.Gauge("raw.present", func() float64 { return float64(rawPresent.Load()) })
	a.reg.Gauge("raw.pending", func() float64 { return float64(rawPending.Load()) })
	a.reg.Gauge("raw.fetched", func() float64 { return float64(rawFetched.Load()) })
	a.reg.Gauge("raw.streamed", func() float64 { return float64(rawStreamed.Load()) })
	tk := time.NewTicker(iv)
	defer tk.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-tk.C:
			ictx, cancel := context.WithTimeout(ctx, iv)
			if info, err := a.localBulk.Info(ictx); err == nil {
				pqResident.Store(info.PQ.Resident)
				pqCached.Store(info.PQ.Cached)
				rawPresent.Store(info.Raw.Present)
				rawPending.Store(info.Raw.Pending)
				rawFetched.Store(info.Raw.FetchedOnDemand())
				rawStreamed.Store(info.Raw.Streamed)
			}
			cancel()
			rep := metrics.Report{Node: fmt.Sprintf("%s:%d", a.cfg.Name, a.ID()), Time: now, Samples: a.reg.Snapshot()}
			if err := a.conn.Notify(protocol.MetricsN, rep); err != nil && !errors.Is(err, ctrl.ErrClosed) {
				log.Printf("agent %s: metrics: %v", a.cfg.Name, err)
			}
		}
	}
}

// failingStrategy stands in when no strategy is configured (U5).
type failingStrategy struct{ err error }

func (s failingStrategy) Name() string { return "undecided" }
func (s failingStrategy) Execute(context.Context, *query.Env, *query.Request, []query.Group) ([]nodeclient.Candidate, error) {
	return nil, s.err
}
