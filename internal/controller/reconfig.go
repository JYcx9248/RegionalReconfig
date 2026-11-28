package controller

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"rtier/internal/config"
	"rtier/internal/design"
	"rtier/internal/epoch"
	"rtier/internal/placement"
	"rtier/internal/protocol"
)

func hasRole(roles []string, r string) bool {
	for _, x := range roles {
		if x == r {
			return true
		}
	}
	return false
}

func ids(nodes []*ManagedNode) []placement.NodeID {
	out := make([]placement.NodeID, len(nodes))
	for i, n := range nodes {
		out[i] = n.ID
	}
	return out
}

func (c *Controller) stageTimeout() time.Duration { return c.cfg.StageTimeout.Duration }
func (c *Controller) callTimeout() time.Duration  { return c.cfg.CallTimeout.Duration }

// deployInitial brings up epoch 1 on the first nodes. Readiness is staged by role
// (aggregator -> data -> entry); partitions and the graph come from the build output.
func (c *Controller) deployInitial(ctx context.Context, nodes []*ManagedNode) error {
	all := ids(nodes)
	tbl, err := c.policy.Initial(c.manifest.NumPartitions, all)
	if err != nil {
		return err
	}
	entries := all
	if k := c.cfg.InitialEntries; k > 0 && k < len(all) {
		entries = all[:k]
	}
	draft := &epoch.Table{Epoch: 1, Placement: tbl, Nodes: map[placement.NodeID]epoch.NodeInfo{},
		Entries: entries, Aggregators: all}
	for _, n := range nodes {
		draft.Nodes[n.ID] = n.Info
	}
	entryNodes, _ := c.managed(entries)
	start := time.Now()

	if err := forEach(nodes, func(n *ManagedNode) error {
		return n.call(ctx, c.stageTimeout(), protocol.StageAggregatorM, protocol.StageAggregatorReq{Table: draft}, nil)
	}); err != nil {
		return err
	}
	if err := forEach(nodes, func(n *ManagedNode) error {
		src := protocol.Source{Kind: "local", Dir: c.cfg.PartitionsDir, Partitions: tbl.PartitionsOf(n.ID)}
		return n.call(ctx, c.stageTimeout(), protocol.StagePartitionsM, protocol.StagePartitionsReq{Sources: []protocol.Source{src}}, nil)
	}); err != nil {
		return err
	}
	if err := forEach(entryNodes, func(n *ManagedNode) error {
		src := protocol.Source{Kind: "local", Dir: c.cfg.IndexDir}
		return n.call(ctx, c.stageTimeout(), protocol.StageGraphM, protocol.StageGraphReq{Source: src}, nil)
	}); err != nil {
		return err
	}
	if err := c.flip(ctx, 0, draft, nodes); err != nil {
		return err
	}
	c.mu.Lock()
	c.history = placement.NewHistory(tbl)
	c.mu.Unlock()
	log.Printf("controller: epoch 1 deployed on %d nodes (%d entries) in %.1fs; partitions per node %v",
		len(nodes), len(entries), time.Since(start).Seconds(), tbl.Counts())
	c.event("reconfig.deploy_s", time.Since(start).Seconds())
	return nil
}

// flip installs next in the store (compare-and-swap on prev) and then on every recipient.
// Between the two, nodes route with either epoch; both are valid because data is copied
// before the flip and reclaimed only after the grace period.
func (c *Controller) flip(ctx context.Context, prev uint64, next *epoch.Table, recipients []*ManagedNode) error {
	if err := c.store.CompareAndSwap(prev, next); err != nil {
		return err
	}
	return c.install(ctx, next, recipients)
}

// install pushes an epoch that is already in the store to the recipients.
func (c *Controller) install(ctx context.Context, next *epoch.Table, recipients []*ManagedNode) error {
	err := forEach(recipients, func(n *ManagedNode) error {
		return n.call(ctx, c.callTimeout(), protocol.InstallEpochM, protocol.InstallEpochReq{Table: next}, nil)
	})
	c.event("reconfig.epoch", float64(next.Epoch))
	return err
}

// Rescale changes the number of data nodes, placed by the controller's policy.
func (c *Controller) Rescale(ctx context.Context, dataNodes int) (*protocol.RescaleReply, error) {
	return c.Reconfigure(ctx, protocol.RescaleReq{DataNodes: dataNodes})
}

// Reconfigure runs the reconfiguration req asks for -- to req.DataNodes nodes placed by the
// policy, or to the placement req.Plan names -- or with req.DryRun only works it out (Koala's
// Rescale API: one reconfiguration at a time). A dry run waits its turn too: a policy reads the
// history that a running reconfiguration writes. A reconfiguration runs to completion even if
// the caller disconnects: a protocol stopped half-way is worse than a late reply.
func (c *Controller) Reconfigure(ctx context.Context, req protocol.RescaleReq) (*protocol.RescaleReply, error) {
	triggered := time.Now() // the trigger: the reply's times (phases, flip, entry flips) start here
	ctx = context.WithoutCancel(ctx)
	if c.Ready.IsBlocked() {
		return nil, fmt.Errorf("controller: initial deployment has not finished (%s)", c.LastError())
	}
	if !c.reconfigRunning.CompareAndSwap(false, true) {
		return nil, fmt.Errorf("controller: another reconfiguration or an update batch is in progress, retry later")
	}
	defer c.reconfigRunning.Store(false)
	reply, err := c.reconfigure(ctx, req, triggered)
	if !req.DryRun {
		c.setErr(err)
	}
	return reply, err
}

// target is where a reconfiguration goes: the next placement, the moves that lead there from
// the current one, and the nodes that join and leave.
type target struct {
	next           placement.Table
	changes        placement.Changes
	added, removed []*ManagedNode
	migrate        *protocol.Migrate // a task migration: the removed node is not drained
}

func (c *Controller) reconfigure(ctx context.Context, req protocol.RescaleReq, triggered time.Time) (*protocol.RescaleReply, error) {
	forms := 0
	for _, given := range []bool{req.DataNodes != 0, req.Plan != nil, req.Migrate != nil} {
		if given {
			forms++
		}
	}
	if forms != 1 {
		return nil, fmt.Errorf("controller: a reconfiguration takes a number of data nodes, a plan or a migration (one of them)")
	}
	cur, err := c.store.Current()
	if err != nil {
		return nil, err
	}
	var t target
	switch {
	case req.Migrate != nil:
		t, err = c.migrateTarget(cur, req.Migrate)
	case req.Plan != nil:
		t, err = c.planTarget(cur, req.Plan)
	default:
		t, err = c.policyTarget(cur, req.DataNodes)
	}
	if err != nil {
		return nil, err
	}
	plan := protocol.PlanOf(t.next, cur.Epoch)
	if req.DryRun || len(t.changes) == 0 {
		return &protocol.RescaleReply{Protocol: c.cfg.Protocol, FromEpoch: cur.Epoch, ToEpoch: cur.Epoch,
			Added: ids(t.added), Removed: ids(t.removed), Moved: t.changes.Moved(), Plan: plan,
			DryRun: req.DryRun}, nil
	}
	reply, err := c.run(ctx, cur, t, triggered)
	if reply != nil {
		reply.Plan = plan
	}
	return reply, err
}

// policyTarget has the policy place the partitions on n data nodes. Which nodes join or leave
// is part of U3; for now idle nodes join in ID order and the highest IDs leave (a plan names
// them instead).
func (c *Controller) policyTarget(cur *epoch.Table, n int) (target, error) {
	curIDs := cur.Placement.Nodes()
	sort.Slice(curIDs, func(i, j int) bool { return curIDs[i] < curIDs[j] })
	var t target
	var err error
	switch {
	case n > len(curIDs):
		idle := c.nodes.Idle(cur)
		if len(idle) < n-len(curIDs) {
			return target{}, fmt.Errorf("controller: scale-out to %d needs %d idle nodes, %d registered",
				n, n-len(curIDs), len(idle))
		}
		t.added = idle[:n-len(curIDs)]
	case n < len(curIDs):
		if n < 1 {
			return target{}, fmt.Errorf("controller: need at least one data node")
		}
		if t.removed, err = c.managed(curIDs[n:]); err != nil {
			return target{}, err
		}
	default:
		// Same node count: nothing to do with the even policies. Rebalancing takes a plan; how
		// to compute one is U3.
		return target{next: cur.Placement.Clone()}, nil
	}
	nextIDs := append([]placement.NodeID(nil), curIDs[:min(n, len(curIDs))]...)
	nextIDs = append(nextIDs, ids(t.added)...)
	// Who has owned what, for a policy that sends partitions back where their PQ codes are.
	// Only a reconfiguration writes the history, and they do not overlap.
	c.mu.Lock()
	var past placement.Past
	if c.history != nil {
		past = c.history
	}
	c.mu.Unlock()
	if t.next, t.changes, err = c.policy.Repartition(cur.Placement, nextIDs, past); err != nil {
		return target{}, err
	}
	return t, nil
}

// planTarget resolves a plan against the current epoch. The nodes it names are the next data
// nodes: one that is not a data node now must be registered, connected and idle, and the
// current data nodes it leaves out leave.
func (c *Controller) planTarget(cur *epoch.Table, p *protocol.Plan) (target, error) {
	if p.FromEpoch != 0 && p.FromEpoch != cur.Epoch {
		return target{}, fmt.Errorf("controller: the plan is for epoch %d, the current epoch is %d", p.FromEpoch, cur.Epoch)
	}
	owned := map[placement.NodeID][]int{}
	for key, ps := range p.Owners {
		n, err := c.nodes.Resolve(key)
		if err != nil {
			return target{}, err
		}
		if _, dup := owned[n.ID]; dup {
			return target{}, fmt.Errorf("controller: the plan names node %d twice (by ID and by name)", n.ID)
		}
		owned[n.ID] = ps
	}
	next, err := placement.FromOwners(cur.Placement.NumPartitions(), owned)
	if err != nil {
		return target{}, err
	}
	t := target{next: next, changes: placement.Diff(cur.Placement, next)}
	data := map[placement.NodeID]bool{}
	for _, id := range cur.Placement.Nodes() {
		data[id] = true
	}
	for _, id := range sortedKeys(owned) {
		if data[id] {
			continue
		}
		n, _ := c.nodes.Get(id)
		if _, member := cur.Nodes[id]; member || !n.Alive() {
			return target{}, fmt.Errorf("controller: the plan gives partitions to node %d (%s), which is not "+
				"a connected idle node", id, n.Name)
		}
		t.added = append(t.added, n)
	}
	var gone []placement.NodeID
	for _, id := range sortedKeys(data) {
		if _, kept := owned[id]; !kept {
			gone = append(gone, id)
		}
	}
	if t.removed, err = c.managed(gone); err != nil {
		return target{}, err
	}
	return t, nil
}

// migrateTarget resolves a task migration against the current epoch: the plan that gives every
// partition of From to To and leaves everything else where it is. From then leaves the
// placement, but, unlike a node a scale-in removes, it is not drained (copyThenFlip, migrateRaw).
func (c *Controller) migrateTarget(cur *epoch.Table, m *protocol.Migrate) (target, error) {
	from, err := c.nodes.Resolve(m.From)
	if err != nil {
		return target{}, err
	}
	to, err := c.nodes.Resolve(m.To)
	if err != nil {
		return target{}, err
	}
	if from.ID == to.ID {
		return target{}, fmt.Errorf("controller: a migration from node %d to itself", from.ID)
	}
	if c.cfg.FetchExtra > 0 && m.RequestMax <= 0 {
		return target{}, fmt.Errorf("controller: a migration with FetchExtra %d needs request_max, the most vectors one "+
			"fetch of a query brings (the queries' re-rank depth), got %d", c.cfg.FetchExtra, m.RequestMax)
	}
	owners := cur.Placement.ByNode()
	parts, ok := owners[from.ID]
	if !ok {
		return target{}, fmt.Errorf("controller: node %d (%s) owns no partition, there is nothing to migrate", from.ID, from.Name)
	}
	plan := &protocol.Plan{FromEpoch: cur.Epoch, Owners: map[string][]int{}}
	for id, ps := range owners {
		if id != from.ID {
			plan.Owners[strconv.Itoa(int(id))] = ps
		}
	}
	key := strconv.Itoa(int(to.ID))
	plan.Owners[key] = append(append([]int(nil), plan.Owners[key]...), parts...)
	sort.Ints(plan.Owners[key])
	t, err := c.planTarget(cur, plan)
	if err != nil {
		return target{}, err
	}
	t.migrate = m
	return t, nil
}

// run carries out a reconfiguration to t with the configured protocol, triggered when the
// controller received its request.
func (c *Controller) run(ctx context.Context, cur *epoch.Table, t target, triggered time.Time) (*protocol.RescaleReply, error) {
	switch c.cfg.Protocol {
	case "lazy":
		return c.copyThenFlip(ctx, triggered, cur, t.next, t.changes, t.added, t.removed, false, rawOnDemand, t.migrate)
	case "lazy-balanced":
		return c.copyThenFlip(ctx, triggered, cur, t.next, t.changes, t.added, t.removed, false, rawOnDemandBalanced, t.migrate)
	case "lazy-balanced-global":
		return c.copyThenFlip(ctx, triggered, cur, t.next, t.changes, t.added, t.removed, false, rawOnDemandBalancedLoad, t.migrate)
	// The other protocols move every raw vector of the moved partitions themselves, so a migration
	// is its plan: what the removed node held is all at the new owner, and its drain pulls nothing.
	case "lazy-stream":
		return c.copyThenFlip(ctx, triggered, cur, t.next, t.changes, t.added, t.removed, false, rawStreamAfterFlip, nil)
	case "copy-then-flip":
		return c.copyThenFlip(ctx, triggered, cur, t.next, t.changes, t.added, t.removed, false, rawBeforeFlip, nil)
	case "stop-and-copy":
		return c.copyThenFlip(ctx, triggered, cur, t.next, t.changes, t.added, t.removed, true, rawBeforeFlip, nil)
	// The Remote baseline moves no raw vector at all, so a migration is its plan too.
	case "remote":
		return c.copyThenFlip(ctx, triggered, cur, t.next, t.changes, t.added, t.removed, false, rawRemote, nil)
	}
	return nil, fmt.Errorf("controller: unknown protocol %q", c.cfg.Protocol)
}

// rawMode says when the raw vectors of moved partitions reach their new owner (U9).
type rawMode int

const (
	// rawOnDemand (protocol "lazy", the default): only the ones queries need, fetched by RERANK
	// from their holders when a query first needs them; the rest stay where they are, since no
	// node drops a raw vector it has held -- except that a scale-in drains the nodes that leave.
	rawOnDemand rawMode = iota
	// rawOnDemandBalanced ("lazy-balanced"): on demand, and each fetch goes to whichever node
	// holding the vector has the fewest of the fetching node's fetches in flight, not always to
	// the one its posting records. Before the flip the destinations read the presence bitmaps of
	// the nodes that stay through the reconfiguration (StagePartitionsReq.HolderBitmaps). A vector
	// whose lists lie in partitions of several nodes is held by each of them (and no node drops
	// one), so a fetch of it can leave an old owner busy with its own queries for one with reads
	// to spare.
	rawOnDemandBalanced
	// rawOnDemandBalancedLoad ("lazy-balanced-global"): as rawOnDemandBalanced, but the choice
	// goes by how busy each holder's device is, as the destination polls them while it fetches
	// (StagePartitionsReq.HolderLoad): the fetching node's own count sees neither a holder's
	// queries nor the other nodes' fetches. A measurement of what knowing the old nodes' load
	// buys (2026-11-28), not a design choice.
	rawOnDemandBalancedLoad
	// rawStreamAfterFlip ("lazy-stream", a baseline): on demand, and a stream brings the rest
	// after the flip.
	rawStreamAfterFlip
	// rawBeforeFlip ("copy-then-flip", "stop-and-copy"): all of them before the flip.
	rawBeforeFlip
	// rawRemote ("remote", a baseline, Koala's Remote): never. Every raw vector stays in the remote
	// raw-vector tier, a set of raw-store nodes apart from the data nodes (rtier_rawstore), and
	// every re-ranking reads its candidates' from there and keeps none (rtier_node --raw-remote). A
	// data node holds no raw vector, so one that leaves is not drained.
	rawRemote
)

// copyThenFlip is the reconfiguration protocol: "lazy" (the default) with rawOnDemand,
// "lazy-balanced" with rawOnDemandBalanced, "lazy-balanced-global" with rawOnDemandBalancedLoad,
// "lazy-stream" with rawStreamAfterFlip, "copy-then-flip" with rawBeforeFlip, and with
// stopTheWorld too the stop-and-copy baseline (Koala's stop-and-restart); "remote" with rawRemote
// is lazy's protocol for a cluster whose raw vectors are all in the remote tier:
//
//  1. PREPARE  aggregators of the next epoch pre-connect to its data nodes, and its entries to
//     its aggregators; destinations pull the moved partitions' posting lists, from the current
//     owners' memory into their own as the graph moves, and the PQ codes they lack (separate
//     bulk connections, paced by the senders' token buckets) -- what a node needs to filter, so
//     it can go online; with rawBeforeFlip, the raw vectors they lack too; new entry nodes stage
//     the graph in the background.
//  2. FLIP     compare-and-swap epoch e -> e+1 in the store, install e+1 everywhere.
//  3. GRACE    every node waits until no query pinned to epoch e is running.
//  4. RECLAIM  old owners evict the moved partitions (their PQ codes and raw vectors stay, as
//     a cache).
//  5. ENTRY    alongside 3 and 4, new nodes become entries as their graphs load: every
//     EntryFlipInterval, one more flip adds those whose graph loaded since the previous
//     one, each connected to every aggregator first (promoteEntries). A node whose graph
//     fails to load stays a data node and aggregator.
//  6. RAW      from the flip on, a new owner's data node fetches the raw vectors a query needs
//     on demand, each straight from its holder: every posting records the node holding its
//     vector (the old owner sends each moved posting with it), and with rawOnDemand nothing
//     else moves -- what no query needs stays where it is, and the rescale does not wait for
//     any of it. With rawStreamAfterFlip, alongside 3-5, the destinations also stream in the
//     rest from the holders (RawPriority, background by default), and the rescale waits for it.
//  7. DRAIN    alongside 3-5, when nodes leave: every data node of e+1 pulls the raw vectors its
//     postings say only they hold, and its postings then name it (DrainRaw). That holders stay
//     rests on one invariant (U9): no node drops a raw vector it has held -- and a node that
//     leaves is drained first, so it can go offline once the rescale returns, whatever placement
//     the reconfiguration went to. A task migration (migrate, lazy only) is not drained: its
//     source stays the holder, and its vectors come on demand and, with FetchExtra, in the
//     background, until no posting names it (migrateRaw). With rawRemote there is no step 6 or
//     7: the nodes hold no raw vectors, and those of the remote tier stay where they are.
//
// Failures: before the flip, partitions already copied to destinations are dropped again and
// the old epoch stays in force. After the flip, the protocol stops and keeps every old copy
// (always safe, possibly wasteful); retrying or rolling back is open question U13.
func (c *Controller) copyThenFlip(ctx context.Context, triggered time.Time, cur *epoch.Table, next placement.Table,
	changes placement.Changes, added, removed []*ManagedNode, stopTheWorld bool, raw rawMode,
	migrate *protocol.Migrate) (*protocol.RescaleReply, error) {

	reply := &protocol.RescaleReply{Protocol: c.cfg.Protocol, FromEpoch: cur.Epoch, ToEpoch: cur.Epoch,
		Added: ids(added), Removed: ids(removed), Moved: changes.Moved(), Phases: map[string]float64{}}
	// The phases tile the time from the trigger: "plan" is what working out the target took. One
	// clock reading ends a phase and starts the next, so that the time its event takes (a write to
	// the metrics file, which may wait for an agent's report) falls in the next phase rather than
	// in none, and the flip's compare-and-swap always lies within the flip phase.
	mark := triggered
	phase := func(name string) {
		now := time.Now()
		s := now.Sub(mark).Seconds()
		mark = now
		reply.Phases[name] = s
		c.event("reconfig."+name+"_s", s)
	}
	phase("plan")
	c.event("reconfig.start", float64(cur.Epoch))
	log.Printf("controller: reconfiguration %s: epoch %d, add %v, remove %v, move %d partitions",
		c.cfg.Protocol, cur.Epoch, reply.Added, reply.Removed, len(reply.Moved))
	// A node that joins runs the epoch's index generation (U14 full rebuild): one that registered
	// with the deployed build's configuration switches first (a spare a rebuild released has).
	if cur.Generation > 0 {
		if err := c.toGeneration(ctx, added, cur); err != nil {
			return reply, err
		}
	}

	// Draft of epoch e+1: the new placement; added nodes aggregate right away and become
	// entries only after their graph is loaded; removed nodes lose every role.
	draft := cur.Clone()
	draft.Epoch = cur.Epoch + 1
	draft.Placement = next
	var entryAdds []*ManagedNode
	for _, n := range added {
		draft.Nodes[n.ID] = n.Info
		if hasRole(c.cfg.NewNodeRoles, config.RoleAggregator) {
			draft.Aggregators = append(draft.Aggregators, n.ID)
		}
		if hasRole(c.cfg.NewNodeRoles, config.RoleEntry) {
			entryAdds = append(entryAdds, n)
		}
	}
	for _, n := range removed {
		delete(draft.Nodes, n.ID)
		draft.Entries = without(draft.Entries, n.ID)
		draft.Aggregators = without(draft.Aggregators, n.ID)
	}
	if len(draft.Entries) == 0 {
		return reply, fmt.Errorf("controller: the next epoch would have no entry node")
	}
	// Who serves the graph to whom is decided now, at the trigger, not when the copy starts --
	// among the entries that stay: a plan may remove nodes while others join.
	graphSrcs, graphFrom := c.graphSources(draft, entryAdds)
	if len(graphFrom) > 0 {
		reply.GraphSources = graphFrom
		log.Printf("controller: graph sources (new entry <- existing entry): %v", graphFrom)
	}
	curNodes, err := c.managed(sortedKeys(cur.Nodes))
	if err != nil {
		return reply, err
	}
	allNodes, err := c.managed(union(sortedKeys(cur.Nodes), sortedKeys(draft.Nodes)))
	if err != nil {
		return reply, err
	}
	fetchedBefore, fetchedBytesBefore := c.rawFetched(ctx, allNodes)
	plan := placement.MakePlan(changes)
	dests := make([]placement.NodeID, 0, len(plan))
	for d := range plan {
		dests = append(dests, d)
	}
	sort.Slice(dests, func(i, j int) bool { return dests[i] < dests[j] })
	destNodes, err := c.managed(dests)
	if err != nil {
		return reply, err
	}
	// Each destination pulls from the moved partitions' current owners, over their bulk port:
	// the posting lists, from the owners' memory (every posting with the node holding its raw
	// vector as it is sent), and the PQ codes it lacks. It loads each partition at its version in
	// e, which the reconfiguration does not change: a partition that update batches changed moves
	// with its current lists, which exist only in memory (U14). Raw vectors come from the holders.
	sources := map[placement.NodeID][]protocol.Source{}
	for _, d := range dests {
		for _, pull := range plan[d] {
			from, ok := c.nodes.Get(pull.From)
			if !ok {
				return reply, fmt.Errorf("unknown source node %d", pull.From)
			}
			src := protocol.Source{Kind: "peer", Addr: from.Info.BulkAddr, Partitions: pull.Partitions}
			for i, p := range pull.Partitions {
				v := cur.Version(p)
				if v == 0 {
					continue
				}
				if src.Versions == nil {
					src.Versions = make([]uint32, len(pull.Partitions))
				}
				src.Versions[i] = v
			}
			sources[d] = append(sources[d], src)
		}
	}
	// Where every node is: the holders the moved segments name, and the nodes that leave.
	book := map[placement.NodeID]epoch.NodeInfo{}
	for _, t := range []*epoch.Table{cur, draft} {
		for id, n := range t.Nodes {
			book[id] = n
		}
	}
	bg := context.Background() // cleanup runs even if the protocol failed on a timeout

	// Before the flip, a failure drops the partitions already copied to destinations.
	flipped := false
	defer func() {
		if flipped {
			return
		}
		if err := forEach(destNodes, func(n *ManagedNode) error {
			var parts []int
			for _, pull := range plan[n.ID] {
				parts = append(parts, pull.Partitions...)
			}
			// The agent stops a staging still running there, drops what it loaded and frees
			// PQ codes installed for it.
			return n.call(bg, c.stageTimeout(), protocol.EvictM,
				protocol.EvictReq{Partitions: parts, ReleaseStagedPQ: true}, nil)
		}); err != nil {
			log.Printf("controller: cleanup of staged partitions failed: %v", err)
		}
	}()

	// 1. PREPARE -- readiness of the connections: each node of e+1 pre-connects to what its roles
	// in it reach, an aggregator to every data node, an entry to every aggregator.
	prepNodes, _ := c.managed(sortedKeys(draft.Nodes))
	if err := forEach(prepNodes, func(n *ManagedNode) error {
		return n.call(ctx, c.stageTimeout(), protocol.StageAggregatorM, protocol.StageAggregatorReq{Table: draft}, nil)
	}); err != nil {
		return reply, err
	}
	phase("stage_aggregator")

	// Entry readiness runs in the background: the graph is large, and new nodes serve as data
	// nodes and aggregators without it. Every return waits for it, so it never overlaps the
	// next reconfiguration. Graph sources were assigned when the reconfiguration started
	// (round-robin over the entries), and the pulls run at background priority by default: a
	// graph moves only while neither its source nor its destination moves data -- segments, PQ
	// codes, raw vectors -- so it never delays the flip or a query's fetch (U16). Each pull
	// reports on its own, so a node whose graph loads early does not wait for the others
	// (promoteEntries).
	graphs := make(chan graphDone, len(entryAdds))
	var graphWG sync.WaitGroup
	var graphBytes atomic.Int64
	defer graphWG.Wait()
	for _, n := range entryAdds {
		graphWG.Add(1)
		go func(n *ManagedNode) {
			defer graphWG.Done()
			var st protocol.StageReply
			err := n.call(ctx, c.stageTimeout(), protocol.StageGraphM,
				protocol.StageGraphReq{Source: graphSrcs[n.ID], Priority: c.cfg.GraphPriority, Graph: cur.Graph}, &st)
			graphBytes.Add(st.Bytes)
			graphs <- graphDone{n, err}
		}(n)
	}

	// Stop-and-copy baseline: pause admission everywhere and wait for in-flight queries.
	// Whatever happens next, every paused node is resumed.
	var paused []*ManagedNode
	resumed := true
	resume := func() error {
		resumed = true
		return forEach(paused, func(n *ManagedNode) error {
			return n.call(bg, c.callTimeout(), protocol.SetAdmissionM, protocol.SetAdmissionReq{Paused: false}, nil)
		})
	}
	defer func() {
		if !resumed {
			if err := resume(); err != nil {
				log.Printf("controller: resuming admission failed: %v", err)
			}
		}
	}()
	if stopTheWorld {
		if paused, err = c.managed(cur.Entries); err != nil {
			return reply, err
		}
		resumed = false
		if err := forEach(paused, func(n *ManagedNode) error {
			return n.call(ctx, c.callTimeout(), protocol.SetAdmissionM, protocol.SetAdmissionReq{Paused: true}, nil)
		}); err != nil {
			return reply, err
		}
		if err := forEach(curNodes, func(n *ManagedNode) error {
			return n.call(ctx, c.stageTimeout(), protocol.WaitIdleM, struct{}{}, nil)
		}); err != nil {
			return reply, err
		}
		phase("pause")
	}

	// 1. PREPARE -- data readiness: destinations pull the posting lists and the PQ codes they lack
	// from current owners.
	// With rawOnDemandBalanced(Load) they then read the bitmaps of the nodes that stay: the ones
	// that leave are drained and go, and the ones that join hold nothing yet.
	var holders []placement.NodeID
	if raw == rawOnDemandBalanced || raw == rawOnDemandBalancedLoad {
		next := map[placement.NodeID]bool{}
		for _, id := range draft.Placement.Nodes() {
			next[id] = true
		}
		for _, id := range cur.Placement.Nodes() {
			if next[id] {
				holders = append(holders, id)
			}
		}
	}
	var moved, pqCodes, pqBytes, bitmapBytes atomic.Int64
	if err := forEach(destNodes, func(n *ManagedNode) error {
		var st protocol.StageReply
		err := n.call(ctx, c.stageTimeout(), protocol.StagePartitionsM,
			protocol.StagePartitionsReq{Sources: sources[n.ID], Nodes: book, HolderBitmaps: holders,
				HolderLoad: raw == rawOnDemandBalancedLoad}, &st)
		moved.Add(st.Bytes)
		pqCodes.Add(st.PQCodes)
		pqBytes.Add(st.PQBytes)
		bitmapBytes.Add(st.BitmapBytes)
		return err
	}); err != nil {
		return reply, err
	}
	reply.Bytes, reply.PQCodes, reply.PQBytes = moved.Load(), pqCodes.Load(), pqBytes.Load()
	reply.BitmapBytes = bitmapBytes.Load()
	phase("stage_data")
	if raw == rawBeforeFlip { // eager: the raw vectors too, before the flip
		st, err := c.stageRaw(ctx, destNodes, sources, "data")
		reply.RawVectors, reply.RawBytes = st.RawVectors, st.RawBytes
		if err != nil {
			return reply, err
		}
		phase("stage_raw")
	}

	// 2. FLIP. Once the compare-and-swap succeeds the new epoch is authoritative; from here on
	// a failure keeps all old copies (U13).
	if err := c.store.CompareAndSwap(cur.Epoch, draft); err != nil {
		return reply, err
	}
	reply.FlipSeconds = time.Since(triggered).Seconds()
	flipped = true
	afterFlip := func(err error) error {
		return fmt.Errorf("controller: reconfiguration stopped after flipping to epoch %d; old copies are "+
			"kept (%w): %v", draft.Epoch, design.Undecided("U13", "failure handling during reconfiguration"), err)
	}
	if err := c.install(ctx, draft, allNodes); err != nil {
		return reply, afterFlip(err)
	}
	reply.ToEpoch = draft.Epoch
	phase("flip")
	flipDone := time.Now()
	if stopTheWorld {
		if err := resume(); err != nil {
			return reply, afterFlip(err)
		}
	}

	// 6. RAW: the new owners serve their partitions already, fetching the raw vectors a query
	// needs on demand. With rawStreamAfterFlip a stream brings the rest, alongside everything
	// that follows; every return waits for it, so the old owners stay sources until it ends.
	rawDone := make(chan struct{})
	var rawErr error
	if raw == rawStreamAfterFlip {
		go func() {
			defer close(rawDone)
			var st protocol.StageReply
			st, rawErr = c.stageRaw(ctx, destNodes, sources, c.cfg.RawPriority)
			reply.RawVectors, reply.RawBytes = st.RawVectors, st.RawBytes
			reply.RawSeconds = time.Since(flipDone).Seconds()
			c.event("reconfig.raw_s", reply.RawSeconds)
		}()
	} else {
		close(rawDone)
	}
	defer func() { <-rawDone }()

	// 7. DRAIN: the data nodes of e+1 take over what only the nodes that leave hold, so that
	// they can go offline once the rescale returns; every return waits for it. A task migration's
	// source is not drained: its vectors move on demand and with FetchExtra (migrateRaw).
	drainDone := make(chan struct{})
	var drainErr error
	switch {
	case raw == rawRemote: // a node that leaves holds no raw vector: the remote tier holds them all
		close(drainDone)
	case len(removed) > 0 && migrate != nil:
		go func() {
			defer close(drainDone)
			drainErr = c.migrateRaw(ctx, draft, removed, book, migrate, flipDone, reply)
		}()
	case len(removed) > 0:
		go func() {
			defer close(drainDone)
			var st protocol.StageReply
			st, drainErr = c.drainRaw(ctx, draft, added, removed, book)
			reply.DrainVectors, reply.DrainBytes = st.RawVectors, st.RawBytes
			reply.DrainSeconds = time.Since(flipDone).Seconds()
			c.event("reconfig.drain_s", reply.DrainSeconds)
		}()
	default:
		close(drainDone)
	}
	defer func() { <-drainDone }()

	// 5. ENTRY, alongside GRACE and RECLAIM: the new nodes become entries as their graphs load.
	// Those flips change only the entries, so routing stays that of e+1: they need no grace
	// period of their own, and they do not hold up the one of e (WaitDrained(e) needs a newer
	// epoch installed and no query of e left, whichever newer epoch it is).
	var (
		entryLast  = draft
		entryFlips []protocol.EntryFlip
		entryFail  map[placement.NodeID]error
		entryErr   error
	)
	entryDone := make(chan struct{})
	go func() {
		defer close(entryDone)
		entryLast, entryFlips, entryFail, entryErr = c.promoteEntries(ctx, draft, graphs, len(entryAdds), removed, triggered)
	}()
	entries := func() {
		<-entryDone
		reply.ToEpoch, reply.EntryFlips = entryLast.Epoch, entryFlips
		reply.GraphBytes = graphBytes.Load() // every pull has reported: promoteEntries read them all
		for id, err := range entryFail {
			if reply.EntryFailed == nil {
				reply.EntryFailed = map[placement.NodeID]string{}
			}
			reply.EntryFailed[id] = err.Error()
		}
	}
	defer entries() // on every return: no flip may come after the reply

	// 3. GRACE: no query routed with epoch e is still running anywhere.
	if err := forEach(curNodes, func(n *ManagedNode) error {
		return n.call(ctx, c.stageTimeout(), protocol.WaitDrainedM, protocol.WaitDrainedReq{Epoch: cur.Epoch}, nil)
	}); err != nil {
		return reply, afterFlip(err)
	}
	phase("drain")

	// 4. RECLAIM.
	var srcIDs []placement.NodeID
	for src := range changes {
		srcIDs = append(srcIDs, src)
	}
	srcNodes, _ := c.managed(srcIDs)
	if err := forEach(srcNodes, func(n *ManagedNode) error {
		var parts []int
		for _, l := range changes[n.ID] {
			parts = append(parts, l...)
		}
		sort.Ints(parts)
		return n.call(ctx, c.stageTimeout(), protocol.EvictM, protocol.EvictReq{Partitions: parts}, nil)
	}); err != nil {
		return reply, afterFlip(err)
	}
	c.mu.Lock()
	for src, m := range changes {
		for _, l := range m {
			for _, p := range l {
				c.history.Forget(p, src)
			}
		}
	}
	c.history.Record(next)
	c.mu.Unlock()
	phase("reclaim")

	entries()
	if entryErr != nil {
		return reply, afterFlip(entryErr)
	}
	<-rawDone
	if rawErr != nil {
		return reply, afterFlip(rawErr)
	}
	<-drainDone
	if drainErr != nil {
		return reply, afterFlip(drainErr)
	}
	// What queries fetched on demand while the reconfiguration ran. Without a stream they go on
	// fetching afterwards, as they meet vectors that have not moved yet: the nodes' raw.fetched
	// counts those.
	fetched, fetchedBytes := c.rawFetched(ctx, allNodes)
	reply.RawFetched, reply.RawFetchedBytes = fetched-fetchedBefore, fetchedBytes-fetchedBytesBefore
	log.Printf("controller: reconfiguration done: epoch %d -> %d, %.1f MB moved (%d PQ codes), %d raw vectors "+
		"streamed (%.1f MB, %.2f s after the flip), phases %v, entry flips %v",
		reply.FromEpoch, reply.ToEpoch, float64(reply.Bytes)/1e6, reply.PQCodes, reply.RawVectors,
		float64(reply.RawBytes)/1e6, reply.RawSeconds, reply.Phases, reply.EntryFlips)
	if len(entryFail) > 0 {
		var errs []error
		for _, id := range sortedKeys(entryFail) {
			errs = append(errs, fmt.Errorf("node %d: %w", id, entryFail[id]))
		}
		return reply, fmt.Errorf("controller: nodes %v are data nodes and aggregators of epoch %d but not entries, "+
			"their graph did not load: %w", sortedKeys(entryFail), reply.ToEpoch, errors.Join(errs...))
	}
	return reply, nil
}

// rawFetched adds up the raw vectors the nodes' data nodes fetched on demand so far (and their
// bytes). A node that does not answer counts as zero: the numbers are for the reply only.
func (c *Controller) rawFetched(ctx context.Context, nodes []*ManagedNode) (int64, int64) {
	var n, b atomic.Int64
	forEach(nodes, func(m *ManagedNode) error {
		var st protocol.NodeStatus
		if err := m.call(ctx, c.callTimeout(), protocol.NodeStatusM, struct{}{}, &st); err == nil {
			n.Add(int64(st.RawFetched))
			b.Add(int64(st.RawFetchedBytes))
		}
		return nil
	})
	return n.Load(), b.Load()
}

// stageRaw has every destination stream in the raw vectors its new partitions lack from their
// old owners, at the given class on the owners' buckets, and adds up what moved.
func (c *Controller) stageRaw(ctx context.Context, dests []*ManagedNode, sources map[placement.NodeID][]protocol.Source,
	priority string) (protocol.StageReply, error) {
	var vectors, bytes atomic.Int64
	err := forEach(dests, func(n *ManagedNode) error {
		var st protocol.StageReply
		err := n.call(ctx, c.stageTimeout(), protocol.StageRawM, protocol.StageRawReq{Sources: sources[n.ID], Priority: priority}, &st)
		vectors.Add(st.RawVectors)
		bytes.Add(st.RawBytes)
		return err
	})
	return protocol.StageReply{RawVectors: vectors.Load(), RawBytes: bytes.Load()}, err
}

// drainRaw has every data node of t pull the raw vectors its postings say only the removed
// nodes hold (at RawPriority), and adds up what moved. Meanwhile the nodes that stay -- not the
// added ones -- fetch with FetchExtra from the removed ones (fetchExtra).
func (c *Controller) drainRaw(ctx context.Context, t *epoch.Table, added, removed []*ManagedNode,
	book map[placement.NodeID]epoch.NodeInfo) (protocol.StageReply, error) {
	nodes, err := c.managed(t.Placement.Nodes())
	if err != nil {
		return protocol.StageReply{}, err
	}
	joined := map[placement.NodeID]bool{}
	for _, n := range added {
		joined[n.ID] = true
	}
	var stay []*ManagedNode
	for _, n := range nodes {
		if !joined[n.ID] {
			stay = append(stay, n)
		}
	}
	off, err := c.fetchExtra(ctx, stay, ids(removed), 0)
	if err != nil {
		return protocol.StageReply{}, err
	}
	defer off()
	return c.pullHeldBy(ctx, nodes, removed, book)
}

// pullHeldBy has every node of nodes pull the raw vectors its postings say only the removed
// nodes hold (DrainRaw, at RawPriority), and adds up what moved.
func (c *Controller) pullHeldBy(ctx context.Context, nodes, removed []*ManagedNode,
	book map[placement.NodeID]epoch.NodeInfo) (protocol.StageReply, error) {
	req := protocol.DrainRawReq{From: ids(removed), Nodes: book, Priority: c.cfg.RawPriority}
	var vectors, bytes atomic.Int64
	err := forEach(nodes, func(n *ManagedNode) error {
		var st protocol.StageReply
		err := n.call(ctx, c.stageTimeout(), protocol.DrainRawM, req, &st)
		vectors.Add(st.RawVectors)
		bytes.Add(st.RawBytes)
		return err
	})
	return protocol.StageReply{RawVectors: vectors.Load(), RawBytes: bytes.Load()}, err
}

// migrateRaw is a task migration's step 7, in place of the drain (U9). The removed node stays
// the holder of its raw vectors: the data nodes of t fetch what their queries need from it on
// demand, ahead of anything else. With FetchExtra N > 0 they also bring the rest in the
// background (FetchExtra with a refill of RequestMax + N, so that requests keep coming once the
// queries need nothing more from it), until no posting of theirs names it -- then it holds
// nothing they lack, and it is offline as far as the system is concerned: the migration returns.
// A last DrainRaw at each of them checks that, and pulls whatever a posting might still name it
// for (DrainVectors; none expected). With FetchExtra 0 it returns at once, and the node stays a
// holder for good (Holding): Koala's fetch-on-demand.
func (c *Controller) migrateRaw(ctx context.Context, t *epoch.Table, removed []*ManagedNode,
	book map[placement.NodeID]epoch.NodeInfo, m *protocol.Migrate, flipDone time.Time,
	reply *protocol.RescaleReply) error {
	if c.cfg.FetchExtra == 0 {
		reply.Holding = ids(removed)
		log.Printf("controller: task migration without FetchExtra: nodes %v stay the holders of their raw vectors",
			reply.Holding)
		return nil
	}
	nodes, err := c.managed(t.Placement.Nodes())
	if err != nil {
		return err
	}
	status := func(n *ManagedNode) (protocol.NodeStatus, error) {
		var st protocol.NodeStatus
		err := n.call(ctx, c.callTimeout(), protocol.NodeStatusM, struct{}{}, &st)
		return st, err
	}
	var before uint64
	for _, n := range nodes {
		st, err := status(n)
		if err != nil {
			return err
		}
		before += st.ExtraFetched
	}
	off, err := c.fetchExtra(ctx, nodes, ids(removed), m.RequestMax+c.cfg.FetchExtra)
	if err != nil {
		return err
	}
	defer off()
	deadline := time.Now().Add(c.stageTimeout())
	tick := time.NewTicker(500 * time.Millisecond)
	defer tick.Stop()
	for {
		var fetched uint64
		done := true
		for _, n := range nodes {
			st, err := status(n)
			if err != nil {
				return err
			}
			fetched += st.ExtraFetched
			done = done && st.ExtraDone
		}
		reply.MigrateVectors = int64(fetched - before)
		if done {
			break
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("controller: task migration: postings still name nodes %v %v after the flip",
				ids(removed), c.stageTimeout())
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-tick.C:
		}
	}
	reply.MigrateSeconds = time.Since(flipDone).Seconds()
	c.event("reconfig.migrate_s", reply.MigrateSeconds)
	log.Printf("controller: task migration: no posting names nodes %v %.1f s after the flip (%d raw vectors in the "+
		"background)", ids(removed), reply.MigrateSeconds, reply.MigrateVectors)
	st, err := c.pullHeldBy(ctx, nodes, removed, book)
	reply.DrainVectors, reply.DrainBytes = st.RawVectors, st.RawBytes
	if st.RawVectors > 0 {
		log.Printf("controller: task migration: the last look pulled %d raw vectors that postings still named nodes %v for",
			st.RawVectors, ids(removed))
	}
	return err
}

// fetchExtra turns FetchExtra on at nodes, for their fetches from the holders `from` (every
// holder if empty), and returns what turns it off again. It is the one place that decides where
// extra raw vectors move (U9): a fetch brings only what its query needs, except where nodes go
// away, so that they can go sooner --
//   - in a scale-in, at the nodes that stay, for their fetches from the nodes that leave, until
//     the drain has taken over what only those hold (drainRaw);
//   - in a full rebuild, at the old nodes, for their fetches in the next generation, until the
//     rebuild returns and the spares go (rebuild);
//   - in a task migration, at every data node, for the vectors its postings name the source for,
//     until none does (migrateRaw): with refill > 0 they all come, the node sending requests of
//     its own while the queries' fetches queue none.
//
// Never in a scale-out, nor at the nodes a plan adds while others leave: a new node fetches only
// what its queries need. Whether a scale-out ablation goes into the evaluation is open
// (2026-11-17); it would get its own setting here. With FetchExtra 0 this does nothing. Turning
// it off is best effort, logged: by then no answer depends on it.
func (c *Controller) fetchExtra(ctx context.Context, nodes []*ManagedNode, from []placement.NodeID,
	refill int) (off func(), err error) {
	off = func() {}
	if c.cfg.FetchExtra == 0 || len(nodes) == 0 {
		return off, nil
	}
	set := func(ctx context.Context, n, refill int) error {
		return forEach(nodes, func(m *ManagedNode) error {
			return m.call(ctx, c.stageTimeout(), protocol.FetchExtraM,
				protocol.FetchExtraReq{Extra: n, From: from, Refill: refill}, nil)
		})
	}
	off = func() {
		if err := set(context.WithoutCancel(ctx), 0, 0); err != nil {
			log.Printf("controller: turning FetchExtra off: %v", err)
		}
	}
	if err := set(ctx, c.cfg.FetchExtra, refill); err != nil {
		off()
		return func() {}, fmt.Errorf("controller: FetchExtra: %w", err)
	}
	return off, nil
}

// graphDone reports how one new node's graph staging ended.
type graphDone struct {
	node *ManagedNode
	err  error
}

// promoteEntries makes the n new nodes entries as their graphs load, starting from t, the
// epoch the data flip installed. At every tick of EntryFlipInterval, one flip adds all the
// nodes whose graph loaded since the previous flip; once every pull has ended, the last ones
// are added at once. So a node does not wait for the slowest pull, and one whose pull failed
// stays a data node and aggregator without holding up the others. It returns the last table
// it installed, the flips, and the nodes whose graph did not load.
func (c *Controller) promoteEntries(ctx context.Context, t *epoch.Table, done <-chan graphDone, n int,
	removed []*ManagedNode, triggered time.Time) (*epoch.Table, []protocol.EntryFlip, map[placement.NodeID]error, error) {

	var (
		flips  []protocol.EntryFlip
		failed = map[placement.NodeID]error{}
		ready  []*ManagedNode
	)
	promote := func() error {
		if len(ready) == 0 {
			return nil
		}
		// A node re-added after a stop-and-copy scale-in must not start paused.
		if err := forEach(ready, func(n *ManagedNode) error {
			return n.call(ctx, c.callTimeout(), protocol.SetAdmissionM, protocol.SetAdmissionReq{Paused: false}, nil)
		}); err != nil {
			return err
		}
		next := t.Clone()
		next.Epoch = t.Epoch + 1
		next.Entries = append(next.Entries, ids(ready)...)
		// From the flip on they forward queries to every aggregator: connected before it.
		if err := forEach(ready, func(n *ManagedNode) error {
			return n.call(ctx, c.stageTimeout(), protocol.StageAggregatorM, protocol.StageAggregatorReq{Table: next}, nil)
		}); err != nil {
			return err
		}
		recips, err := c.managed(sortedKeys(next.Nodes))
		if err != nil {
			return err
		}
		if err := c.flip(ctx, t.Epoch, next, append(recips, removed...)); err != nil {
			return err
		}
		s := time.Since(triggered).Seconds()
		flips = append(flips, protocol.EntryFlip{Epoch: next.Epoch, Nodes: ids(ready), Seconds: s})
		c.event("reconfig.entry_flip_s", s)
		log.Printf("controller: epoch %d: nodes %v are entries (%.2f s after the trigger)", next.Epoch, ids(ready), s)
		t, ready = next, nil
		return nil
	}
	tick := time.NewTicker(c.cfg.EntryFlipInterval.Duration)
	defer tick.Stop()
	for pending := n; pending > 0; {
		select {
		case d := <-done:
			pending--
			if d.err != nil {
				failed[d.node.ID] = d.err
				log.Printf("controller: node %d stays a data node and aggregator: its graph did not load: %v", d.node.ID, d.err)
			} else {
				ready = append(ready, d.node)
			}
		case <-tick.C:
			if err := promote(); err != nil {
				return t, flips, failed, err
			}
		}
	}
	return t, flips, failed, promote()
}

// graphSources assigns every new entry the existing entry it copies the graph from:
// round-robin over the live entries of t (by node ID) -- the draft of the next epoch, whose
// entries are those that stay -- with a cursor that carries over to the next reconfiguration,
// so k new nodes spread over the entries instead of all pulling from one, and successive
// one-node scale-outs do not all land on the same entry. With no live entry the nodes copy
// from the build output (single machine). The second result lists the peer assignments, for
// the reply.
func (c *Controller) graphSources(t *epoch.Table, adds []*ManagedNode) (map[placement.NodeID]protocol.Source, map[placement.NodeID]placement.NodeID) {
	entries := append([]placement.NodeID(nil), t.Entries...)
	sort.Slice(entries, func(i, j int) bool { return entries[i] < entries[j] })
	var live []*ManagedNode
	for _, id := range entries {
		if n, ok := c.nodes.Get(id); ok && n.Alive() {
			live = append(live, n)
		}
	}
	c.mu.Lock()
	start := c.graphNext
	c.graphNext += len(adds)
	c.mu.Unlock()
	srcs := map[placement.NodeID]protocol.Source{}
	from := map[placement.NodeID]placement.NodeID{}
	liveIDs := make([]placement.NodeID, len(live))
	for i, n := range live {
		liveIDs[i] = n.ID
	}
	addIDs := make([]placement.NodeID, len(adds))
	for i, n := range adds {
		addIDs[i] = n.ID
	}
	index, _ := c.genDirs(t)
	for dst, i := range roundRobin(addIDs, len(liveIDs), start) {
		if i < 0 {
			srcs[dst] = protocol.Source{Kind: "local", Dir: index}
			continue
		}
		srcs[dst] = protocol.Source{Kind: "peer", Addr: live[i].Info.BulkAddr}
		from[dst] = liveIDs[i]
	}
	return srcs, from
}

// roundRobin maps each of dsts, in order, to one of n sources: source (start+k) mod n for the
// k-th destination; -1 when there is no source.
func roundRobin(dsts []placement.NodeID, n, start int) map[placement.NodeID]int {
	out := make(map[placement.NodeID]int, len(dsts))
	for k, d := range dsts {
		if n == 0 {
			out[d] = -1
			continue
		}
		out[d] = (start + k) % n
	}
	return out
}

func without(s []placement.NodeID, id placement.NodeID) []placement.NodeID {
	out := s[:0:0]
	for _, x := range s {
		if x != id {
			out = append(out, x)
		}
	}
	return out
}

func sortedKeys[V any](m map[placement.NodeID]V) []placement.NodeID {
	out := make([]placement.NodeID, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

func union(a, b []placement.NodeID) []placement.NodeID {
	seen := map[placement.NodeID]bool{}
	var out []placement.NodeID
	for _, s := range [][]placement.NodeID{a, b} {
		for _, x := range s {
			if !seen[x] {
				seen[x] = true
				out = append(out, x)
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}
