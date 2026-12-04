package e2e

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"rtier/internal/nodeclient"
	"rtier/internal/query"
)

// startStores starts the Remote baseline's raw-vector tier: n rtier_rawstore nodes on the
// fixture's page file, node i of n serving the pages of the i-th of n contiguous ranges of
// partitions, as n data nodes hold them at deployment. Returns their addresses, in the order the
// data nodes are given them (rtier_node --raw-remote).
//
// A tier of several nodes and its data nodes read the pages' partitions from the partition
// directory's page_part.bin, which rtier_segment --page-map adds as a run's runner does
// (run_local.py): written first, it is the end-to-end test of the flag. The fixture's directory is
// shared between tests, and the file is written under another name and renamed.
func startStores(t *testing.T, f *fixture, n int) []string {
	t.Helper()
	if n > 1 {
		out, err := exec.Command(filepath.Join(f.bin, "rtier_segment"), "--index", f.index, "--out", f.parts,
			"--page-map").CombinedOutput()
		if err != nil {
			t.Fatalf("rtier_segment --page-map: %v\n%s", err, out)
		}
		t.Logf("%s", strings.TrimSpace(string(out)))
	}
	var addrs []string
	for i := 0; i < n; i++ {
		addr, stop, err := startProc(f, "rtier_rawstore", "--index", f.index, "--partitions", f.parts,
			"--node", fmt.Sprint(i), "--nodes", fmt.Sprint(n), "--listen", "127.0.0.1:0", "--no-direct")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := stop(); err != nil {
				t.Error(err)
			}
		})
		addrs = append(addrs, addr)
	}
	return addrs
}

// indexWithoutPages is the fixture's index without its page file (vectors_*.bin), its PQ codes
// kept: the initial nodes of the Remote baseline bootstrap on it, which shows that none of them
// reads a raw vector -- only the remote tier can serve one.
func indexWithoutPages(t *testing.T, f *fixture) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "index-nopages")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(f.index)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), "vectors_") {
			continue
		}
		if err := os.Symlink(filepath.Join(f.index, e.Name()), filepath.Join(dir, e.Name())); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// TestRemoteUnderLoad is the Remote baseline (protocol "remote"): every raw vector stays in a
// separate tier of raw-store nodes (rtier_rawstore, two here, placed by partition), and every
// re-ranking reads its candidates' vectors from there, by location, and keeps none. Under load the
// cluster scales out and back in -- the partitions return to their first owners, whose postings
// then name themselves, holding nothing -- and every answer equals the single-node oracle's. No raw
// vector moves and no data node holds one at any point, not even in a read cache: the initial
// nodes bootstrap without the index's page file, the scale-in drains nothing, and the node that
// left stops at once.
func TestRemoteUnderLoad(t *testing.T) {
	f := getFixture(t)
	stores := startStores(t, f, 2)
	cl := newCluster(t, f, "remote", 2)
	cl.initialIndex = indexWithoutPages(t, f)
	tier := []string{"--raw-remote", strings.Join(stores, ",")}
	cl.addNode("n1", query.TwoPhase{}, tier...)
	cl.addNode("n2", query.TwoPhase{}, tier...)
	if err := cl.wait(cl.ctl.Ready, 60*time.Second); err != nil {
		t.Fatalf("initial deployment: %v (%s)", err, cl.ctl.LastError())
	}
	n3 := cl.addNode("n3", query.TwoPhase{}, tier...) // registers idle; joins at scale-out
	checkResidency(t, cl)

	stop := startLoad(cl, 4)
	time.Sleep(300 * time.Millisecond)
	out := rescale(t, cl, 3)
	if out.ToEpoch != out.FromEpoch+2 || len(out.Moved) == 0 || out.PQCodes == 0 || out.RawFetched != 0 {
		t.Errorf("scale-out reply %+v: want a data flip and an entry flip, moved partitions and PQ codes, no "+
			"raw vector fetched", out)
	}
	time.Sleep(300 * time.Millisecond)
	checkResidency(t, cl)
	in := rescale(t, cl, 2)
	if len(in.Removed) != 1 || in.Removed[0] != n3.ID() || in.DrainVectors != 0 || in.DrainSeconds != 0 {
		t.Errorf("scale-in reply %+v: want n3 removed, and nothing drained", in)
	}
	time.Sleep(300 * time.Millisecond)
	st := stop()
	t.Logf("%d queries, %d retries (unavailable: %v), max latency %v, per epoch %v",
		st.total, st.retries, st.retryWhy, st.maxLatency, st.epochs)
	if st.mismatches > 0 || st.errors > 0 {
		t.Fatalf("%d mismatches, %d errors; first: %s", st.mismatches, st.errors, st.firstProblem)
	}
	if st.total == 0 || len(st.epochs) < 3 {
		t.Fatalf("load did not span the reconfigurations: %v", st.epochs)
	}
	checkResidency(t, cl)

	// Every data node read its re-rankings' vectors from the tier and kept none: no read cache.
	var vectors uint64
	for _, ns := range cl.ctl.Status().Nodes {
		info, err := nodeclient.New(ns.Info.NodeAddr, 1).Info(cl.ctx)
		if err != nil {
			t.Fatal(err)
		}
		r := info.Remote
		if r.Nodes != uint64(len(stores)) || r.Failed != 0 || r.Bytes != r.Vectors*uint64(info.Raw.VecBytes) ||
			r.Requests < r.Calls || r.Requests > r.Calls*uint64(len(stores)) {
			t.Errorf("node %d (%s) remote reads %+v: want %d tier nodes, none failed, a request per tier node asked",
				ns.ID, ns.Name, r, len(stores))
		}
		if info.RawCache.Capacity != 0 {
			t.Errorf("node %d (%s) keeps a read cache of %d bytes", ns.ID, ns.Name, info.RawCache.Capacity)
		}
		vectors += r.Vectors
	}
	// Each node of the tier served the vectors on its partitions' pages, every page it read for them
	// once per request, from its cache or the file.
	var served uint64
	for i, addr := range stores {
		in, err := nodeclient.New(addr, 1).StoreInfo(cl.ctx)
		if err != nil {
			t.Fatal(err)
		}
		cached := in.RawCache.Capacity == 0 || in.RawCache.Hits+in.RawCache.Misses == in.Served.Pages
		if in.Node != i || in.Nodes != len(stores) || in.Served.Vectors == 0 || in.Served.Pages == 0 ||
			in.Served.Pages > in.Served.Vectors || in.Served.Errors != 0 ||
			in.Served.Bytes != in.Served.Vectors*uint64(in.VecBytes) || !cached {
			t.Errorf("tier node %d (%s): %+v: want the vectors on its pages served, without an error", i, addr, in)
		}
		served += in.Served.Vectors
	}
	if vectors == 0 || served != vectors {
		t.Errorf("the data nodes read %d raw vectors, the tier served %d: want the same, more than none", vectors, served)
	}

	// The node that left holds no raw vector and no posting names it: it stops, and every answer
	// stays exact.
	if got := cl.ctl.Status().Table.Placement.PartitionsOf(n3.ID()); len(got) != 0 {
		t.Fatalf("n3 still owns %v", got)
	}
	cl.stopDataNode(n3)
	exactPass(t, cl, nil)
}
