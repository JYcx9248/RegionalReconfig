package agent

import (
	"math/rand"
	"testing"

	"rtier/internal/nodeclient"
)

func nodeRefs(holder uint16, locs, lists []uint32) nodeclient.RawRefs {
	return nodeclient.RawRefs{Holder: holder, Locs: locs, Lists: lists}
}

// A stream's requests, cut from its listing: together they are the listing, each vector once
// with its list, in the order of the locations; each holds at least batch locations unless it
// ends a range of the file; and no page's locations are in two of them.
func TestEachRawRequest(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, c := range []struct {
		perPage uint64
		batch   int
		n       int
		span    uint32 // locations are drawn below it
	}{
		{1, 64, 1000, 5000},               // a vector a page (Wikipedia): a request is batch locations
		{5, 64, 3000, 4000},               // dense: most pages are named in full
		{40, 64, 3000, 400000},            // sparse: few of a page's locations are named
		{40, 64, 1500, 2000},              // batch is about two pages
		{8, 1, 500, 600},                  // a request is a page
		{4, 100, 37, 1000},                // fewer locations than a request holds
		{3, 64, 20000, 5 * rawRangePages}, // several ranges, and pages of 3 across their ends
		{1, 64, 300, 40 * rawRangePages},  // most ranges hold a few locations, some none
		{4, 100, 0, 1},
	} {
		list := map[uint32]uint32{} // by location, as listed
		a := &rawPuller{perPage: c.perPage, listed: map[uint16][][]uint64{}}
		for len(list) < c.n {
			loc := rng.Uint32() % c.span
			if _, ok := list[loc]; !ok {
				list[loc] = rng.Uint32()
				a.add(nodeRefs(7, []uint32{loc}, []uint32{list[loc]}))
			}
		}
		ranges := a.listed[7]
		rangeOf := func(loc uint32) uint64 { return uint64(loc) / c.perPage / rawRangePages }
		var prev, prevLen = int64(-1), 0
		var prevLast uint32
		got, requests := 0, 0
		eachRawRequest(ranges, c.batch, c.perPage, func(locs, lists []uint32) bool {
			if len(locs) == 0 || len(locs) != len(lists) {
				t.Fatalf("%+v: a request of %d locations and %d lists", c, len(locs), len(lists))
			}
			for i, loc := range locs {
				if int64(loc) <= prev {
					t.Fatalf("%+v: location %d after %d", c, loc, prev)
				}
				prev = int64(loc)
				if l, ok := list[loc]; !ok || l != lists[i] {
					t.Fatalf("%+v: location %d with list %d, listed with %d (%v)", c, loc, lists[i], l, ok)
				}
			}
			if requests > 0 {
				if uint64(prevLast)/c.perPage == uint64(locs[0])/c.perPage {
					t.Fatalf("%+v: page %d is in two requests", c, uint64(locs[0])/c.perPage)
				}
				if prevLen < c.batch && rangeOf(prevLast) == rangeOf(locs[0]) {
					t.Fatalf("%+v: a request of %d locations inside a range", c, prevLen)
				}
			}
			// No longer than it has to be: without its last page it would be short.
			last := len(locs) - 1
			first := last
			for first > 0 && uint64(locs[first-1])/c.perPage == uint64(locs[last])/c.perPage {
				first--
			}
			if first >= c.batch {
				t.Fatalf("%+v: a request of %d locations, %d of them past the batch's page", c, len(locs), len(locs)-first)
			}
			prevLast, prevLen = locs[last], len(locs)
			got += len(locs)
			requests++
			return true
		})
		if got != c.n {
			t.Fatalf("%+v: %d of %d locations in %d requests", c, got, c.n, requests)
		}
		for r, keys := range ranges {
			if keys != nil {
				t.Fatalf("%+v: range %d is kept after it was sent", c, r)
			}
		}
	}

	// A send that fails ends the requests.
	a := &rawPuller{perPage: 1, listed: map[uint16][][]uint64{}}
	for loc := uint32(0); loc < 1000; loc++ {
		a.add(nodeRefs(1, []uint32{loc}, []uint32{0}))
	}
	sent := 0
	eachRawRequest(a.listed[1], 10, 1, func(locs, lists []uint32) bool {
		sent++
		return sent < 3
	})
	if sent != 3 {
		t.Fatalf("%d requests after the third failed", sent)
	}
}
