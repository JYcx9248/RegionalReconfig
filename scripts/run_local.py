#!/usr/bin/env python3
"""Run one rtier experiment on a single machine.

Adapted from Koala's scripts/runExperiment.py (config -> deploy -> load -> timed
reconfigurations -> collect results -> clean up), without Kafka and SSH:

  1. build the index (fusion_build) and ground truth (fusion_gt) unless they are there
  2. assign the posting lists to partitions (Assignment, a file, or Partition, a generator) and
     write the partitions (rtier_segment)
  3. rewrite config.yaml (below), start the controller, then one rtier_node + rtier-agent per
     node, each once the previous one registered (n1, n2, ... get IDs 1, 2, ...); initial nodes
     with a warmup snapshot start on it (below)
  4. wait for the initial deployment, start the open-loop load generator
  5. trigger the configured reconfigurations (rtier_ctl.py -> Rescale, Rebuild; update batches
     through bin/rtier-updater)
  6. collect metrics.jsonl (+ SQLite in Koala's layout), loadgen CSV, logs, timeline.svg,
     reconfigurations.json (updates.json, the batches', and answers.bin, their runs' scored
     answers); each node's stats log (stats-<node>.jsonl) and, with
     NodeResources, cgroups.jsonl, both on the monotonic clock of clock.json; the experiment as
     it ran (experiment.json, which the analysis scripts read) and the config.yaml the processes
     read, the code it ran (revision.txt, revision.diff) and the PQ budget it found
     (pq-budget.json); a warmup run writes snapshot.json, what it saved
  7. stop everything

    python3 scripts/run_local.py configs/experiment.example.json results/run1

scripts/run_cluster.py runs the same experiment with the nodes on other machines (Hosts; see its
doc).

An experiment is a JSON file of flat keys, complete on its own (scripts/experiment_config.py has
the format and every key; `python3 scripts/experiment_config.py CONFIG.json` checks one). As in
Koala, every process reads one system configuration, config.yaml at the repository root: before
a run this script rewrites it -- every key at its default (bin/rtier-controller -defaults), then
the run's own values (the addresses, the index and partitions, where metrics and diagnostics
go), then each of its keys the experiment sets by name ("Protocol", "StageTimeout",
"NodeConns", ...) -- and an agent's own settings (its name, data node, addresses, directory)
come on its command line. A checkout runs one experiment at a time, then.

The stages record what they were made with: an index (IndexDir, default WorkDir/index) built
with other build flags (BuildArgs) stops the run instead of being rebuilt (that can take hours),
the partitions are made again when the index or the assignment changes, and a ground truth made
of other vectors, queries or stride stops the run too.

"Type": "warmup" makes a warmup run: the initial deployment (no spare node), then each initial
node saves the presence bits of its raw vectors next to its raw file (rtier-client save-raw)
and its PQ codes (rtier-client save-pq, pq.codes), everything stops, and each node's raw file,
bits and codes are moved into a snapshot -- under
SnapshotDir (default WorkDir/snapshots), named by the number of initial nodes and a digest of
what the vectors are made of -- with its manifest, snapshot.json, written last; no load, no
reconfiguration. The digest is of content alone (the index's meta.txt; the partitions' manifest,
list -> partition map and segments; the placement; the number of initial nodes), so a snapshot
fits wherever the same files are: made on one machine, it serves the runs of another, given the
same index and partition files (copied, not rebuilt: two builds of the same data differ) and the
same SnapshotDir, under which each initial node n<i>'s machine has snapshot.json and n<i>/. A
later run copies the raw files into each initial node's directory (cp --reflink=auto
--sparse=always: at once on XFS or btrfs, a copy of the node's share elsewhere) and starts its
rtier_node with --raw-reuse and --pq-file on the snapshot's codes, where they are (a node only
reads them, at its start), so that its bootstrap copies no raw vector and reads no PQ code from
the index; once deployed, it checks that every such node got the partitions its snapshot was
made for. A run without one bootstraps from the index and says why (what the closest snapshot
there differs in); with "RequireSnapshot": true it stops instead, before anything starts. A
snapshot made before the codes were saved with it (2026-11-07) has none: its nodes read their
codes from the index, all of a node's in one pass over pq_codes.bin. The backend does not
matter to a snapshot: a warmup on the CPU backend serves GPU runs.

The stage records (an index's build flags and base file, a ground truth's vectors, queries and
stride, the partitions' index and assignment) name files by absolute path: data prepared on one
machine is used on another as is when it sits at the same paths there (/data/..., say), as a
cluster's hosts need anyway.

"Partition": {"Generator": "gp", "Partitions": 64, "KaMinPar": PATH} makes the assignment: GP on
the list heads over the navigation graph, with unit weights, so that the initial split balances
the number of lists per node (the decided part of U2; the gp_kaminpar binary is built from
scripts/testing/gp). The generators "spatial" and "range" are placeholders; without Partition,
"Assignment" names the assignment file (u64 n, u32 partition[n]).

"GroundTruthStride": 10 gives every 10th query its ground truth, and only those (fusion_gt
--stride; the ground truth's row r is query 10r, the load generator's -gt-stride): a query file
longer than the run, which repeats no query, has recall measured all through the run for a tenth
of the brute-force cost. The recall averages the queries that have it.

Two things a capacity-driven scale-out run needs:

  "Calibrate": {"Rates": [50, 100, 200, 400], "SecondsPerRate": 15} runs the load generator once
      per rate and reports where the cluster stops keeping up. That number sets the rate of the
      real run -- adding a node shows nothing under a load one node already serves. An
      experiment with Calibrate measures capacity and stops. With Reconfigurations, it measures
      the cluster they leave, since one larger than the initial deployment exists only after a
      scale-out: they run first, in trigger order, without load, each to its end. Its Protocol
      must then be one whose rescale returns with every raw vector moved (copy-then-flip,
      stop-and-copy, lazy-stream); with lazy, the calibration would measure the fetches.
  "Load": {"Rate": 200, "RateSteps": "30:600"} raises the offered load during the run (here to
      600 q/s at 30 s), which is the situation a scale-out answers.

"Load": {"Users": 8, "UserSteps": "30:24,70:8"} replaces the arrival rate with closed-loop users:
8 concurrent users, 24 from 30 s, 8 again from 70 s, each sending its next query when the last
one returned.

Load.WarmupSeconds: 15 marks the first 15 s of load as warm-up: scripts/compare_runs.py leaves
those queries out of its figures and numbers.

Load.DrainSeconds (300 by default) is how long a run waits after the load ended for the answers
still due: an open-loop run that ends with a backlog drains it without new arrivals.

Load.RetryForSeconds: 30 makes the clients wait for their answers: a query refused as
unavailable (admission paused by stop-and-copy) is retried for up to 30 s after its scheduled
time, and the wait counts in its latency. Without it a refused query is retried three times and
then fails, so it is missing from the mean latency; comparing protocols by their mean latency
needs it (scripts/compare_runs.py). A query refused by an entry that left (a scale-in, a full
rebuild) is retried on the entries of the newer epoch at once, with or without it: the
refusal carries that epoch, and the client reads its list again (U17).

"StageTimeout": "2h" (config.yaml's) bounds each long step of a reconfiguration -- staging, the
graph, a raw stream or drain, a grace period, a reclaim -- in the controller and in every agent
(30m by default). A step grows with the dataset and the transfer rate: a billion vectors put a
32-71 GB graph on every new entry. ReadyTimeoutSeconds (600) bounds the initial deployment,
which copies every partition's vectors from the index (unless they start on a warmup snapshot).

"NodeConns": 8 (config.yaml's default) is how many requests of each kind an aggregator keeps in
flight to one data node, each on its own connection: RERANKs, and FILTERs (with the rest) -- a
RERANK waits at the holders for the raw vectors it lacks, and the FILTERs of other queries must
not wait behind it. Set it for the hardware, the data nodes' engine workers and the aggregators'
number.

"Backend": "gpu" runs the data nodes on the GPU filter backend (a CUDA build of the engine);
"GPUs": [0, 1, 4, 5] gives node i the i-th of those GPUs, named by nvidia-smi index, UUID
("GPU-...") or PCI bus id ("06:00.0"), and nodes take turns when there are fewer GPUs than nodes;
the log records each node's card (model, bus id, UUID). Indices can change with the hardware
(they did on the lab server), a bus id stays with a slot, and only a UUID stays with a card.
Without GPUs every node uses the first GPU.

"RawStreams": 2 and "RawBatchBytes": 1048576 (config.yaml's defaults) set how a raw-vector
stream (copy-then-flip's copy, lazy-stream's stream, a scale-in's drain) pulls from each source:
over that many connections at once, that many bytes of vectors per request. "RawPath": "node"
(the default without TransferRateBytesPerSec) runs it data node to data node, as lazy fetches;
"agent" through both agents, the only path the transfer rate paces. "agent" with RawStreams 1
and RawBatchBytes 65536 is the stream as it was before 2026-10-09: one 64 KB request in flight
per source, ~80 MB/s per source on the lab server (internal/agent/control.go).

"Reconfigurations": [{"TriggerTimeSeconds": 90, "DataNodes": 4}] rescales to 4 data nodes at
90 s, placed by the controller's placement policy (Placement). {"TriggerTimeSeconds": 90,
"Plan": P} goes to the placement plan P names instead -- a scale-out, a scale-in or a rebalance
at the same size: {"owners": {"n1": [0, 1, 2], "n3": [3, 4], ...}} gives each data node of the
next epoch its partitions, nodes by name (n1, n2, ... as this script starts them) or ID;
from_epoch is optional (protocol.Plan). P is the plan itself or the path of a JSON file with
one, relative to the experiment file. `bin/rtier-client rescale -dry-run -save-plan plan.json N`
writes the plan the policy would carry out, to start from.

{"TriggerTimeSeconds": 90, "Migrate": {"From": "n4", "To": "n5"}} is a task migration: every
partition of n4 goes to n5 (an idle node, which joins, or another data node), and n4 leaves the
placement without being drained -- it stays the holder of its raw vectors, which n5 fetches on
demand. With "FetchExtra" N > 0, n5 also brings the rest in the background: N more vectors after
each of its fetches from n4 (the query's lists first, then the other postings naming n4), and,
while none of those is queued, requests of Load.N + N of its own (Load.N: the most one fetch
brings), until no posting names n4; the migration returns then (reply: migrate_seconds after the
flip, migrate_vectors), and n4 is offline as far as the system is concerned (its process runs on).
With FetchExtra 0 it returns after the flip, and n4 stays the holder (reply: holding) -- Koala's
fetch-on-demand; the rest, Koala's eventual migration (Fig. 12). Lazy only: the other protocols
move every raw vector themselves, and a migration is then its plan.

{"TriggerTimeSeconds": 90, "Rebuild": {"Index": DIR, "Partitions": DIR}} moves the cluster to the
next index generation at 90 s (U14 full rebuild, bin/rtier-client rebuild): DIR holds
fusion_build's output, built with this index's codebook and page layout (its output directory
seeded with pq_codebook.bin, pq_codes.bin, layout_<L>.map and vectors_<L>.bin), and the
partitions rtier_segment made of it; relative paths are relative to the experiment file. The
nodes beyond InitialNodes are the spares ("Spares": how many, default as many as the data
nodes). "Placement": "affinity" (default) or "random", and "StopTheWorld": true for the baseline
without spares.
The data nodes need room for the next generation's lists (--max-list-len in NodeArgs, or
Updates.MaxListLen); without Updates the request carries what its lists need of the nodes'
candidate buffers (below), which are sized for both generations. After update batches the generation must hold the data they made
(fusion_build --from-index ... --exclude ... --insert FILE@FIRST_ID@FIRST_LOC: version.json): a
rebuild whose generation does not hold exactly the batches before it -- their files, and the IDs
and locations they got -- stops the run, before the deployment where the files tell.

{"TriggerTimeSeconds": 180, "Update": {"Inserts": FILE, "Deletes": FILE}} applies a batch of
dataset updates at 180 s (U14, bin/rtier-updater): the vectors in Inserts (the index's element
type, .fbin/.u8bin/.i8bin) are inserted and the IDs in Deletes (text, one per line, or a u32 .bin)
deleted, as one content epoch -- staged next to the current version, flipped, the old epoch's
queries let finish, reclaimed. Their paths are relative to the repository, as Base's. With
"SplitLen" and "MergeLen" a major epoch follows the batch when its owners report a list longer or
shorter than that (at most "MajorMax" lists); "Split" and "Merge" name lists for one. Like a
rescale, an entry runs to its end before the next one starts, whatever its trigger time: a batch
and a rescale never overlap. The update controller's router (an rtier_node on the index's graph)
runs on this machine from the start; its state -- where the next batch's IDs and locations
start, the major epochs' graph patches -- is in WorkDir/updater, emptied at the start of every
run. updates.json in the results has each batch's record (rtier-updater -record: its epochs, its
phases from the staging to the reclaim, the IDs it inserted), updater.log its output. A run with
batches needs "Updates" (below), with room for every vector they insert. Its recall in
latency.csv, against the one GroundTruth, holds only until the first batch flips: the load
generator keeps the answers of the queries the ground truth covers, with their epochs
(answers.bin, written at the end), and scripts/score_answers.py scores each against the data
version its epoch read.

"Updates": {"Headroom": 1.5} lets update batches (U14) run against the cluster
(bin/rtier-updater; config.yaml's AllowUpdates). Every data node leaves room for 1.5 times the
index's vectors and raw-vector locations (rtier_node --max-vectors, --max-pages) and for lists
twice as long as the longest ("ListHeadroom": 2.0, or "MaxListLen": N; --max-list-len), and its
PQ budget grows by the same factor (PQCapacity). Without Updates the dataset is static: no room,
and the controller refuses update batches.

"PQCapacity": "auto" (the default) gives every data node a PQ budget (rtier_node --pq-capacity:
its GPU memory, in codes) of the most distinct vectors one node's partitions name at the
smallest size the cluster takes -- its initial size, or a smaller one a rescale goes to -- or in
a plan the run goes to, plus PQHeadroom (0.1): a node never holds more codes than that (U1), and
no node could hold them all, which is what partitioning is for (bin/rtier-client pq-share counts
them; pq-budget.json in the results has what it found). A number sets the budget; "all" leaves
every node room for the whole ID space (rtier_node's default), as does "auto" for a run with a
rebuild, whose placement is made at run time, or for one whose fullest node names nearly every
vector anyway. --pq-capacity in NodeArgs wins over all of them.

Every data node's candidate buffers -- the postings one request may gather, allocated once per
worker (the GPU backend's in device memory) -- are sized for the lists: the postings of the
max_nprobe longest (rtier_node --max-candidates; bin/rtier-client max-candidates, which reads the
segments' list tables), since a request names each of its lists once. Not with Updates, whose
batches lengthen and add lists: each node then has room for max_nprobe lists of --max-list-len,
as "--max-candidates 0" in NodeArgs gives without them. max-candidates.json in the results has
what was found.

"FetchCacheShare": 0.05 bounds each data node's fetch cache -- raw vectors fetched for queries,
kept in memory until the writer has put them on the SSD; past the bound a fetching query installs
its own -- at that share of the memory the node may use (rtier_node --fetch-cache-share): its
cgroup's limit (NodeResources' MemoryMax here) or else its machine's. A share, so that one
setting fits every machine; without one the bound is 2 GB. It is a write buffer, not a read
cache: it holds what was fetched and not yet written, whatever the bound.

"RawCacheShare": 0.05 gives each data node a read cache of raw-vector pages, in front of its raw
vectors as of a black box: re-ranking's reads and those it serves to other nodes (a query's fetch,
a stream's or a drain's pull) look there first and keep what they read (rtier_node
--raw-cache-share, fusion/raw_cache.h). A share of the memory the node may use, as
FetchCacheShare's; none without one (since 2026-12-01: the experiments run without it).

"Protocol": "remote" with "RemoteNodes": 4 runs the Remote baseline (Koala's Remote). Every raw
vector stays in a separate tier of 4 raw-store nodes, s1 to s4, started before the data nodes:
rtier_rawstore on the index's page file, node k serving by location the vectors on the pages of
the k-th of 4 contiguous ranges of partitions, read as a data node reads its own -- the I/O
backend, queue depth and direct reads of NodeArgs, ReadIOPSPerNode, a read cache only with
RawCacheShare. The tier holds the partitions as 4 data nodes hold them at deployment (the split of
the placement policies' Initial: P / 4 each, one more on each of the first P mod 4), so that the
baseline differs from the system only in where the raw vectors are (user, 2026-12-04; until then,
and in every Remote run up to 2026-12-03, by a hash of the page): a page goes with the partition
of the primary list of the vector in its lowest occupied slot (fusion/raw_remote.h). With more than one
tier node the stages add that table to the partitions, page_part.bin (rtier_segment --page-map),
unless it is there; the tier's nodes and the data nodes read it. Every data node reads each
re-ranking's vectors from the tier (rtier_node --raw-remote) and keeps none, not even in a read
cache (RawCacheShare does not apply to it): its bootstrap reads no page file, and a
reconfiguration stages and flips as lazy's but moves none and drains nothing. A warmup snapshot
gives the data nodes their PQ codes only. Each tier node's stats log comes to rawstore-s<k>.jsonl
in the results, on the clock of clock.json. No update batch, rebuild or warmup run (they give data
nodes raw vectors). On a cluster (run_cluster.py), the tier's nodes run on the hosts of
Hosts.Remote.

Placeholders of decided design questions (see `bin/rtier-client design`) fail with "undecided":
  U5  "Strategy": "two-phase", the default, is the decided one (exactly the single-node
      answer); "proportional-quota" is the placeholder.
  U11 Load.Arrivals: "poisson", the default, over the query file; "semdn" is the placeholder.

With "Emulation": {"Netns": true, "Delay": "100us", "Rate": "10gbit"} (run as root), every node
runs in its own network namespace (scripts/emulation/netns.sh) and the controller listens on the
bridge address 10.10.0.1. Delay and rate values are per-experiment choices.
"""

import concurrent.futures
import hashlib
import json
import math
import os
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment_config  # noqa: E402
from rtier_ctl import Controller  # noqa: E402
from plot_run import read_latency, summarize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, **kw):
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


def rate_steps(v) -> str:
    """Load.RateSteps as the load generator's -rate-steps: "30:400,90:800", a list of "30:400"
    strings, or a list of [30, 400] pairs."""
    if not v:
        return ""
    if isinstance(v, str):
        return v
    return ",".join(s if isinstance(s, str) else f"{s[0]}:{s[1]}" for s in v)


def calibration_step(rows: list, rate: float) -> dict:
    """One rate of a calibration run. Kept up = answered by the end of the sending window: the
    load generator waits for every answer before it exits, so counting all of them (summarize's
    answered_per_s) always comes out at the offered rate, however far behind the cluster fell."""
    s = summarize(rows)
    s["offered_per_s"] = rate
    end = rows[-1]["t"] if rows else 0.0
    done = sum(1 for r in rows if r["status"] == "ok" and r["t"] + r["us"] / 1e6 <= end)
    s["answered_in_window_per_s"] = round(done / s["seconds"], 1) if s["seconds"] else 0.0
    s["behind_at_end"] = len(rows) - done
    return s


def saturation(table: list) -> float:
    """The highest offered rate kept up with, every lower one too (a noisy pass above a failure
    does not count). Kept up: at most 2% short by the end of the window -- 5% let a rate 3% above
    capacity pass, its backlog growing all along."""
    served = 0
    for s in sorted(table, key=lambda s: s["offered_per_s"]):
        if s["answered_in_window_per_s"] < 0.98 * s["offered_per_s"] or s["status"].get("ok") != s["queries"]:
            break
        served = s["offered_per_s"]
    return served


def read_kv(path: str) -> dict:
    """key=value lines: the index's meta.txt, a partition manifest."""
    kv = {}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv


def update_args(cfg: dict, index: str, parts: str) -> list:
    """rtier_node flags for updates (U14): room for inserted vectors, their locations and
    longer lists."""
    upd = cfg.get("Updates")
    if upd is None:
        return []
    meta, man = read_kv(os.path.join(index, "meta.txt")), read_kv(os.path.join(parts, "manifest.txt"))
    head = float(upd.get("Headroom", 1.5))
    if head < 1:
        raise RuntimeError("Updates.Headroom must be at least 1")
    max_len = upd.get("MaxListLen") or math.ceil(int(man["max_list_len"]) * float(upd.get("ListHeadroom", 2.0)))
    n, pages = int(meta["num_vectors"]), int(man["num_pages"])
    # Every inserted vector takes an ID and a raw-vector location after the index's, never handed
    # out again (deletes free neither): the batches the run triggers must fit, or the last one
    # would fail half-way through the run.
    ins = inserts_of(cfg)
    vpp = int(man.get("vectors_per_page", 1))
    need = max((n + ins) / n, (pages * vpp + ins) / vpp / pages)
    if ins and (n + ins > math.ceil(n * head) or pages * vpp + ins > math.ceil(pages * head) * vpp):
        sys.exit(f"Updates.Headroom {head:g} leaves too little room: the run's batches insert {ins} vectors, "
                 f"each with an ID and a raw-vector location after the index's: set it to at least {need:.3f}")
    return ["--max-vectors", str(math.ceil(n * head)), "--max-pages", str(math.ceil(pages * head)),
            "--max-list-len", str(int(max_len))]


def flag_value(args: list, name: str):
    """The value an rtier_node flag has in args (NAME V or NAME=V), or None."""
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a[len(name) + 1:]
    return None


def candidate_args(cfg: dict, parts: str, node_args: list, reconfigs: list, out_dir: str) -> list:
    """--max-candidates, unless NodeArgs has it: the data nodes' candidate buffers sized for the
    lists, the postings of the max_nprobe longest (bin/rtier-client max-candidates), since a request
    names each of its lists once. That is the most of this generation's and of each generation a
    rebuild of the run goes to, whose request carries its own: the nodes check it when they switch.
    Not with Updates, whose batches lengthen and add lists: the nodes keep room for max_nprobe lists
    of --max-list-len each, as "--max-candidates 0" in NodeArgs keeps without them. What it found
    goes to max-candidates.json."""
    given = flag_value(node_args, "--max-candidates")
    if cfg.get("Updates") is not None:
        if given not in (None, "0"):
            sys.exit("NodeArgs --max-candidates sizes the candidate buffers for lists that never change, "
                     "but the run has Updates, whose batches lengthen and add lists")
        return []
    if given == "0":
        return []
    nprobe = int(flag_value(node_args, "--max-nprobe") or 256)  # rtier_node's default
    gbin = paths_of(cfg)[2]

    def bound(d):
        cmd = [f"{gbin}/rtier-client", "max-candidates", "-partitions", d, "-max-nprobe", str(nprobe)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"candidate buffers: {' '.join(cmd)}: {r.stderr.strip()}")
        return json.loads(r.stdout)

    gens = {parts: bound(parts)}
    for rc in reconfigs:
        if rc.get("rebuild"):
            src = rc["request"]["source"]
            if src["parts_dir"] not in gens:
                gens[src["parts_dir"]] = bound(src["parts_dir"])
            src["max_candidates"] = gens[src["parts_dir"]]["max_candidates"]
    most = max(g["max_candidates"] for g in gens.values())
    json.dump({"max_nprobe": nprobe, "max_candidates": int(given or most), "generations": gens},
              open(os.path.join(out_dir, "max-candidates.json"), "w"), indent=2)
    if given:
        if int(given) < most:
            sys.exit(f"NodeArgs --max-candidates {given}: a request may gather {most} postings "
                     f"(the {nprobe} longest lists'), and would fail")
        return []
    g = gens[parts]
    log(f"candidate buffers: {most} postings per request, the {nprobe} longest lists' "
        f"({g['product']} for {min(nprobe, g['lists'])} lists as long as the longest, {g['longest']})")
    return ["--max-candidates", str(most)]


def pq_args(cfg: dict, index: str, parts: str, node_args: list, reconfigs: list, out_dir: str) -> list:
    """--pq-capacity, unless NodeArgs has it: PQCapacity N, "all" (the whole ID space,
    rtier_node's default) or "auto" (the default). Auto sizes it by U1: a node never holds more
    PQ codes than at the smallest size the cluster takes, so the budget is the most distinct
    vectors one node's partitions name at that size -- the placement policy's split, exact at
    the initial size, an estimate below it -- and in every plan the run goes to (exact), plus
    PQHeadroom (0.1), times Updates.Headroom with updates, whose inserts add codes. A full rebuild's placement is made at run time: such a run gets the whole ID
    space. What it found goes to pq-budget.json."""
    if "--pq-capacity" in node_args:
        return []
    want = cfg.get("PQCapacity", "auto")
    if want == "all":
        return []
    if want != "auto":
        if not str(want).isdigit():
            sys.exit(f"PQCapacity is {want!r}: auto, all or a number of PQ codes")
        return ["--pq-capacity", str(int(want))]
    if any(rc.get("rebuild") for rc in reconfigs):
        log("PQ budget: the whole ID space (PQCapacity auto, and a rebuild's placement is made at run time)")
        return []
    gbin = paths_of(cfg)[2]

    def share(extra):
        cmd = [f"{gbin}/rtier-client", "pq-share", "-partitions", parts] + extra
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"PQ budget: {' '.join(cmd)}: {r.stderr.strip()}")
        return json.loads(r.stdout)

    smallest = min([int(cfg.get("InitialNodes", 1))] +
                   [rc["data_nodes"] for rc in reconfigs if "plan" not in rc and rc.get("data_nodes")])
    shares = {f"{smallest} node{'s' if smallest > 1 else ''}": share(
        ["-nodes", str(smallest)] + (["-placement", cfg["Placement"]] if cfg.get("Placement") else []))}
    for i, rc in enumerate(reconfigs):
        if "plan" in rc:
            path = os.path.join(paths_of(cfg)[0], f"pq-share-plan-{i}.json")
            json.dump(rc["request"]["plan"], open(path, "w"))
            shares[f"plan {i + 1} ({rc['plan']})"] = share(["-plan", path])
    most = max(s["max"] for s in shares.values())
    upd = cfg.get("Updates")
    grow = float(upd.get("Headroom", 1.5)) if upd is not None else 1.0
    budget = math.ceil(most * (1 + float(cfg.get("PQHeadroom", 0.1))) * grow)
    ids = math.ceil(int(read_kv(os.path.join(index, "meta.txt"))["num_vectors"]) * grow)
    json.dump({"budget": budget if budget < ids else None, "id_space": ids, "shares": shares},
              open(os.path.join(out_dir, "pq-budget.json"), "w"), indent=2)
    seen = ", ".join(f"{k}: {v['max']}" for k, v in shares.items())
    if budget >= ids:
        log(f"PQ budget: the whole ID space ({ids}): the fullest node names {most} vectors ({seen})")
        return []
    log(f"PQ budget: {budget} codes per node, {100 * budget / ids:.0f}% of the ID space: the fullest node names "
        f"{most} vectors ({seen})")
    return ["--pq-capacity", str(budget)]


# ------------------------------------------------------------------- the Remote baseline

def remote_tier(cfg: dict) -> int:
    """How many nodes the Remote baseline's raw-vector tier has: "RemoteNodes", or on a cluster one
    per Hosts.Remote entry -- at least one with "Protocol": "remote", none without it. Such a run
    does nothing that would bring its data nodes raw vectors, which they never hold: no update
    batch, no rebuild, no warmup snapshot (of the nodes' raw vectors)."""
    hosts = (cfg.get("Hosts") or {}).get("Remote") or []
    n = cfg.get("RemoteNodes", len(hosts))
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        sys.exit(f"RemoteNodes is {n!r}: a number of nodes")
    if hosts and n > len(hosts):
        sys.exit(f"RemoteNodes is {n}, Hosts.Remote names {len(hosts)} hosts: one per node")
    if cfg.get("Protocol") != "remote":
        if n:
            sys.exit('RemoteNodes and Hosts.Remote are the Remote baseline\'s raw-vector tier: "Protocol": "remote"')
        return 0
    if n < 1:
        sys.exit('"Protocol": "remote" reads every raw vector from a tier of raw-store nodes: "RemoteNodes": N '
                 "(on a cluster, Hosts.Remote)")
    if "Updates" in cfg or any("Update" in rc or "Rebuild" in rc for rc in cfg.get("Reconfigurations") or []):
        sys.exit('"Protocol": "remote" takes no update batch and no rebuild: the tier serves the index\'s vectors, '
                 "and its data nodes hold none")
    if cfg.get("Type") == "warmup":
        sys.exit('A warmup snapshot saves the data nodes\' raw vectors, which "Protocol": "remote" never gives them: '
                 "make it with another protocol (its PQ codes serve a remote run)")
    return n


def store_args(cfg: dict, node_args: list) -> list:
    """rtier_rawstore's flags beyond its place in the tier: what a data node reads its own raw
    vectors with -- the I/O backend, the queue depth and direct reads (NodeArgs), the read budget
    (ReadIOPSPerNode) -- and the read cache another protocol's data nodes would have (RawCacheShare,
    none without it). The tier is our raw store as a data node runs it, on machines of its own."""
    args = []
    for flag in ("--io", "--io-depth"):
        v = flag_value(node_args, flag)
        if v is not None:
            args += [flag, v]
    if "--no-direct" in node_args:
        args.append("--no-direct")
    res = cfg.get("NodeResources") or {}
    if res.get("ReadIOPSPerNode"):
        args += ["--read-iops", str(res["ReadIOPSPerNode"])]
    if cfg.get("RawCacheShare") is not None:
        args += ["--raw-cache-share", repr(float(cfg["RawCacheShare"]))]
    return args


def store_command(ebin: str, index: str, parts: str, listen: str, node_dir: str, k: int, n: int, args: list) -> list:
    """Node k of the tier's n (1-based, as s1, s2, ... are named): the index's page file, of which it
    serves the pages of the k-th of n contiguous ranges of partitions (fusion/raw_remote.h; with n
    above 1 it reads the pages' partitions from the partition directory's page_part.bin, page_map),
    and its stats log."""
    return [f"{ebin}/rtier_rawstore", "--index", index, "--partitions", parts, "--node", str(k - 1),
            "--nodes", str(n), "--listen", listen, "--stats-file", os.path.join(node_dir, "stats.jsonl")] + args


def store_ready(name: str, host: str, line: str, node_dir: str) -> dict:
    """A node of the tier as its READY line ("READY tcp=PORT t=CLOCK") makes it known: its address,
    and the offset of this machine's monotonic clock from its own, as of the line's arrival -- its
    stats log goes on this machine's clock (collect_tier_stats), as the controller stamps the data
    nodes' on arrival."""
    fields = dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)
    return {"name": name, "addr": f"{host}:{fields['tcp']}", "offset": time.monotonic() - float(fields["t"]),
            "stats": os.path.join(node_dir, "stats.jsonl")}


def collect_tier_stats(tier: list, out_dir: str, read) -> None:
    """After the run, each node of the tier's stats log into rawstore-<name>.jsonl in the results,
    every record's "t" on this machine's clock (the clock of clock.json) and its own as "node_t".
    read(node) returns the log's text. Apart from the data nodes' stats-<node>.jsonl, whose records
    say other things."""
    for t in tier:
        try:
            text = read(t)
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            log(f"{t['name']}: its stats log could not be read: {e}")
            continue
        with open(os.path.join(out_dir, f"rawstore-{t['name']}.jsonl"), "w") as f:
            for line in text.splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # a line cut short by the stop
                rec["node_t"] = rec["t"]
                rec["t"] = round(rec["t"] + t["offset"], 3)
                f.write(json.dumps(rec) + "\n")


def check_load(cfg: dict) -> None:
    """Stops a run whose load is not numbers before the deployment, which takes minutes on a large
    index: rates are filled in by hand from a calibration run (SET_ME in a template)."""
    if cfg.get("Calibrate"):
        return
    load = cfg.get("Load", {})
    try:
        float(load.get("Rate", 100))
        for step in filter(None, rate_steps(load.get("RateSteps")).split(",")):
            t, r = step.split(":")
            float(t), float(r)
    except (TypeError, ValueError):
        sys.exit(f'Load.Rate is {load.get("Rate")!r} and Load.RateSteps {load.get("RateSteps")!r}: '
                 'set them to numbers (RateSteps: "seconds:rate,...")')


_crcs = {}


def file_crc32(path: str) -> str:
    """CRC-32 of a file, as fusion_build records a data version's files (version.json)."""
    key = (path, os.path.getsize(path), os.path.getmtime(path))
    if key not in _crcs:
        crc = 0
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                crc = zlib.crc32(chunk, crc)
        _crcs[key] = "%08x" % (crc & 0xFFFFFFFF)
    return _crcs[key]


def generation_version(index_dir: str):
    """The data version a next generation holds (version.json: fusion_build --from-index), as
    (each inserts file's (CRC-32, first ID, first location), in order; the deletes files' CRC-32s,
    sorted); None for a generation built from data alone."""
    path = os.path.join(index_dir, "version.json")
    if not os.path.exists(path):
        return None
    rec = json.load(open(path))
    return ([(e["crc32"], e["first_id"], e["first_loc"]) for e in rec["insert"]],
            sorted(e["crc32"] for e in rec["exclude"]))


def check_generations(reqs: list) -> None:
    """A full rebuild keeps the data: its next generation must hold what the batches before it made
    (U14) -- their inserts and deletes, the same files in the same order -- and a generation
    built from data alone fits only a rebuild that no batch precedes. Checked before the
    deployment on the files; the IDs and locations the batches got, when the rebuild is due
    (check_rebuild)."""
    ins, dels = [], []
    for rc in reqs:
        if "update" in rc:
            if rc["update"].get("Inserts"):
                ins.append(file_crc32(rc["update"]["Inserts"]))
            if rc["update"].get("Deletes"):
                dels.append(file_crc32(rc["update"]["Deletes"]))
            continue
        if not rc.get("rebuild"):
            continue
        index = rc["request"]["source"]["index_dir"]
        v = generation_version(index)
        have = ([c for c, _, _ in v[0]], v[1]) if v else ([], [])
        if have != (ins, sorted(dels)):
            sys.exit(f"Reconfigurations: {rc['what']}: {index} holds "
                     + (f"a data version of {len(v[0])} inserts files and {len(v[1])} deletes files" if v
                        else "the data it was built from")
                     + f", but the batches before it insert from {len(ins)} files and delete from {len(dels)} "
                     "(fusion_build --from-index, version.json)")


def check_rebuild(rc: dict, updater) -> None:
    """A full rebuild that is due: its next generation holds the data the run's committed batches
    made, with the IDs and raw-vector locations they got (updates.json)."""
    v = generation_version(rc["request"]["source"]["index_dir"]) or ([], [])
    ins, dels = [], []
    for e in (updater.results if updater else []):
        b = e.get("batch") or {}
        if b.get("to_epoch", 0) <= b.get("from_epoch", 0):
            continue  # it did not flip
        if e.get("inserted"):
            ins.append((file_crc32(e["update"]["Inserts"]), e["ids"][0], e["locations"][0]))
        if e["update"].get("Deletes"):
            dels.append(file_crc32(e["update"]["Deletes"]))
    if (v[0], v[1]) != (ins, sorted(dels)):
        raise RuntimeError(f"{rc['what']}: the next generation holds inserts {v[0]} and deletes {v[1]}, the run "
                           f"committed inserts {ins} and deletes {sorted(dels)} ((CRC-32, first ID, first location))")


def reconfig_requests(cfg: dict) -> list:
    """The reconfigurations as Rescale and Rebuild requests, in trigger order. Plan files are read now, so a
    missing or malformed one stops the run before the deployment. Their paths, and a rebuild's, are
    absolute by now (experiment_config.load)."""
    out = []
    for rc in sorted(cfg.get("Reconfigurations", []), key=lambda r: r["TriggerTimeSeconds"]):
        kinds = [k for k in ("DataNodes", "Plan", "Migrate", "Rebuild", "Update") if k in rc]
        if len(kinds) != 1:
            sys.exit(f"Reconfigurations: {rc}: give DataNodes, Plan, Migrate, Rebuild or Update, one of them")
        if "Update" in rc:
            out.append(update_request(cfg, rc))
            continue
        if "Rebuild" in rc:
            rb = rc["Rebuild"]
            if not rb.get("Index") or not rb.get("Partitions"):
                sys.exit(f"Reconfigurations: {rc}: a rebuild needs Index and Partitions")
            src = {k: rb[key] for k, key in (("index_dir", "Index"), ("parts_dir", "Partitions"))}
            req = {"source": {"kind": "dir", **src}, "spares": rb.get("Spares", 0),
                   "placement": rb.get("Placement", "affinity"), "seed": rb.get("Seed", 0),
                   "stop_the_world": rb.get("StopTheWorld", False)}
            out.append({"at": rc["TriggerTimeSeconds"], "method": "Rebuild", "request": req, "rebuild": True,
                        "what": f"full rebuild to {src['parts_dir']}" + (" (stop-the-world)" if req["stop_the_world"] else "")})
            continue
        if "DataNodes" in rc:
            out.append({"at": rc["TriggerTimeSeconds"], "request": {"data_nodes": rc["DataNodes"]},
                        "data_nodes": rc["DataNodes"], "what": f"rescale to {rc['DataNodes']} data nodes"})
            continue
        if "Migrate" in rc:
            m = rc["Migrate"]
            if not isinstance(m, dict) or not m.get("From") or not m.get("To"):
                sys.exit(f'Reconfigurations: {rc}: a migration is {{"Migrate": {{"From": NODE, "To": NODE}}}}')
            # The most vectors one fetch of a query brings: the queries' re-rank depth.
            req = {"from": str(m["From"]), "to": str(m["To"]), "request_max": int(cfg.get("Load", {}).get("N", 200))}
            out.append({"at": rc["TriggerTimeSeconds"], "request": {"migrate": req},
                        "migrate": {"From": req["from"], "To": req["to"]},
                        "what": f"task migration {req['from']} -> {req['to']}"})
            continue
        plan, name = rc["Plan"], "inline"
        if isinstance(plan, str):
            name = path = plan
            try:
                with open(path) as f:
                    plan = json.load(f)
            except (OSError, ValueError) as e:
                sys.exit(f"Reconfigurations: plan {path}: {e}")
        if not isinstance(plan, dict) or not plan.get("owners"):
            sys.exit(f'Reconfigurations: plan {name}: want {{"owners": {{"NODE": [partitions], ...}}}}')
        out.append({"at": rc["TriggerTimeSeconds"], "request": {"plan": plan}, "data_nodes": len(plan["owners"]),
                    "plan": name, "what": f"reconfigure to plan {name} ({len(plan['owners'])} data nodes)"})
    check_generations(out)
    return out


def update_request(cfg: dict, rc: dict) -> dict:
    """An update batch (U14) as rtier-updater's flags. Its files must be there now: a missing one
    stops the run before the deployment."""
    up = rc["Update"]
    if "Updates" not in cfg:
        sys.exit(f'Reconfigurations: {rc}: a batch needs "Updates" (room for what it inserts, and the '
                 "controller's AllowUpdates)")
    args, parts = [], []
    for key, flag in (("Inserts", "-inserts"), ("Deletes", "-deletes")):
        if up.get(key):
            if not os.path.isfile(up[key]):
                sys.exit(f"Reconfigurations: {rc}: {key} {up[key]}: no such file")
            args += [flag, os.path.abspath(up[key])]
            parts.append(f"{key.lower()} {os.path.basename(up[key])}")
    for key, flag in (("Split", "-split"), ("Merge", "-merge")):
        if up.get(key):
            args += [flag, ",".join(str(int(x)) for x in up[key])]
            parts.append(f"{key.lower()} lists {up[key]}")
    if not args:
        sys.exit(f"Reconfigurations: {rc}: an update needs Inserts, Deletes, Split or Merge")
    for key, flag in (("SplitLen", "-split-len"), ("MergeLen", "-merge-len"), ("MajorMax", "-major-max")):
        if up.get(key):
            if not (up.get("Inserts") or up.get("Deletes")):
                sys.exit(f"Reconfigurations: {rc}: {key} acts after a batch: give Inserts or Deletes too")
            args += [flag, str(int(up[key]))]
    # updates.json records the files as absolute paths, which scripts/score_answers.py reads to
    # make the ground truth of each data version (a relative one depends on where the run
    # started), and their digests, so that it refuses a file that changed since the run.
    recorded = dict(up)
    for key in ("Inserts", "Deletes"):
        if up.get(key):
            recorded[key], recorded[key + "Digest"] = os.path.abspath(up[key]), file_digest(up[key])
    return {"at": rc["TriggerTimeSeconds"], "update": recorded, "updater_args": args,
            "what": "update batch: " + ", ".join(parts)}


def inserts_of(cfg: dict) -> int:
    """How many vectors the run's batches insert: each Inserts file's header (u32 n, u32 dim)."""
    total = 0
    for rc in cfg.get("Reconfigurations", []):
        path = (rc.get("Update") or {}).get("Inserts")
        if path:
            with open(path, "rb") as f:
                total += struct.unpack("<I", f.read(4))[0]
    return total


class Procs:
    def __init__(self, logdir: str):
        self.logdir = logdir
        self.procs = []

    def start(self, name, cmd, prefix=(), wait_line=None):
        out = open(os.path.join(self.logdir, name + ".log"), "w")
        p = subprocess.Popen(list(prefix) + cmd, stdout=subprocess.PIPE if wait_line else out,
                             stderr=out, text=True)
        self.procs.append((name, p))
        if wait_line:
            line = p.stdout.readline()
            if not line.startswith(wait_line):
                raise RuntimeError(f"{name} did not start: {line!r} (see {out.name})")
            threading.Thread(target=lambda: shutil.copyfileobj(p.stdout, out), daemon=True).start()
            return line.strip()
        return None

    def check(self):
        for name, p in self.procs:
            if p.poll() is not None:
                raise RuntimeError(f"{name} exited with {p.returncode}")

    def stop(self):
        for name, p in reversed(self.procs):
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for name, p in self.procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


ROOT_USER = os.geteuid() == 0


def cpu_list(cpus: list) -> str:
    """CPUs as ranges, the way taskset and systemd's AllowedCPUs take them: "0-3,192-195"."""
    out, i = [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def core_of(cpu: int) -> int:
    """The lowest CPU on the same physical core (hyperthread siblings share one)."""
    try:
        sib = open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read().strip()
    except OSError:
        return cpu
    return min(int(part.split("-")[0]) for part in sib.split(","))


def cpu_groups(cfg: dict, nodes: int) -> tuple:
    """The CPUs of each node (cpus_per_node of them, from the first_cpu-th on) and the ones left for
    the controller and the load generator. Counted among the CPUs this process may use
    (sched_getaffinity), not by CPU number -- a machine can have CPUs offline in the middle --
    and whole cores at a time: siblings are numbered next to each other on some machines
    (0-1, 2-3, ...) and a socket apart on others (0 and 192), and two nodes on the two threads of
    one core would share it. With hyperthreads, an even cpus_per_node gives every node whole
    cores."""
    res = cfg.get("NodeResources") or {}
    avail = sorted(os.sched_getaffinity(0), key=lambda c: (core_of(c), c))
    c, first = res.get("CPUsPerNode", 0), res.get("FirstCPU", 0)
    if not c:
        return [[] for _ in range(nodes)], []
    if first + nodes * c > len(avail):
        raise RuntimeError(f"{nodes} nodes x {c} CPUs from the {first}-th do not fit in the "
                           f"{len(avail)} CPUs available ({cpu_list(avail)})")
    groups = [sorted(avail[first + k * c:first + (k + 1) * c]) for k in range(nodes)]
    return groups, sorted(avail[first + nodes * c:])


def user_scopes() -> bool:
    """Whether this user's systemd instance makes scopes (systemd-run --user): without root, the
    cgroups available -- systemd delegates cpu, memory and pids to users, not cpuset or io."""
    if not shutil.which("systemd-run"):
        return False
    r = subprocess.run(["systemd-run", "--user", "--quiet", "--scope", "--collect", "true"],
                       capture_output=True)
    return r.returncode == 0


def isolation(cfg: dict, cpus: list, work: str, scopes: bool) -> list:
    """The prefix that gives a node (or its agent) its own share of the machine.

    On one machine every node reads the same SSD and runs on the same cores, so adding a node
    adds no capacity: the cluster stops at what the disk serves (the two-phase RERANK reads
    ~150 pages per query). NodeResources emulates a node per machine instead -- each node, with
    its agent, gets its own CPUs and its own read IOPS on the disk of WorkDir, so the total stays
    below what the disk serves:

      "NodeResources": {"CPUsPerNode": 4, "IOReadIOPSMax": 40000, "MemoryMax": "2G"}

    As root these are cgroup limits (systemd scopes: cpuset, io, memory). Without root -- a
    shared server -- the CPUs are pinned with taskset, MemoryMax is a limit of the user's own
    scope (systemd-run --user), and the read IOPS come from the data node itself:
    ReadIOPSPerNode (rtier_node --read-iops, fusion/read_budget.h; it works as root too).
    IOReadIOPSMax then fails, since the io controller is not delegated to users. Pinning does
    not keep other users' processes off a node's CPUs: cgroups.jsonl records how busy they were.

    Node i gets the i-th group of cpu_groups; the controller and the load generator get the
    CPUs after the last node's (see rest_cpus)."""
    res = cfg.get("NodeResources")
    if not res:
        return []
    if ROOT_USER:
        if not shutil.which("systemd-run"):
            raise RuntimeError("NodeResources needs systemd-run (cgroup v2 cpuset and io controllers)")
        props = ["-p", f"AllowedCPUs={cpu_list(cpus)}"] if cpus else []
        for key in ("IOReadIOPSMax", "IOReadBandwidthMax"):
            if res.get(key):
                dev = subprocess.run(["df", "--output=source", work], capture_output=True, text=True,
                                     check=True).stdout.split()[-1]
                props += ["-p", f"{key}={dev} {res[key]}"]
        if res.get("MemoryMax"):
            props += ["-p", f"MemoryMax={res['MemoryMax']}"]
        return ["systemd-run", "--quiet", "--scope", "--collect"] + props
    for key in ("IOReadIOPSMax", "IOReadBandwidthMax"):
        if res.get(key):
            raise RuntimeError(f"NodeResources.{key} needs root (the cgroup io controller is not delegated to "
                               "users); use ReadIOPSPerNode, the data node's own read budget")
    prefix = []
    if scopes:
        prefix = ["systemd-run", "--user", "--quiet", "--scope", "--collect"]
        if res.get("MemoryMax"):
            prefix += ["-p", f"MemoryMax={res['MemoryMax']}"]
    elif res.get("MemoryMax"):
        raise RuntimeError('NodeResources.MemoryMax without root needs systemd-run --user (a user systemd '
                           'instance), which does not work here')
    if cpus:
        prefix += ["taskset", "-c", cpu_list(cpus)]
    return prefix


def gpu_table(prefix=()) -> list:
    """The machine's GPUs as nvidia-smi lists them, [] without one (prefix: run it elsewhere, ssh)."""
    try:
        out = subprocess.run(list(prefix) + ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name,utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    keys = ("index", "uuid", "bus", "name", "util", "mem")
    return [dict(zip(keys, (x.strip() for x in l.split(",")))) for l in out.splitlines() if l.count(",") == 5]


def gpu_matches(g, row: dict) -> bool:
    """A GPUs entry names a GPU by nvidia-smi index, UUID ("GPU-...") or PCI bus id ("06:00.0").
    Indices are not stable: on the lab server they changed between two days, with the hardware."""
    g = str(g).lower()
    return g in (row["index"], row["uuid"].lower()) or (":" in g and row["bus"].lower().endswith(g))


def data_disk(path: str) -> str:
    """MAJ:MIN of the disk that holds path, as the cgroup io.stat names it (a partition's
    I/O is accounted to its disk)."""
    dev = os.stat(path).st_dev
    mm = f"{os.major(dev)}:{os.minor(dev)}"
    if os.path.exists(f"/sys/dev/block/{mm}/partition"):
        mm = open(f"/sys/dev/block/{mm}/../dev").read().strip()
    return mm


class CgroupSampler:
    """With NodeResources, samples every node and every agent ("n1", "n1-agent", ...) once a
    second into cgroups.jsonl, stamped with time.monotonic() (clock.json has the load's start
    on that clock): CPU time, I/O on the data disk, memory (anon, file, dirty and writeback page
    cache) and pressure stall times from the process's own cgroup (its systemd scope). A user
    scope (no root) has no io.stat -- the io controller is not delegated -- so its I/O comes
    from /proc/<pid>/io ("io_from": "proc": bytes on every device, no I/O counts), and a process
    without a scope of its own is sampled from /proc alone (CPU time, RSS, I/O bytes).

    One "host" record per sample has the data disk's counters (/proc/diskstats: everyone's I/O,
    other users' included), how busy each node's CPUs were (/proc/stat: its processes and anyone
    else's; compare with the node's and its agent's cpu_usec), the load average and, with GPUs,
    each of those GPUs' utilization and memory in use (nvidia-smi: other users' jobs on them
    too): on a shared machine, what tells a quiet run from a disturbed one. Counters are
    cumulative; take differences between samples."""

    def __init__(self, path: str, disk: str, groups: dict, gpus=()):
        self.out = open(path, "w")
        self.disk = disk
        self.groups = {name: set(cpus) for name, cpus in groups.items() if cpus}
        self.gpus = {str(g) for g in gpus}
        self.tick = os.sysconf("SC_CLK_TCK")
        self.nodes = []  # (name, pid, scoped)
        self.stop_ = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def add(self, name: str, pid: int, scoped: bool) -> None:
        # A scoped process's cgroup is looked up at every sample: right after Popen, systemd-run
        # may not have moved it into its scope yet (it would read as run_local's own cgroup).
        self.nodes.append((name, pid, scoped))

    @staticmethod
    def cgroup(pid: int):
        try:
            for line in open(f"/proc/{pid}/cgroup"):
                if line.startswith("0::"):
                    return "/sys/fs/cgroup" + line[3:].strip()
        except OSError:
            pass
        return None

    @staticmethod
    def keyed(path: str) -> dict:
        try:
            fields = [l.split() for l in open(path)]
        except OSError:
            return {}
        return {f[0]: int(f[1]) for f in fields if len(f) == 2 and f[1].isdigit()}

    @staticmethod
    def proc_io(pid: int) -> dict:
        io = {}
        try:
            for l in open(f"/proc/{pid}/io"):
                k, v = l.split(":")
                io[k] = int(v)
        except (OSError, ValueError):
            pass
        return {"rbytes": io.get("read_bytes", 0), "wbytes": io.get("write_bytes", 0)}

    def sample(self, name: str, pid: int, cg) -> dict:
        r = {"t": round(time.monotonic(), 3), "node": name}
        if cg is None:  # no scope of its own: /proc only
            try:
                f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
                r["cpu_usec"] = (int(f[11]) + int(f[12])) * 1_000_000 // self.tick  # utime + stime
                rss = [l for l in open(f"/proc/{pid}/status") if l.startswith("VmRSS:")]
                r["mem"] = {"rss": int(rss[0].split()[1]) * 1024 if rss else 0}
            except (OSError, IndexError, ValueError):
                return None
            r["io"], r["io_from"] = self.proc_io(pid), "proc"
            return r
        r["cpu_usec"] = self.keyed(f"{cg}/cpu.stat").get("usage_usec", 0)
        io = None
        try:
            for l in open(f"{cg}/io.stat"):
                f = l.split()
                if f and f[0] == self.disk:
                    io = {k: int(v) for k, v in (x.split("=") for x in f[1:])}
        except OSError:
            pass
        if io is None and not os.path.exists(f"{cg}/io.stat"):
            r["io"], r["io_from"] = self.proc_io(pid), "proc"
        else:
            r["io"] = {k: (io or {}).get(k, 0) for k in ("rbytes", "wbytes", "rios", "wios")}
            r["io_from"] = "cgroup"
        mem = self.keyed(f"{cg}/memory.stat")
        r["mem"] = {k: mem.get(k, 0) for k in ("anon", "file", "file_dirty", "file_writeback")}
        psi = {}
        for res in ("cpu", "io", "memory"):
            try:
                for l in open(f"{cg}/{res}.pressure"):
                    kind, *kv = l.split()
                    psi[f"{res}_{kind}_us"] = int(dict(x.split("=") for x in kv)["total"])
            except (OSError, KeyError):
                pass
        r["psi"] = psi
        return r

    def host(self) -> dict:
        r = {"t": round(time.monotonic(), 3), "node": "host", "load1": os.getloadavg()[0]}
        try:
            for l in open("/proc/diskstats"):
                f = l.split()
                if f"{f[0]}:{f[1]}" == self.disk:
                    r["disk"] = {"rios": int(f[3]), "rbytes": int(f[5]) * 512, "wios": int(f[7]),
                                 "wbytes": int(f[9]) * 512, "busy_ms": int(f[12])}
        except (OSError, IndexError, ValueError):
            pass
        busy = {}
        try:
            for l in open("/proc/stat"):
                f = l.split()
                if not f[0].startswith("cpu") or f[0] == "cpu":
                    continue
                cpu = int(f[0][3:])
                # user nice system idle iowait irq softirq steal: everything but idle and iowait
                b = sum(int(x) for x in f[1:4]) + sum(int(x) for x in f[6:9])
                for name, cpus in self.groups.items():
                    if cpu in cpus:
                        busy[name] = busy.get(name, 0) + b
        except (OSError, ValueError):
            pass
        r["cpus_busy_usec"] = {name: b * 1_000_000 // self.tick for name, b in busy.items()}
        if self.gpus:
            r["gpus"] = self.gpu_sample()
        return r

    def gpu_sample(self) -> dict:
        r = {}
        for row in gpu_table():
            for g in self.gpus:
                if gpu_matches(g, row):
                    try:
                        r[g] = {"util": int(row["util"]), "mem_mib": int(row["mem"])}
                    except ValueError:  # "[N/A]"
                        pass
        return r

    def loop(self) -> None:
        while not self.stop_.wait(1.0 - time.monotonic() % 1.0):
            mine = self.cgroup(os.getpid())
            for name, pid, scoped in self.nodes:
                cg = self.cgroup(pid) if scoped else None
                if scoped and (not cg or cg == mine):
                    continue
                s = self.sample(name, pid, cg)
                if s:
                    self.out.write(json.dumps(s) + "\n")
            self.out.write(json.dumps(self.host()) + "\n")
            self.out.flush()

    def start(self) -> None:
        if self.nodes:
            self.thread.start()

    def stop(self) -> None:
        self.stop_.set()
        if self.thread.is_alive():
            self.thread.join()
        self.out.close()


def rest_cpus(cfg: dict, nodes: int) -> list:
    """The prefix that keeps the controller and the load generator off the nodes' CPUs."""
    rest = cpu_groups(cfg, nodes)[1]
    if not rest:
        return []
    if ROOT_USER:
        return ["systemd-run", "--quiet", "--scope", "--collect", "-p", f"AllowedCPUs={cpu_list(rest)}"]
    return ["taskset", "-c", cpu_list(rest)]


def stage_record(path: str):
    """The parameters a stage's output was made with (None if it has no record)."""
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_index(cfg: dict, index: str, ebin: str) -> None:
    """Stage 1: the index (fusion_build), with the flags of BuildArgs. An index that exists is used
    if it was built with the same flags (rtier-build.json records them); with others the run stops
    rather than rebuild it, which takes hours on a large dataset. An index built before the records
    has none and is used as it is."""
    want = {"vectors": os.path.abspath(cfg["Base"]), "args": [str(a) for a in cfg.get("BuildArgs", [])]}
    rec_path = os.path.join(index, "rtier-build.json")
    if os.path.exists(os.path.join(index, "meta.txt")):
        rec = stage_record(rec_path)
        if rec is None:
            log(f"index {index}: no build record (built before run_local kept them): used as it is")
        elif rec != want:
            sys.exit(f"index {index} was built with {rec}, the configuration asks for {want}: remove it or "
                     "set IndexDir to another directory")
        return
    run([f"{ebin}/fusion_build", "--base", cfg["Base"], "--out", index] + want["args"])
    json.dump(want, open(rec_path, "w"), indent=2)


GENERATORS = {"range": "make_range_assignment.py", "spatial": "make_spatial_assignment.py",
              "gp": "make_gp_assignment.py"}


def make_assignment(cfg: dict, index: str, work: str) -> str:
    """Stage 2a: the list -> partition assignment (U2). Assignment names a file; Partition makes one
    with a generator ("Generator": "gp", the decided one; "spatial" or "range", placeholders) and
    "Partitions" partitions, again when its parameters or the index change."""
    p = cfg.get("Partition") or {}
    gen = p.get("Generator", "file")
    if gen == "file":
        if not cfg.get("Assignment"):
            sys.exit('no assignment: give "Assignment" (a file) or "Partition" (a generator)')
        return cfg["Assignment"]
    if gen not in GENERATORS:
        sys.exit(f"Partition.Generator {gen!r}: want file, " + ", ".join(GENERATORS))
    n = p.get("Partitions")
    if not n:
        sys.exit(f"Partition: generator {gen} needs Partitions")
    cmd = [sys.executable, os.path.join(ROOT, "scripts/testing", GENERATORS[gen]), index, str(n)]
    extra = []
    if gen == "gp":
        if not p.get("KaMinPar"):
            sys.exit("Partition.KaMinPar: the gp_kaminpar binary (scripts/testing/gp) is needed")
        # The decided GP (U2): the heads, over the navigation graph, unit weights.
        extra = ["--points", p.get("Points", "heads"), "--graph-source", p.get("GraphSource", "index"),
                 "--weights", p.get("Weights", "unit"), "--kaminpar", p["KaMinPar"],
                 "--threads", str(p.get("Threads", os.cpu_count()))]
    out = os.path.join(work, f"assign-{gen}-{n}.bin")
    want = {"generator": gen, "partitions": n, "args": extra,
            "index_meta": file_digest(os.path.join(index, "meta.txt"))}
    if os.path.exists(out) and stage_record(out + ".json") == want:
        return out
    run(cmd + [out] + extra)
    json.dump(want, open(out + ".json", "w"), indent=2)
    return out


def build_max_n(cfg: dict):
    """fusion_build's --max-n among BuildArgs (None: every vector of the base file)."""
    args = [str(a) for a in cfg.get("BuildArgs", [])]
    return int(args[args.index("--max-n") + 1]) if "--max-n" in args[:-1] else None


def ground_truth(cfg: dict, gt: str, ebin: str) -> None:
    """Stage 1b: the ground truth (fusion_gt), of every stride-th query ("GroundTruthStride"):
    a query file longer than a run, which repeats no query, has some all through it, for a
    fraction of the cost. Made if missing; one that exists is used unless its record (next to
    it) says it was made of other vectors, queries or stride -- then the run stops rather than
    compute it again, which takes hours at scale. Ground truth from elsewhere has no record."""
    want = {"vectors": os.path.abspath(cfg["Base"]), "queries": os.path.abspath(cfg["Queries"]),
            "max_n": build_max_n(cfg), "stride": int(cfg.get("GroundTruthStride", 1))}
    rec_path = gt + ".rtier.json"
    if os.path.exists(gt):
        have = stage_record(rec_path)
        if have is not None and have != want:
            diff = [k for k in want if have.get(k) != want[k]]
            sys.exit(f"ground truth {gt} was made with " + ", ".join(f"{k} {have.get(k)}" for k in diff) +
                     ", this run needs " + ", ".join(f"{k} {want[k]}" for k in diff) +
                     ": name another file (GroundTruth) or remove it")
        return
    run([f"{ebin}/fusion_gt", "--base", cfg["Base"], "--queries", cfg["Queries"], "--out", gt, "--k", "100",
         "--stride", str(want["stride"])] + (["--max-n", str(want["max_n"])] if want["max_n"] else []))
    json.dump(want, open(rec_path, "w"), indent=2)


def segment(index: str, assignment: str, parts: str, ebin: str) -> None:
    """Stage 2b: the partitions (rtier_segment), made again whenever the index or the
    assignment differs from the ones they were made of (rtier-partition.json records them)."""
    want = {"index": os.path.abspath(index), "index_meta": file_digest(os.path.join(index, "meta.txt")),
            "assignment": file_digest(assignment)}
    rec_path = os.path.join(parts, "rtier-partition.json")
    if os.path.exists(os.path.join(parts, "manifest.txt")) and stage_record(rec_path) == want:
        return
    if os.path.exists(parts):
        log(f"partitions {parts}: made of another index or assignment, made again")
        shutil.rmtree(parts)
    run([f"{ebin}/rtier_segment", "--index", index, "--assign", assignment, "--out", parts])
    json.dump(want, open(rec_path, "w"), indent=2)


def page_map(index: str, parts: str, ebin: str) -> None:
    """Stage 2c, the Remote baseline's with a tier of several nodes: the partition of every page of
    the page file (page_part.bin, rtier_segment --page-map), which places the tier -- each node a
    range of partitions, as data nodes at deployment (fusion/raw_remote.h) -- and by which its data
    nodes route. Made if the partition directory has none: segment() removes the whole directory
    when it makes the partitions again, so the file never outlives the partitions it was made of.
    Not part of the partitions' stage record nor of a warmup snapshot's key: no other run reads
    it."""
    if os.path.exists(os.path.join(parts, "page_part.bin")):
        return
    log(f"partitions {parts}: no page_part.bin, which the remote raw-vector tier is placed by: made")
    run([f"{ebin}/rtier_segment", "--index", index, "--out", parts, "--page-map"])


# The engine's binaries a run uses (its build directory holds CMake's files and the tests too).
ENGINE_BINS = ("rtier_node", "rtier_segment", "fusion_build", "fusion_gt", "rtier_rawstore")


def engine_sources(ebin: str):
    """The sources ENGINE_BINS are built from: every engine source but the other tools', and the
    CUDA backend only in a build that compiles it."""
    cuda = os.path.exists(os.path.join(ebin, "CMakeFiles", "fusion.dir", "src", "gpu_filter.cu.o"))
    engine = os.path.join(ROOT, "engine")
    for top in ("include", "src", "node"):
        for d, _, files in os.walk(os.path.join(engine, top)):
            for f in files:
                if f.endswith((".h", ".cpp")) or (cuda and f.endswith((".cuh", ".cu"))):
                    yield os.path.join(d, f)
    for f in ("cli.h",) + tuple(b + ".cpp" for b in ENGINE_BINS):
        yield os.path.join(engine, "tools", f)


def check_fresh(ebin: str, gbin: str) -> None:
    """Refuses to run binaries older than their sources: `go test` (and so `make test` before it
    built bin/ too) compiles the code under test without touching bin/, an engine edit is not in
    rtier_node until the engine is built again, and an experiment on a stale binary measures code
    that is no longer there. The engine's build relinks only the binaries an edit concerns, so an
    engine source is compared with the newest of them: newer than all of them, it is not built."""
    mtime = lambda p: os.path.getmtime(p) if os.path.isfile(p) else 0
    built = min((mtime(os.path.join(gbin, f)) for f in os.listdir(gbin)), default=0) \
        if os.path.isdir(gbin) else 0
    for top in ("cmd", "internal"):
        for d, _, files in os.walk(os.path.join(ROOT, top)):
            for f in files:
                if f.endswith(".go") and not f.endswith("_test.go") and mtime(os.path.join(d, f)) > built:
                    sys.exit(f"{os.path.join(d, f)} is newer than the binaries in {gbin}: run `make` first")
    built = max(mtime(os.path.join(ebin, b)) for b in ENGINE_BINS)
    if not built:
        sys.exit(f"no engine binaries in {ebin}: run `make` first")
    for path in engine_sources(ebin):
        if mtime(path) > built:
            sys.exit(f"{path} is newer than the engine's binaries in {ebin}: run `make` first")


def revision(out_dir: str) -> None:
    """The code a run measured: the commit, and the changes on top of it (revision.diff, without
    docs/), so that a result can be traced back to its code."""
    def git(*args):
        r = subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None
    head = git("rev-parse", "HEAD")
    if head is None:
        open(os.path.join(out_dir, "revision.txt"), "w").write(f"{ROOT}: not a git checkout\n")
        return
    # config.yaml is rewritten by every run, which keeps its own copy.
    spec = ["--", ".", ":(exclude)docs", ":(exclude)config.yaml"]
    diff = git("diff", "HEAD", *spec) or ""
    open(os.path.join(out_dir, "revision.txt"), "w").write(
        f"commit {head.strip()}\n" + (git("status", "--short", *spec) or "") +
        ("" if diff else "no changes to the commit outside docs/ and config.yaml\n"))
    if diff:
        open(os.path.join(out_dir, "revision.diff"), "w").write(diff)


def node_args_of(cfg: dict, index: str, parts: str, reconfigs: list, out_dir: str) -> list:
    """rtier_node's flags beyond the ones every node has: NodeArgs, the read budget, the fetch
    cache's bound, the read cache's size, room for updates, the PQ budget."""
    res = cfg.get("NodeResources") or {}
    args = cfg.get("NodeArgs", []) + (["--read-iops", str(res["ReadIOPSPerNode"])]
                                      if res.get("ReadIOPSPerNode") else [])
    share = cfg.get("FetchCacheShare")
    if share is not None:
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share <= 1:
            sys.exit(f"FetchCacheShare is {share!r}: a share of each data node's memory, in (0, 1]")
        args += ["--fetch-cache-share", repr(float(share))]
    share = cfg.get("RawCacheShare")
    if share is not None:
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 <= share < 1:
            sys.exit(f"RawCacheShare is {share!r}: a share of each data node's memory, in [0, 1)")
        args += ["--raw-cache-share", repr(float(share))]
    args += update_args(cfg, index, parts)
    args += candidate_args(cfg, parts, args, reconfigs, out_dir)
    return args + pq_args(cfg, index, parts, args, reconfigs, out_dir)


def node_gpus(cfg: dict, nodes: int, table_of) -> dict:
    """Node number -> the GPU it alone sees, named to CUDA by UUID (CUDA does not take bus ids, and
    an index can name another card after a hardware change): node i gets the i-th of GPUs, in
    turns when there are fewer. table_of(i) is nvidia-smi's list on node i's machine; without
    one, the entry as given. The log records which card each got."""
    if cfg.get("Backend") != "gpu":
        return {}
    gpus = [str(g) for g in cfg.get("GPUs", [])]
    if not gpus:
        log("GPUs: none given: every data node uses the first one")
        return {}
    visible = {}
    for i in range(1, nodes + 1):
        g, table = gpus[(i - 1) % len(gpus)], table_of(i)
        row = next((r for r in table if gpu_matches(g, r)), None)
        if table and row is None:
            raise RuntimeError(f'GPUs entry {g} is none of the GPUs nvidia-smi lists for n{i}: '
                               + "; ".join(f"{r['index']} {r['name']} {r['bus']} {r['uuid']}" for r in table))
        visible[i] = row["uuid"] if row else g
        log(f"GPU of n{i}: {g}" + (f" = {row['name']}, {row['bus']}, {row['uuid']}" if row else ""))
    return visible


def gpu_env(visible: dict, i: int) -> list:
    """The prefix that shows node i its GPU only (without nvidia-smi, the GPUs entry as
    given, in PCI bus order: CUDA's default order puts the fastest first)."""
    return ["env", "CUDA_DEVICE_ORDER=PCI_BUS_ID", f"CUDA_VISIBLE_DEVICES={visible[i]}"] if i in visible else []


# ------------------------------------------------------------------- warmup snapshots

SNAPSHOT_FILES = ("raw.pages", "raw.pages.present")  # a node's raw vectors and their presence bits
# A node's PQ codes (rtier_node --pq-file), read where they are: not in an older snapshot, whose
# nodes then read their codes from the index.
SNAPSHOT_PQ = "pq.codes"


class Local:
    """This machine, as run_cluster.py's Host is another: where shell scripts run."""
    dest = "this machine"

    def run(self, script: str, what: str, input=None, timeout=60) -> str:
        r = subprocess.run(["sh", "-c", script], input=input, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"{what} failed ({r.returncode}): {r.stderr.strip()[-2000:]}")
        return r.stdout


def snapshot_key(cfg: dict, index: str, parts: str) -> dict:
    """What an initial node's raw vectors after its bootstrap are made of, by content alone, so
    that a snapshot fits wherever the same files are -- made on one machine, it serves the runs of
    another: the index's meta.txt; the partitions' manifest, list -> partition map and segments,
    each segment by its size and the CRC-32 it ends with (a segment names every posting's vector
    and that vector's place in the page file, so another build's layout changes it); and the
    nodes' share -- the placement policy's split over the initial nodes, node i being the i-th to
    register (the runners start them one after another). No path and no modification time, and
    nothing read but small files and each segment's last bytes: the machine that runs an
    experiment needs neither the page file nor the layout map. The files must be the same build,
    copied: the same data built twice is not the same index byte for byte (the graph is built by
    parallel inserts). After the deployment the run checks that every node started on the snapshot
    got the partitions it was made for."""
    man = read_kv(os.path.join(parts, "manifest.txt"))
    segs = hashlib.sha256()
    for p in range(int(man["num_partitions"])):
        with open(os.path.join(parts, f"part-{p:05d}.seg"), "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(size - 4, 0))
            segs.update(f"{p} {size} {f.read(4).hex()}\n".encode())
    return {"format": 2, "meta": file_digest(os.path.join(index, "meta.txt")),
            "manifest": file_digest(os.path.join(parts, "manifest.txt")),
            "list_part": file_digest(os.path.join(parts, "list_part.bin")), "segments": segs.hexdigest(),
            "placement": cfg.get("Placement") or "default", "initial_nodes": int(cfg.get("InitialNodes", 1))}


def snapshot_path(cfg: dict, key: dict) -> str:
    """The snapshot of key: under SnapshotDir (WorkDir/snapshots), named by the initial nodes and a
    digest of key -- the same name on every machine -- on each machine that runs one of its
    nodes."""
    root = cfg.get("SnapshotDir") or os.path.join(paths_of(cfg)[0], "snapshots")
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    return os.path.join(os.path.abspath(root), f"{key['initial_nodes']}n-{digest}")


def by_machine(host_of: dict) -> dict:
    """Machine -> its node numbers, of node number -> machine."""
    out = {}
    for i, h in sorted(host_of.items()):
        out.setdefault(h, []).append(i)
    return out


def find_snapshot(snap: str, key: dict, host_of: dict, raw: bool = True) -> tuple:
    """The nodes (of host_of: node number -> machine) that can start on the snapshot at snap --
    their machine has its manifest, made of key, and their raw files (unless not raw) --, those of
    them whose PQ codes are there too, the manifest, and the machines that have that manifest."""
    found, with_pq, manifest, matched = [], [], None, set()
    for h, nodes in by_machine(host_of).items():
        q = shlex.quote
        out = h.run(f"cat {q(os.path.join(snap, 'snapshot.json'))} 2>/dev/null; echo; " +
                    "".join(f"[ -f {q(os.path.join(snap, f'n{i}', f))} ] || echo missing=n{i}; "
                            for i in nodes for f in (SNAPSHOT_FILES if raw else ())) +
                    "; ".join(f"[ -f {q(os.path.join(snap, f'n{i}', SNAPSHOT_PQ))} ] || echo nopq=n{i}"
                              for i in nodes) + "; true",
                    f"{h.dest}: looking for the snapshot")
        first, _, rest = out.partition("\n")
        try:
            m = json.loads(first)
        except ValueError:
            continue
        missing = {line.split("=", 1)[1] for line in rest.splitlines() if line.startswith("missing=")}
        nopq = {line.split("=", 1)[1] for line in rest.splitlines() if line.startswith("nopq=")}
        if m.get("key") == key:
            manifest = m
            matched.add(h)
            here = [i for i in nodes if f"n{i}" not in missing and f"n{i}" in m.get("nodes", {})]
            found += here
            with_pq += [i for i in here if f"n{i}" not in nopq]
    return found, with_pq, manifest, matched


def snapshot_mismatch(h, snap: str, key: dict) -> str:
    """Why no snapshot in the snapshot directory of machine h fits key: what differs in the
    closest."""
    parent = shlex.quote(os.path.dirname(snap))
    out = h.run(f"for f in {parent}/*/snapshot.json; do [ -f \"$f\" ] && printf '%s\\t' \"$f\" && "
                "tr -d '\\n' < \"$f\" && echo; done; true", f"{h.dest}: listing the snapshots")
    best = None
    for line in out.splitlines():
        path, _, text = line.partition("\t")
        try:
            other = json.loads(text).get("key", {})
        except ValueError:
            continue
        diff = sorted(k for k in key if other.get(k) != key[k])
        if best is None or len(diff) < len(best[1]):
            best = (os.path.dirname(path), diff)
    if best is None:
        return f"there is none in {os.path.dirname(snap)}"
    return f"the closest, {best[0]}, was made of another " + ", ".join(best[1])


def restore_snapshot(snap: str, nodes: list, host_of: dict, work: str) -> None:
    """Copies the raw files of the snapshot's nodes into their directories (WORK_DIR/n<i>), for
    rtier_node --raw-reuse: copies, as a run changes them (fetches, drains, inserts); a node's PQ
    codes it only reads, at its start, so it reads them in the snapshot (--pq-file). cp
    --reflink=auto shares the blocks where the file system can (XFS, btrfs), and elsewhere copies
    the sparse file whole -- through the page cache, so the copies are synced and dropped from
    it: every restored node starts with its vectors on the disk alone, nothing to write back and
    nothing cached, whatever the file system did."""
    def one(i):
        q, d = shlex.quote, os.path.join(work, f"n{i}")
        dst = [q(os.path.join(d, f)) for f in SNAPSHOT_FILES]
        host_of[i].run(f"set -e; mkdir -p {q(d)}; " + "; ".join(
            f"cp --reflink=auto --sparse=always {q(os.path.join(snap, f'n{i}', f))} {t}"
            for f, t in zip(SNAPSHOT_FILES, dst)) + "; sync " + " ".join(dst) + "; " +
            "; ".join(f"dd if={t} iflag=nocache count=0 status=none" for t in dst),
            f"n{i}: restoring the snapshot", timeout=24 * 3600)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(nodes))) as ex:
        list(ex.map(one, nodes))


def take_snapshot(cfg: dict, st: dict, addrs: dict, host_of: dict, work: str, snap: str, key: dict,
                  procs, out_dir: str) -> None:
    """The warmup run, once the initial deployment is ready (st: its status): each node saves the
    presence bits of its raw vectors (rtier-client save-raw) and its PQ codes (save-pq, into its
    directory on its machine), everything stops, and each node's raw file, bits and codes are
    moved into the snapshot on its machine, synced, with the manifest written there last: it
    marks a complete snapshot. addrs: node number -> data node address."""
    gbin = paths_of(cfg)[2]
    ids = {n["name"]: n["id"] for n in st.get("nodes") or []}
    owners = st["table"]["placement"]["owners"]
    # Where it was made is a record, not part of the key: the snapshot fits wherever its key does.
    manifest = {"key": key, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "made_on": socket.gethostname(),
                "index": os.path.abspath(cfg.get("IndexDir") or os.path.join(paths_of(cfg)[0], "index")),
                "results": os.path.abspath(out_dir), "nodes": {}}
    for i, addr in sorted(addrs.items()):
        r = subprocess.run([f"{gbin}/rtier-client", "save-raw", "-node", addr], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"n{i}: save-raw failed: {r.stderr.strip()}")
        pq = subprocess.run([f"{gbin}/rtier-client", "save-pq", "-node", addr, "-file",
                             os.path.join(work, f"n{i}", SNAPSHOT_PQ)], capture_output=True, text=True)
        if pq.returncode != 0:
            raise RuntimeError(f"n{i}: save-pq failed: {pq.stderr.strip()}")
        manifest["nodes"][f"n{i}"] = {"partitions": [p for p, o in enumerate(owners) if o == ids.get(f"n{i}")],
                                      "vectors": json.loads(r.stdout)["present"],
                                      "pq_codes": json.loads(pq.stdout)["codes"]}
    procs.stop()  # nothing runs while the files are moved
    started = time.monotonic()
    q = shlex.quote
    path = os.path.join(snap, "snapshot.json")

    def save(h, nodes):
        # The old manifest goes first: until the new one is there, the directory is no snapshot.
        script = [f"set -e; rm -f {q(path)}"]
        for i in nodes:
            d, src = os.path.join(snap, f"n{i}"), os.path.join(work, f"n{i}")
            script.append(f"rm -rf {q(d)}; mkdir -p {q(d)}")
            # Moved, not copied: the run is over and needs its own files no more, and where the
            # file system has no reflinks (ext4) a copy takes the snapshot's size a second time. On
            # one file system it is a rename; across two, mv copies (holes kept) and deletes.
            files = SNAPSHOT_FILES + (SNAPSHOT_PQ,)
            script += [f"mv {q(os.path.join(src, f))} {q(os.path.join(d, f))}" for f in files]
            script.append("sync " + " ".join(q(os.path.join(d, f)) for f in files) + f" {q(d)}")
            script.append(f"echo n{i}=$(du -s -B1 {q(d)} | cut -f1)")
        out = h.run("; ".join(script), f"{h.dest}: saving the snapshot", timeout=24 * 3600)
        return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)

    def write_manifest(h):
        # Once every machine's copy is complete; a temporary file of the machine's own, renamed
        # at once, so that machines sharing the directory do not trip over each other.
        h.run(f"set -e; t=$(mktemp {q(path)}.XXXXXX); cat > \"$t\"; sync \"$t\"; mv \"$t\" {q(path)}",
              f"{h.dest}: writing the snapshot's manifest", input=json.dumps(manifest) + "\n")

    sizes = {}
    machines = by_machine(host_of)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(machines))) as ex:
        for got in ex.map(lambda hn: save(*hn), machines.items()):
            sizes.update(got)
        for name, n in manifest["nodes"].items():
            n["bytes"] = int(sizes.get(name, 0))  # on disk: the file is sparse
        list(ex.map(write_manifest, machines))
    json.dump(manifest, open(os.path.join(out_dir, "snapshot.json"), "w"), indent=2)
    log(f"snapshot of {len(addrs)} nodes in {snap}, saved in {time.monotonic() - started:.0f} s: " +
        ", ".join(f"{k} {v['vectors']} vectors and {v['pq_codes']} PQ codes ({v['bytes'] / 2**30:.2f} GiB)"
                  for k, v in manifest["nodes"].items()))
    log(f"to start on it elsewhere, give the machine of each initial node n<i>, at this path, {path} and "
        f"{snap}/n<i>/ -- with the same index and partition files (copied, not rebuilt) and the same "
        "SnapshotDir; rsync -aSz keeps raw.pages sparse and its holes off the wire (without -z, rsync "
        "sends them as zeros: as much as the page file)")


def check_restored(st: dict, manifest: dict, restored: list, snap: str) -> None:
    """After the deployment: every node started on the snapshot got the partitions it was made for
    -- else it holds vectors its bootstrap would not have, and the run measures another state."""
    ids = {n["name"]: n["id"] for n in st.get("nodes") or []}
    owners = st["table"]["placement"]["owners"]
    for i in restored:
        got = [p for p, o in enumerate(owners) if o == ids.get(f"n{i}")]
        want = manifest["nodes"][f"n{i}"]["partitions"]
        if got != want:
            raise RuntimeError(f"n{i} owns partitions {got} in this deployment, and the snapshot {snap} was made "
                               f"for {want}: remove it, or run the warmup again")


def start_on_snapshot(snap: str, key: dict, host_of: dict, work: str, required: bool, pq_only: bool = False) -> tuple:
    """Before the nodes start: those of host_of (node number -> machine) that can start on the
    warmup snapshot get its raw files (restore_snapshot); returns them, those of them whose PQ
    codes the snapshot has (snapshot_args), and the manifest. The others bootstrap from the
    index's page file -- unless required ("RequireSnapshot"): then a node that cannot start on the
    snapshot stops the run before anything is copied or started (on a cluster its machine would
    get the whole page file first). With pq_only (the Remote baseline, whose data nodes hold no raw
    vector) a node starts on the snapshot's PQ codes alone: nothing is restored, and its raw files
    need not be there."""
    found, with_pq, manifest, matched = find_snapshot(snap, key, host_of, raw=not pq_only)
    if pq_only:
        found = with_pq
    needed = (SNAPSHOT_PQ,) if pq_only else SNAPSHOT_FILES
    rest = sorted(set(host_of) - set(found))
    if rest:
        why = []
        for h, nodes in by_machine({i: host_of[i] for i in rest}).items():
            names = ", ".join(f"n{i}" for i in nodes)
            why.append(f"{names} on {h.dest}: " + (f"its files are missing under {snap}" if h in matched
                                                   else snapshot_mismatch(h, snap, key)))
        if required:
            sys.exit(f"RequireSnapshot: no warmup snapshot {snap} to start on for " + "; ".join(why) +
                     f". The machine of each initial node n<i> needs {os.path.join(snap, 'snapshot.json')} and "
                     f"{snap}/n<i>/ ({', '.join(needed)}) as the warmup run made them (rsync -aSz keeps "
                     "raw.pages sparse and its holes off the wire), and the same index and partition files")
        log(f"no warmup snapshot of this index, partitions, placement and {key['initial_nodes']} initial nodes "
            "for " + "; ".join(why) + ': bootstrapped from the index (a run with "Type": "warmup" makes one)')
    if pq_only:
        if found:
            log(", ".join(f"n{i}" for i in found) + f": PQ codes from the warmup snapshot {snap}, no raw vector "
                "(the Remote baseline's data nodes hold none)")
        return [], found, manifest
    if found:
        started = time.monotonic()
        restore_snapshot(snap, found, host_of, work)
        nopq = [f"n{i}" for i in found if i not in with_pq]
        log(", ".join(f"n{i}" for i in found) + f": start on the warmup snapshot {snap} (restored in "
            f"{time.monotonic() - started:.0f} s); " +
            (f"PQ codes from the index for {', '.join(nopq)}: the snapshot has none of theirs (made before "
             "PQ codes were saved with it, 2026-11-07)" if nopq else "PQ codes from the snapshot"))
    return found, with_pq, manifest


def snapshot_args(i: int, restored: list, with_pq: list, snap: str) -> list:
    """rtier_node's flags for node i on the warmup snapshot at snap: its raw file restored
    (--raw-reuse), its PQ codes read in the snapshot (--pq-file)."""
    return ((["--raw-reuse"] if i in restored else []) +
            (["--pq-file", os.path.join(snap, f"n{i}", SNAPSHOT_PQ)] if i in with_pq else []))


def connect(api_addr: str, procs, timeout: float = 30) -> Controller:
    deadline = time.monotonic() + timeout
    while True:
        procs.check()
        try:
            return Controller(api_addr, timeout=30)
        except OSError:
            if time.monotonic() > deadline:
                raise RuntimeError(f"the controller's API {api_addr} did not come up (see controller.log)")
            time.sleep(0.2)


def wait_registered(api: Controller, name: str, procs, timeout: float = 120) -> None:
    """Until the controller lists the node: the next one starts only then, so IDs follow the order."""
    deadline = time.monotonic() + timeout
    while not any(n["name"] == name for n in api.call("Status").get("nodes") or []):
        procs.check()
        if time.monotonic() > deadline:
            raise RuntimeError(f"{name} did not register within {timeout:.0f} s (see agent-{name}.log)")
        time.sleep(0.2)


def system_values(cfg: dict, ctl_addr: str, api_addr: str, index: str, parts: str, work: str,
                  out_dir: str) -> dict:
    """config.yaml's keys a run sets itself, wherever its nodes run: the controller's addresses,
    the index and partitions the stages made, where the metrics and the nodes' diagnostics go,
    and how often the agents report (every second unless the experiment says)."""
    out_dir = os.path.abspath(out_dir)
    return {
        "ControllerAddr": ctl_addr, "APIAddr": api_addr,
        "IndexDir": index, "PartitionsDir": parts,
        "AllowUpdates": "Updates" in cfg,
        "MetricsPath": os.path.join(out_dir, "metrics.jsonl"),
        # The nodes' stats logs arrive here through their agents, stamped on arrival.
        "StatsDir": out_dir,
        "ControllerWorkDir": os.path.join(work, "controller"),
        "MetricsInterval": cfg.get("MetricsInterval", "1s"),
    }


def write_system_config(cfg: dict, values: dict, out_dir: str) -> None:
    """Rewrites config.yaml, which every process of the run reads at startup (Koala's
    updateConfigYamlFile): every key at its default (rtier-controller -defaults, so that nothing
    an earlier run wrote stays), then those the experiment sets by name, then the run's own
    values. The results keep a copy."""
    gbin = paths_of(cfg)[2]
    r = subprocess.run([f"{gbin}/rtier-controller", "-defaults"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"{gbin}/rtier-controller -defaults: {r.stderr.strip()}")
    conf = experiment_config.yaml.safe_load(r.stdout)
    conf.update({k: cfg[k] for k in conf if k in cfg})
    conf.update(values)
    text = (f"# The system configuration of the run in {os.path.abspath(out_dir)} (its experiment: "
            f"experiment.json there), {time.strftime('%Y-%m-%d %H:%M:%S')}\n" +
            experiment_config.yaml.safe_dump(conf, sort_keys=False, default_flow_style=False))
    for path in (experiment_config.SYSTEM_CONFIG, os.path.join(out_dir, "config.yaml")):
        with open(path, "w") as f:
            f.write(text)


def node_command(cfg: dict, ebin: str, index: str, parts: str, listen: str, node_dir: str,
                 node_args: list) -> list:
    # Each node keeps its raw vectors in its own sparse file (a subset of the index's page file);
    # the ones it gets by migration arrive after the flip (U9).
    return [f"{ebin}/rtier_node", "--index", index, "--partitions", parts, "--listen", listen,
            "--backend", cfg.get("Backend", "cpu"), "--raw-file", os.path.join(node_dir, "raw.pages"),
            "--stats-file", os.path.join(node_dir, "stats.jsonl")] + node_args


def agent_command(gbin: str, name: str, listen_host: str, node_addr: str, node_dir: str, advertise: str = "") -> list:
    """rtier-agent with config.yaml and what is its own: its name, data node, listen addresses (any
    port), directory, the host the others reach it at, and its data node's stats log, which it
    forwards to the controller (stats-<node>.jsonl there), as on a cluster."""
    return [f"{gbin}/rtier-agent", "-config", experiment_config.SYSTEM_CONFIG, "-name", name, "-node", node_addr,
            "-work", node_dir, "-query", f"{listen_host}:0", "-bulk", f"{listen_host}:0",
            "-node-stats", os.path.join(node_dir, "stats.jsonl")] + (["-advertise", advertise] if advertise else [])


def wait_deployment(cfg: dict, api: Controller) -> dict:
    """The initial deployment's status, once it is ready."""
    # Bootstrapping copies every partition's PQ codes and raw vectors from the index: minutes
    # on a 10M-vector index ("ReadyTimeoutSeconds"), unless the nodes start on a snapshot.
    deploy_start = time.monotonic()
    st = api.call("WaitReady", {"timeout_seconds": cfg.get("ReadyTimeoutSeconds", 600)})
    log(f"epoch {st['table']['epoch']} ready on {len(st['table']['placement']['owners'])} partitions "
        f"after {time.monotonic() - deploy_start:.0f} s")
    return st


class Updater:
    """The update controller's side of a run (U14): its router, which stays up between batches,
    and each batch through rtier-updater, recorded in updates.json."""

    def __init__(self, cfg: dict, api_addr: str, out_dir: str, procs, prefix: list):
        work, ebin, gbin = paths_of(cfg)
        index, parts = index_and_parts(cfg)
        # A run starts at the index's IDs and locations, as its nodes start at the index's
        # vectors: an earlier run's state would hand out IDs from where that run's batches ended.
        self.dir = os.path.join(work, "updater")
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        # Started before the load (the graph takes tens of seconds to load at scale), on the CPUs
        # of the controller and the load generator: the batches' routing is no node's work.
        line = procs.start("router", [f"{ebin}/rtier_node", "--index", index, "--partitions", parts,
                                      "--listen", "127.0.0.1:0", "--graph", "index", "--pq-capacity", "1",
                                      "--workers", "1"], prefix=prefix, wait_line="READY tcp=")
        self.cmd = list(prefix) + [f"{gbin}/rtier-updater", "-api", api_addr, "-partitions", parts,
                                   "-state", os.path.join(self.dir, "state.json"),
                                   "-router", "127.0.0.1:" + line.split("=")[1],
                                   "-graph", os.path.join(index, "graph.hnsw")]
        if cfg.get("StageTimeout"):  # a batch is a staging, and its time is bounded as one
            self.cmd += ["-timeout", str(cfg["StageTimeout"])]
        self.out_dir, self.results = out_dir, []

    def run(self, rc: dict, t0: float) -> None:
        k = len(self.results) + 1
        path = os.path.join(self.dir, f"record-{k}.json")
        cmd = self.cmd + ["-record", path] + rc["updater_args"]
        log(rc["what"])
        started = time.monotonic()
        with open(os.path.join(self.out_dir, "updater.log"), "a") as f:
            f.write(f"== batch {k}, {started - t0:.3f} s after the load's start: {shlex.join(cmd)}\n")
            f.flush()
            done = subprocess.run(cmd, stdout=f, stderr=f)
        rec = {}
        if os.path.exists(path):
            with open(path) as f:
                rec = json.load(f)
        self.results.append({"update": rc["update"], "trigger_seconds": round(started - t0, 3),
                             "elapsed_seconds": round(time.monotonic() - started, 3), **rec})
        # After each one, as reconfigurations.json: a later one that fails ends the run.
        json.dump(self.results, open(os.path.join(self.out_dir, "updates.json"), "w"), indent=2)
        b, m = rec.get("batch") or {}, rec.get("major") or {}
        log(f"batch {k}: {rec.get('inserted', 0)} inserted, {rec.get('deleted', 0)} deleted, epoch "
            f"{b.get('from_epoch')} -> {b.get('to_epoch')}, phases {b.get('phases')}"
            + (f"; major epoch {m.get('from_epoch')} -> {m.get('to_epoch')}, splits {rec.get('splits')}, "
               f"merges {rec.get('merges')}" if m else "")
            + f"; {self.results[-1]['elapsed_seconds']:.1f} s in all")
        if done.returncode != 0:
            raise RuntimeError(f"update batch {k} failed: {rec.get('error') or f'exit {done.returncode}'} "
                               f"(updater.log)")


def drive(cfg: dict, reconfigs: list, api_addr: str, gbin: str, gt: str, out_dir: str, procs, results: list,
          prefix: list, on_deploy=None) -> None:
    """Steps 4 and 5, wherever the nodes run: wait for the initial deployment (on_deploy, if
    given, checks its status), then either measure capacity (calibrate) or run the load and
    trigger the reconfigurations on time. The load generator runs on this machine, with prefix
    (the CPUs left by the nodes on one machine)."""
    # 4. initial deployment, then load. A rescale blocks for as long as its steps take, and the
    # controller bounds every step (stage_timeout): no deadline of its own here, which an hour-long
    # copy at scale would hit; a controller that dies closes the connection.
    api = Controller(api_addr, timeout=None)
    # Before the load generator, which stays the last process started (the end waits for it).
    updater = Updater(cfg, api_addr, out_dir, procs, prefix) if any("update" in rc for rc in reconfigs) else None
    st = wait_deployment(cfg, api)
    if on_deploy:
        on_deploy(st)
    load = cfg.get("Load", {})
    dur = load.get("DurationSeconds", 60)

    def loadgen(rate, seconds, out_csv, steps="", answers=""):
        cmd = [f"{gbin}/rtier-loadgen", "-api", api_addr, "-queries", cfg["Queries"],
               "-rate", str(rate), "-duration", f"{seconds}s", "-k", str(load.get("K", 10)),
               "-nprobe", str(load.get("NProbe", 64)), "-n", str(load.get("N", 200)),
               "-arrivals", load.get("Arrivals", "poisson"), "-out", out_csv]
        if answers:
            cmd += ["-answers", answers]
        if steps:
            cmd += ["-rate-steps", steps]
        if load.get("Users"):  # closed loop: concurrent users instead of an arrival rate
            cmd += ["-users", str(load["Users"])]
            if load.get("UserSteps"):
                cmd += ["-users-steps", rate_steps(load["UserSteps"])]
        if load.get("RetryForSeconds"):
            cmd += ["-retry-for", f"{load['RetryForSeconds']}s"]
        if gt:
            cmd += ["-gt", gt, "-gt-stride", str(cfg.get("GroundTruthStride", 1))]
        return cmd

    def reconfigure(rc: dict, t0: float) -> None:
        if "update" in rc:
            updater.run(rc, t0)
            return
        if rc.get("rebuild"):
            check_rebuild(rc, updater)
        log(rc["what"])
        started = time.monotonic()
        reply = api.call(rc.get("method", "Rescale"), rc["request"])
        results.append({"data_nodes": rc.get("data_nodes"), **({"plan": rc["plan"]} if "plan" in rc else {}),
                        **({"migrate": rc["migrate"]} if "migrate" in rc else {}),
                        **({"rebuild": True} if rc.get("rebuild") else {}),
                        "trigger_seconds": round(started - t0, 3),
                        "elapsed_seconds": round(time.monotonic() - started, 3), "reply": reply})
        log(json.dumps(results[-1]))
        # After each one: a later one that fails ends the run, and the timeline still has these.
        json.dump(results, open(os.path.join(out_dir, "reconfigurations.json"), "w"), indent=2)

    # 4b. capacity first: how much this cluster serves before it falls behind. Scale-out is
    # driven by load, so every later run's rate is set relative to this number. A cluster larger
    # than the initial deployment exists only after a scale-out: the reconfigurations run first,
    # without load, each to its end (load_config: under a protocol that moves every raw vector
    # before the rescale returns), and the capacity measured is the one of what they leave.
    calib = cfg.get("Calibrate")
    if calib:
        t0 = time.monotonic()
        for rc in reconfigs:
            reconfigure(rc, t0)
        table = []
        for rate in calib.get("Rates", [50, 100, 200, 400]):
            path = os.path.join(out_dir, f"calib-{rate:g}.csv")
            with open(os.path.join(out_dir, "calibration.log"), "a") as logf:
                run(prefix + loadgen(rate, calib.get("SecondsPerRate", 15), path),
                    stdout=logf, stderr=logf)
            s = calibration_step(read_latency(path), rate)
            table.append(s)
            log(f"offered {rate:g}/s: answered {s['answered_in_window_per_s']}/s while sending "
                f"({s['behind_at_end']} behind at the end), mean {s['mean_us']} us, "
                f"p50 {s['p50_us']} us, p99 {s['p99_us']} us, {s['status']}")
        json.dump(table, open(os.path.join(out_dir, "calibration.json"), "w"), indent=2)
        log(f"saturation: served up to {saturation(table):g}/s without falling behind; "
            f"set the reconfiguration run's rate from this")
        return  # a calibration run measures capacity only: no reconfiguration under load

    # 5. timed reconfigurations (Koala's "Reconfigurations", each at its TriggerTimeSeconds)
    # Timed with the monotonic clock: a wall clock can jump (WSL2 resyncs it by tens of
    # seconds). The zero is the one of latency.csv, which the load generator prints once it has
    # read its queries and ground truth: from its own start, a large query file would put every
    # trigger that much early on the timeline.
    # With update batches the recall of latency.csv, against the one ground truth, holds only until
    # the first batch flips: the scored queries' answers are kept (answers.bin) for
    # scripts/score_answers.py, which scores each against the data version of its epoch.
    answers = ""
    if updater is not None:
        if gt:
            answers = os.path.join(out_dir, "answers.bin")
        else:
            log("update batches without GroundTruth: no answers kept, no recall per data version")
    line = procs.start("loadgen", loadgen(load.get("Rate", 100), dur,
                                          os.path.join(out_dir, "latency.csv"),
                                          rate_steps(load.get("RateSteps")), answers),
                       prefix=prefix, wait_line="START ")
    t0 = float(line.split()[1])
    json.dump({"load_start": round(t0, 3)}, open(os.path.join(out_dir, "clock.json"), "w"))
    for rc in reconfigs:
        while time.monotonic() - t0 < rc["at"]:
            procs.check()
            time.sleep(0.2)
        reconfigure(rc, t0)

    # The load generator stops sending at the duration and exits once every query it sent is
    # answered: an open-loop run that ends with a backlog needs the time to drain it
    # ("DrainSeconds"). Stopped before, it records the queries still unanswered as abandoned.
    drain = load.get("DrainSeconds", 300)
    while time.monotonic() - t0 < dur + drain and procs.procs[-1][1].poll() is None:
        time.sleep(0.5)
    if procs.procs[-1][1].poll() is None:
        log(f"load generator still waiting for answers {drain} s after the load ended: stopped, its "
            "unanswered queries recorded as abandoned")


def finish(out_dir: str) -> None:
    """Step 6: the metrics as SQLite (Koala's layout) and the timeline."""
    m = os.path.join(out_dir, "metrics.jsonl")
    if os.path.exists(m):
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts/metrics_to_sqlite.py"), m,
                        os.path.join(out_dir, "metricCollector.db")])
    if os.path.exists(os.path.join(out_dir, "latency.csv")):
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts/plot_run.py"), out_dir])
    log(f"results in {out_dir}")


# The protocols whose rescale returns with every raw vector moved (internal/controller/reconfig.go:
# rawBeforeFlip, rawStreamAfterFlip), or with none to move (remote: they are all in its tier);
# lazy, the default, has new nodes fetch theirs on demand.
RAW_BEFORE_RETURN = ("copy-then-flip", "stop-and-copy", "lazy-stream", "remote")


def load_config(cfg_path: str) -> tuple:
    """The experiment, checked, and its reconfigurations as requests; the binaries' directories
    must be newer than the sources."""
    try:
        cfg = experiment_config.load(cfg_path)
    except (OSError, ValueError) as e:
        sys.exit(str(e))
    if cfg.get("Type") not in (None, "warmup"):
        sys.exit(f"{cfg_path}: Type is {cfg['Type']!r}: warmup, or none (a run that measures)")
    if cfg.get("Type") != "warmup":
        check_load(cfg)
        if int(cfg.get("Nodes", 1)) < int(cfg.get("InitialNodes", 1)):
            sys.exit(f"{cfg_path}: Nodes ({cfg.get('Nodes', 1)}) is below InitialNodes "
                     f"({cfg.get('InitialNodes', 1)}): the deployment would wait for nodes that never come")
    remote_tier(cfg)
    reconfigs = reconfig_requests(cfg)
    if cfg.get("Calibrate") and reconfigs:
        # It measures the cluster the reconfigurations leave: with new nodes still fetching their
        # raw vectors on demand, it would measure the fetches.
        if cfg.get("Protocol") not in RAW_BEFORE_RETURN:
            sys.exit(f"{cfg_path}: a calibration after a reconfiguration needs a Protocol whose rescale returns "
                     f"with every raw vector moved ({', '.join(RAW_BEFORE_RETURN)}), not "
                     f"{cfg.get('Protocol', 'lazy (the default)')}")
        if any(rc.get("rebuild") for rc in reconfigs):
            sys.exit(f"{cfg_path}: a calibration measures the cluster rescales leave, not a full rebuild")
    check_fresh(*paths_of(cfg)[1:])
    return cfg, reconfigs


def paths_of(cfg: dict) -> tuple:
    """The work directory, the engine's binaries and the Go binaries, absolute."""
    return (os.path.abspath(cfg.get("WorkDir", "/tmp/rtier-run")),
            os.path.join(ROOT, cfg.get("EngineBin", "engine/build")), os.path.join(ROOT, cfg.get("GoBin", "bin")))


def record(cfg: dict, out_dir: str) -> None:
    """The experiment as it ran (experiment.json, what the analysis scripts read) and the code."""
    os.makedirs(out_dir, exist_ok=True)
    json.dump(cfg, open(os.path.join(out_dir, "experiment.json"), "w"), indent=2)
    revision(out_dir)


def index_and_parts(cfg: dict) -> tuple:
    """The index and the partition directories, on this machine."""
    work = paths_of(cfg)[0]
    return os.path.abspath(cfg.get("IndexDir") or os.path.join(work, "index")), os.path.join(work, "partitions")


def stages(cfg: dict) -> tuple:
    """Steps 1-2, on this machine wherever the nodes run: the index, the ground truth and the
    partitions (with a remote raw-vector tier of several nodes, the partition of every page too),
    made unless they are there. Returns the index, ground truth and partition paths."""
    work, ebin, _ = paths_of(cfg)
    os.makedirs(work, exist_ok=True)
    # 1. index and ground truth
    index, parts = index_and_parts(cfg)
    build_index(cfg, index, ebin)
    gt = cfg.get("GroundTruth", "")
    if gt and cfg.get("Type") != "warmup":  # a warmup sends no query
        ground_truth(cfg, gt, ebin)

    # 2. partitions: the assignment (U2), then the segments; for a remote tier of several nodes, the
    # partition of every page, which places it
    segment(index, make_assignment(cfg, index, work), parts, ebin)
    if remote_tier(cfg) > 1:
        page_map(index, parts, ebin)
    return index, gt, parts


def main(cfg_path: str, out_dir: str) -> None:
    cfg, reconfigs = load_config(cfg_path)
    if cfg.get("Hosts"):
        sys.exit(f"{cfg_path}: Hosts is for scripts/run_cluster.py (run_local.py runs every node on this "
                 'machine): run that, or override it with "Hosts": null')
    work, ebin, gbin = paths_of(cfg)
    record(cfg, out_dir)
    index, gt, parts = stages(cfg)

    emu = cfg.get("Emulation", {})
    netns = bool(emu.get("Netns"))
    warmup = cfg.get("Type") == "warmup"
    initial = int(cfg.get("InitialNodes", 1))
    nodes = initial if warmup else cfg.get("Nodes", 1)  # a warmup has no spare: no reconfiguration
    ctl_host = "10.10.0.1" if netns else "127.0.0.1"  # bridge address in netns mode
    ctl_addr = cfg.get("ControllerAddr", f"{ctl_host}:7100")
    api_addr = cfg.get("APIAddr", f"{ctl_host}:7101")
    netns_sh = os.path.join(ROOT, "scripts/emulation/netns.sh")

    res = cfg.get("NodeResources") or {}
    groups = cpu_groups(cfg, nodes)[0]
    scopes = bool(res) and not ROOT_USER and user_scopes()
    if res and not ROOT_USER:
        log("not root: CPUs pinned with taskset, " + ("memory limits and sampling in user scopes" if scopes
                                                      else "no user scopes (sampled from /proc)") +
            (f", {res['ReadIOPSPerNode']} reads/s per data node" if res.get("ReadIOPSPerNode") else
             ", no read-IOPS limit"))
    node_args = node_args_of(cfg, index, parts, reconfigs, out_dir)
    gpus = [str(g) for g in cfg.get("GPUs", [])] if cfg.get("Backend") == "gpu" else []
    table = gpu_table() if gpus else []
    visible = node_gpus(cfg, nodes, lambda i: table)

    tiered = remote_tier(cfg)  # the Remote baseline's raw-vector tier: its nodes, s1, s2, ...
    key = snapshot_key(cfg, index, parts)
    snap = snapshot_path(cfg, key)
    machine = Local()
    here = {i: machine for i in range(1, initial + 1)}  # one machine: one manifest
    restored, with_pq, manifest = ([], [], None) if warmup else start_on_snapshot(
        snap, key, here, work, required=bool(cfg.get("RequireSnapshot")), pq_only=bool(tiered))
    on_snapshot = sorted(set(restored) | set(with_pq))

    procs = Procs(out_dir)
    results = []
    tier = []
    sampler = CgroupSampler(os.path.join(out_dir, "cgroups.jsonl"), data_disk(work),
                            {f"n{i + 1}": g for i, g in enumerate(groups)}, gpus) if res else None
    try:
        if netns:
            env = dict(os.environ, DELAY=emu.get("Delay", "100us"), RATE=emu.get("Rate", "10gbit"))
            subprocess.run([netns_sh, "down", str(nodes)], env=env)
            run([netns_sh, "up", str(nodes)], env=env)

        # 3. config.yaml, the controller, then nodes (spare nodes register idle and join at scale-out).
        # One machine samples its nodes itself (CgroupSampler): the agents do not.
        write_system_config(cfg, dict(system_values(cfg, ctl_addr, api_addr, index, parts, work, out_dir),
                                      SampleInterval="0s"), out_dir)
        procs.start("controller", [f"{gbin}/rtier-controller", "-config", experiment_config.SYSTEM_CONFIG],
                    prefix=rest_cpus(cfg, nodes))
        api = connect(api_addr, procs)

        # The Remote baseline's tier before the data nodes, which are given its addresses: where the
        # controller listens, on the bridge with Emulation, which the nodes' namespaces reach.
        for k in range(1, tiered + 1):
            name, d = f"s{k}", os.path.join(work, f"s{k}")
            os.makedirs(d, exist_ok=True)
            if os.path.exists(os.path.join(d, "stats.jsonl")):
                os.remove(os.path.join(d, "stats.jsonl"))
            line = procs.start(f"store-{name}", store_command(ebin, index, parts, f"{ctl_host}:0", d, k, tiered,
                                                              store_args(cfg, node_args)),
                               prefix=rest_cpus(cfg, nodes), wait_line="READY tcp=")
            tier.append(store_ready(name, ctl_host, line, d))
        if tier:
            node_args = node_args + ["--raw-remote", ",".join(t["addr"] for t in tier)]
            log("remote raw-vector tier: " + ", ".join(f"{t['name']} at {t['addr']}" for t in tier))

        addrs = {}
        for i in range(1, nodes + 1):
            name = f"n{i}"
            prefix = isolation(cfg, groups[i - 1], work, scopes) + \
                (["ip", "netns", "exec", f"rtier-{name}"] if netns else [])
            scoped = bool(prefix) and prefix[0] == "systemd-run"
            host = f"10.10.0.{10 + i}" if netns else "127.0.0.1"
            node_dir = os.path.join(work, name)
            os.makedirs(node_dir, exist_ok=True)
            # The agent forwards this run's stats log from its start: none of an earlier run's.
            if os.path.exists(os.path.join(node_dir, "stats.jsonl")):
                os.remove(os.path.join(node_dir, "stats.jsonl"))
            ready = procs.start(f"node-{name}", node_command(cfg, ebin, index, parts, f"{host}:0", node_dir,
                                                             node_args + snapshot_args(i, restored, with_pq, snap)),
                                prefix=prefix + gpu_env(visible, i), wait_line="READY tcp=")
            addrs[i] = f"{host}:{ready.split('=')[1]}"
            if sampler:
                sampler.add(name, procs.procs[-1][1].pid, scoped)
            procs.start(f"agent-{name}", agent_command(gbin, name, host, addrs[i], node_dir), prefix=prefix)
            if sampler:
                sampler.add(f"{name}-agent", procs.procs[-1][1].pid, scoped)
                if i == 1:  # from here on: the deployment starts once the initial nodes registered
                    sampler.start()
            wait_registered(api, name, procs)
        api.close()

        if warmup:  # the initial deployment, its snapshot, and nothing else
            st = wait_deployment(cfg, Controller(api_addr, timeout=None))
            take_snapshot(cfg, st, {i: addrs[i] for i in here}, here, work, snap, key, procs, out_dir)
            return
        # 4-5. initial deployment, load, timed reconfigurations
        drive(cfg, reconfigs, api_addr, gbin, gt, out_dir, procs, results, rest_cpus(cfg, nodes),
              on_deploy=(lambda st: check_restored(st, manifest, on_snapshot, snap)) if on_snapshot else None)
    finally:
        # 7. clean up, then 6. results
        procs.stop()
        if sampler:
            sampler.stop()
        if netns:
            subprocess.run([netns_sh, "down", str(nodes)])
        collect_tier_stats(tier, out_dir, lambda t: open(t["stats"]).read())
        finish(out_dir)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: run_local.py EXPERIMENT.json OUT_DIR")
    main(sys.argv[1], sys.argv[2])
