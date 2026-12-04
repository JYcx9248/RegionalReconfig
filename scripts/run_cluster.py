#!/usr/bin/env python3
"""Run one rtier experiment on a cluster: the data nodes on other machines, started over SSH.

Koala's scripts/runExperiment.py, the way it deploys a cluster, with run_local.py's stages and
load (run_local.py is the single-machine case):

  1. check every host: SSH without a prompt, rsync, writable directories, an engine build its
     CPU and GPUs can run; stop what an earlier run with this work directory left there
     (Koala's cleanUp before a run)
  2. build the index, the ground truth and the partitions on this machine, the root
     (run_local.py's stages)
  3. rewrite config.yaml (run_local.py's), then copy it and what the nodes open to every host,
     at this machine's paths (Koala's syncRepo): rtier_node and rtier-agent; the index's meta
     and PQ codebook, and the partitions' manifest; where a node of the initial deployment runs,
     also the index's graph and the segments, and its PQ codes and page file, unless every such
     node there starts on a warmup snapshot of its codes and of its raw vectors -- only the
     initial deployment reads these, and the nodes that join later get them from their peers;
     of each rebuild's next generation, its meta, codebook, PQ codes, graph and manifest. The
     rest of an index is the build's own (postings, centroids, layout maps). A host that sees a
     directory at its path already (this machine, a shared file system) gets no copy of it.
     Before that, each initial node's warmup snapshot is restored on its host; after it, the
     hosts' page caches are emptied again, as in step 1: what a run copied is not cached in it.
  4. start the controller here, then each node in order over SSH -- its rtier_node, then its
     agent -- and wait for the agent's registration before the next: nodes n1, n2, ... get IDs
     1, 2, ..., and the first InitialNodes form the deployment (Koala starts its workers in
     order)
  5. run the load here and trigger the reconfigurations (run_local.py's)
  6. the results arrive here: metrics.jsonl from the controller and, through the agents, each
     node's stats log (stats-<node>.jsonl) and samples of each node, its agent and its machine
     (cgroups.jsonl), all stamped by the controller when they arrive (Koala's metric
     collector): one clock, the one clock.json and the load generator use, so the hosts' clocks
     need no synchronization. Every process's log too (node-n1.log, agent-n1.log, ...).
  7. stop everything. A remote process runs with its SSH session's input open and is stopped
     when that closes: when this script stops it, and when this script dies however it does.

    python3 scripts/run_cluster.py configs/experiment.X.json results/run1

The experiment is run_local.py's (see its doc) with Hosts, one host per node:

    "Hosts": {
      "Nodes": [                            # n1 runs on the first, n2 on the second, ...
        "10.0.0.2",                         # the SSH destination and the address, the same
        {"SSH": "gpu3", "Addr": "10.0.0.3"} # an SSH destination (a ~/.ssh/config alias, say) and
      ],                                    # the address the other machines reach it at
      "Root": "10.0.0.1",                   # the address the nodes reach this machine at
                                            # (default: the one it reaches the first host from)
      "User": "chenxu",                     # SSH login (default: SSH's)
      "SSHOptions": ["-p", "22222"],        # more ssh options
      "Remote": ["10.0.0.9", ...]           # with "Protocol": "remote": the hosts of the raw-vector
    }                                       # tier's nodes, s1 on the first, ... (Nodes' format)

Nodes defaults to the number of hosts. A host may run several nodes, each with its own
directory (WORK_DIR/n1, ...), sharing the machine. This machine may be one of the hosts: as in
Koala its processes start over SSH too, to itself.

The Remote baseline ("Protocol": "remote", run_local.py's doc) runs its raw-vector tier on the
hosts of Hosts.Remote, one node each (RemoteNodes, if given, takes the first ones), started over
SSH before the data nodes, each in WORK_DIR/s<k>. Those hosts get rtier_rawstore, the partitions'
manifest and the index's page file, which the data nodes' hosts then do without; with more than
one tier node, the tier's hosts and every data node's host also get the partition of every page
(the partitions' page_part.bin, made in step 2), by which the tier is placed and the data nodes
route. After the run each tier node's stats log comes back here (rawstore-s<k>.jsonl), on this
machine's clock, offset by the node's own as its READY line gave it.

Every host has this machine's paths: the repository's binaries, the work directory, the index,
the next generations -- the epoch table names a generation by its directories, and each node
opens them there. An engine built with -march=native (FUSION_NATIVE, the default) runs only on
CPUs with every instruction set extension of the one it was built on, and a CUDA build only on
GPUs its architectures cover: step 1 stops the run rather than let a node die with SIGILL later.
Build for every host's hardware then (cmake -DFUSION_NATIVE=OFF, -DCMAKE_CUDA_ARCHITECTURES=...).

Every host also gets this machine's config.yaml, which its agents read (the controller runs
here). The agents listen on every address and are known by their host's (rtier-agent
-advertise), and each samples its node, itself and its machine for cgroups.jsonl every
SampleInterval (1 s unless the experiment says).

A warmup run ("Type": "warmup", run_local.py's doc) saves each initial node's snapshot on that
node's host, at the same path (SnapshotDir): a later run restores it there, and a host whose
initial nodes all start on one needs no page file. A snapshot is keyed by content, so one made
elsewhere -- by run_local.py on one machine, say -- serves too, once each initial node n<i>'s host
has SnapshotDir/<snapshot>/snapshot.json and its n<i>/ (rsync -aSz: -S writes raw.pages sparse,
and -z keeps its holes off the wire, where rsync would send them as zeros);
"RequireSnapshot": true stops a run, before anything is copied, if one has not, instead of
copying the whole page file to its host.

GPUs applies on each node's own machine: node i gets the i-th entry (in turns, as in
run_local.py), named by nvidia-smi index, UUID or PCI bus id there. NodeResources and Emulation
emulate several machines on one (run_local.py) and are refused here, except
NodeResources.ReadIOPSPerNode, the data node's own read budget.

Without an SSH server to try it on, PATH=$PWD/scripts/testing/fake_ssh:$PATH runs every remote
command on this machine, as the remote login shell would.
"""

import concurrent.futures
import glob
import os
import re
import shlex
import signal
import shutil
import socket
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_local as rl  # noqa: E402
from rtier_ctl import Controller  # noqa: E402

log = rl.log

# Runs "$@" with the SSH session's input kept on fd 3 and stops it when that input closes: when
# this script closes it, or when this script or its ssh dies. A background job of a
# non-interactive shell starts with SIGINT ignored, so it is SIGTERM (rtier_node and the agents
# take both), then SIGKILL after 10 s. The watcher's output goes nowhere: the session ends with
# the process, and a process that exits by itself shows as its ssh exiting.
WRAPPER = ('exec 3<&0; "$@" </dev/null 3<&- & p=$!; '
           '( read -r _ <&3; kill -TERM $p; i=0; '
           'while kill -0 $p && [ $i -lt 100 ]; do sleep 0.1; i=$((i+1)); done; '
           'kill -KILL $p ) >/dev/null 2>&1 & '
           'wait $p')


class Host:
    """A machine nodes run on, reached over SSH."""

    def __init__(self, ssh: str, addr: str, user, options: list):
        self.ssh, self.addr = ssh, addr
        self.dest = f"{user}@{ssh}" if user else ssh
        # BatchMode: fail rather than wait for a password. Keepalives: a run is hours of an
        # idle session, which a NAT on the way may otherwise drop -- and that stops the node.
        self.ssh_cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30"] + list(options)
        self.rsync_ok = False
        self.bad_gpus = {}  # UUID -> compute capability, of GPUs the CUDA build has no code for

    def argv(self, script: str) -> list:
        """ssh running script with sh on the host."""
        return self.ssh_cmd + [self.dest, "sh -c " + shlex.quote(script)]

    def session(self, cmd: list) -> list:
        """ssh running cmd under WRAPPER."""
        return self.ssh_cmd + [self.dest, " ".join(["sh", "-c", shlex.quote(WRAPPER), "rtier"] +
                                                   [shlex.quote(str(a)) for a in cmd])]

    def run(self, script: str, what: str, input=None, timeout=60) -> str:
        r = subprocess.run(self.argv(script), input=input, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"{what} failed ({r.returncode}): {r.stderr.strip()[-2000:]}")
        return r.stdout

    def rsync(self, srcs: list, dst_dir: str, logf) -> None:
        """Files srcs into dst_dir on the host."""
        # --copy-links: an index may link its files from elsewhere (its page file, say).
        cmd = ["rsync", "-a", "--copy-links", "--partial", "-e", " ".join(shlex.quote(a) for a in self.ssh_cmd)]
        cmd += list(srcs) + [f"{self.dest}:{dst_dir.rstrip('/')}/"]
        logf.write("$ " + " ".join(cmd) + "\n")
        logf.flush()
        r = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise RuntimeError(f"rsync to {self.dest}:{dst_dir} failed ({r.returncode}, see {logf.name})")


def hosts_of(cfg: dict) -> tuple:
    """The host of each node, n1 first, and of each node of the Remote baseline's raw-vector tier,
    s1 first (Hosts.Remote; none without it). Nodes of one machine, of either kind, share its Host."""
    h = cfg.get("Hosts") or {}
    entries, remote = h.get("Nodes") or [], h.get("Remote") or []
    if not isinstance(entries, list) or not entries:
        sys.exit('Hosts.Nodes: the host of each node, n1 first (a destination, or {"SSH": DEST, "Addr": ADDRESS})')
    if not isinstance(remote, list):
        sys.exit("Hosts.Remote: the host of each node of the raw-vector tier, s1 first, as in Hosts.Nodes")
    user, opts = h.get("User"), [str(o) for o in h.get("SSHOptions") or []]
    seen = {}

    def host(key: str, i: int, e) -> Host:
        if isinstance(e, str):
            ssh, addr = e, e
        elif isinstance(e, dict) and e.get("SSH") and set(e) <= {"SSH", "Addr"}:
            ssh, addr = e["SSH"], e.get("Addr", e["SSH"])
        else:
            sys.exit(f'Hosts.{key}[{i}]: {e!r}: want a destination, or {{"SSH": DEST, "Addr": ADDRESS}}')
        if (ssh, addr) not in seen:
            seen[ssh, addr] = Host(ssh, str(addr), user, opts)
        return seen[ssh, addr]

    return ([host("Nodes", i, e) for i, e in enumerate(entries)],
            [host("Remote", i, e) for i, e in enumerate(remote)])


def root_addr(cfg: dict, hosts: list) -> str:
    """The address the nodes reach this machine at: Hosts.Root, or the source address of this
    machine's route to the first host it reaches other than over loopback (127.0.0.1 when every
    host is this machine)."""
    if (cfg.get("Hosts") or {}).get("Root"):
        return cfg["Hosts"]["Root"]
    for h in dict.fromkeys(hosts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((h.addr, 9))  # no packet: a UDP connect only picks the route
                addr = s.getsockname()[0]
        except OSError as e:
            sys.exit(f"Hosts.Root: not given, and no route to {h.addr} to find it ({e}): set it")
        if not addr.startswith("127."):
            return addr
    return "127.0.0.1"


def check_cluster_config(cfg: dict) -> None:
    res = cfg.get("NodeResources") or {}
    emulated = sorted(k for k in res if k != "ReadIOPSPerNode")
    if emulated:
        sys.exit(f"NodeResources ({', '.join(emulated)}) emulates a machine per node on one (run_local.py); "
                 "on a cluster each node has its Hosts.Nodes entry. ReadIOPSPerNode, the data node's own "
                 "read budget, is the one kept")
    if (cfg.get("Emulation") or {}).get("Netns"):
        sys.exit("Emulation emulates a network on one machine (run_local.py): not on a cluster")


# ------------------------------------------------------------------- 1. hosts

# The instruction set extensions among /proc/cpuinfo's x86 flags that a compiler emits code for
# without being asked (vectorization, bit manipulation): what -march=native makes a binary need.
# The other flags (hypervisor, constant_tsc, rdrand, ...) name nothing it executes unasked, and
# AMD's sse4a and fma4 nothing GCC emits that way. On ARM, every one of Features counts.
ISA = re.compile(r"^(sse(?!4a)|ssse|avx|fma(?!4)|f16c|bmi|adx|aes|pclmul|sha_ni|vaes|vpclmul|gfni|amx|"
                 r"popcnt|movbe|abm|cx16)")


def cpu_features(line: str) -> set:
    key, _, vals = line.partition(":")
    f = set(vals.split())
    return f if key.strip() == "Features" else {x for x in f if ISA.match(x)}


def cmake_cache(ebin: str) -> dict:
    out = {}
    try:
        for line in open(os.path.join(ebin, "CMakeCache.txt")):
            m = re.match(r"^([A-Za-z_]+):[A-Z]+=(.*)$", line.strip())
            if m:
                out[m.group(1)] = m.group(2)
    except OSError:
        pass
    return out


def cuda_arches(ebin: str, cache: dict):
    """The CUDA architectures the engine build has code for, as (number, kind) with kind real,
    virtual (PTX, compiled for newer GPUs at load time) or both; None when it covers them all
    or the build does not say."""
    v = cache.get("CMAKE_CUDA_ARCHITECTURES", "")
    if v == "native":
        v = ""
        for f in glob.glob(os.path.join(ebin, "CMakeFiles", "*", "CMakeCUDACompiler.cmake")):
            m = re.search(r'CMAKE_CUDA_ARCHITECTURES_NATIVE "([^"]*)"', open(f).read())
            if m:
                v = m.group(1)
    if not v or v.startswith("all"):
        return None
    out = []
    for a in v.split(";"):
        num, _, kind = a.partition("-")
        if num.isdigit():
            out.append((int(num), kind or "both"))
    return out or None


def runs_on(arches, cc: int) -> bool:
    """A cubin runs on its major version from its minor on; PTX on every GPU from its version on."""
    return any((k in ("real", "both") and n // 10 == cc // 10 and n <= cc) or (k in ("virtual", "both") and n <= cc)
               for n, k in arches)


def preflight(hosts: list, nodes: int, dirs: list, work: str, ebin: str, cfg: dict, stores: list = ()) -> dict:
    """Step 1: every host reachable -- the data nodes' and those of the Remote baseline's tier
    (stores) --, its directories made and writable, rsync there, the engine runnable on its CPU and
    (a data node's) GPUs, what an earlier run of this work directory left stopped, and this run's
    node directories empty of an earlier stats log. Returns each data node host's GPU table
    (nvidia-smi), for GPUs."""
    cache = cmake_cache(ebin)
    native = cache.get("FUSION_NATIVE", "").upper() in ("ON", "TRUE", "1")
    mine = set()
    if native:
        line = next((l for l in open("/proc/cpuinfo") if l.startswith(("flags", "Features"))), "")
        mine = cpu_features(line)
    gpu = cfg.get("Backend") == "gpu"
    arches = cuda_arches(ebin, cache) if gpu else None
    # What an earlier run of this work directory left: its nodes' processes (an agent's command
    # line names its node's directory there, rtier_node's its raw file, rtier_rawstore's its stats
    # log). The pattern cannot match the shell that runs pkill with it: that script names no
    # agent's -work, no raw file and no stats log, and its own text has [0-9]+ where a node's
    # number would be.
    w = "".join(f"[{c}]" if c in ".*+?()|{}$" else ("\\" + c if c in "[]^\\" else c) for c in work)
    stale = f"-work {w}/n[0-9]+( |$)|{w}/n[0-9]+/raw[.]pages|{w}/s[0-9]+/stats[.]jsonl"
    node_dirs = {}
    for i, h in enumerate(hosts[:nodes], 1):
        node_dirs.setdefault(h, []).append(os.path.join(work, f"n{i}"))
    for k, h in enumerate(stores, 1):
        node_dirs.setdefault(h, []).append(os.path.join(work, f"s{k}"))

    def check(h: Host) -> list:
        # The directories copies go to are made by rsync, in their parents (on this machine, the
        # stages make them).
        made = list(dict.fromkeys([work] + node_dirs[h] + sorted({os.path.dirname(d) for d in dirs})))
        script = "\n".join([
            f"pkill -TERM -f -- {shlex.quote(stale)} && sleep 2; pkill -KILL -f -- {shlex.quote(stale)}",
            # The clean node state scripts/run_one.sh makes on one machine: no node directory an
            # earlier run left, and where sudo asks no password (CloudLab) an empty page cache
            # (emptied again after the copies: drop_caches), with swap on, swappiness 1 -- at 60
            # the kernel swaps node memory out under page-cache pressure, and a run that swaps in
            # is not comparable -- and no TRIM of the disks:
            # Ubuntu's fstrim.timer trims every file system weekly (Monday 00:00 and up to 100 min
            # later), and on 2026-11-09 it held a c240g5's SSD for 8.6 min of a run, each read
            # taking 3.5 times as long (a SATA TRIM is not queued: the reads wait behind it).
            # Stopped, the timer stays so until a reboot; a trim under way stops between chunks.
            *(f"rm -rf {shlex.quote(d)}" for d in node_dirs[h]),
            "if sudo -n true 2>/dev/null; then sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; "
            "[ -z \"$(swapon --noheadings 2>/dev/null)\" ] || sudo -n sysctl -q -w vm.swappiness=1; "
            "sudo -n systemctl stop fstrim.timer fstrim.service 2>/dev/null; fi",
            *(f"mkdir -p {shlex.quote(d)} 2>/dev/null && [ -w {shlex.quote(d)} ] || echo nodir={d}"
              for d in made),
            "command -v rsync >/dev/null 2>&1 && echo rsync=yes",
            "grep -m1 -E '^(flags|Features)' /proc/cpuinfo | sed 's/^/cpu=/'",
            "command -v nvidia-smi >/dev/null 2>&1 && "
            "nvidia-smi --query-gpu=uuid,compute_cap --format=csv,noheader 2>/dev/null | sed 's/^/cc=/'",
            "true"])
        try:
            out = h.run(script, "ssh", timeout=120)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            return [f"{h.dest}: {e} (SSH must log in without a prompt: keys, and the host in known_hosts)"]
        kv = [l.split("=", 1) for l in out.splitlines() if "=" in l]
        problems = [f"{h.dest}: {v} is not writable" for k, v in kv if k == "nodir"]
        h.rsync_ok = any(k == "rsync" for k, _ in kv)
        if native:
            cpu = next((v for k, v in kv if k == "cpu"), "")
            lack = sorted(mine - cpu_features(cpu)) if cpu else []
            if lack:
                problems.append(f"{h.dest}: its CPU lacks {', '.join(lack)}, which {ebin} was compiled for "
                                "(FUSION_NATIVE, -march=native here): build the engine for every host's CPU, "
                                "cmake -DFUSION_NATIVE=OFF")
        if arches:
            for k, v in kv:
                if k == "cc" and "," in v:
                    uuid, cc = (x.strip() for x in v.split(",", 1))
                    if cc.replace(".", "").isdigit() and not runs_on(arches, int(cc.replace(".", ""))):
                        h.bad_gpus[uuid] = cc
        return problems

    problems = []
    distinct = list(dict.fromkeys(list(hosts[:nodes]) + list(stores)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(distinct))) as ex:
        for p in ex.map(check, distinct):
            problems += p
    if problems:
        sys.exit("hosts:\n  " + "\n  ".join(problems))
    tables = {}
    if gpu:
        for h in dict.fromkeys(hosts[:nodes]):  # the tier's nodes use no GPU
            tables[h] = rl.gpu_table(h.ssh_cmd + [h.dest])
            if not tables[h]:
                log(f"{h.dest}: nvidia-smi lists no GPU")
    return tables


def check_gpus(hosts: list, visible: dict, tables: dict, ebin: str) -> None:
    """Each node's GPU (or, without GPUs, every GPU of its host) must be one the CUDA build
    has code for."""
    bad = []
    for i, h in enumerate(hosts, 1):
        b = h.bad_gpus
        if not b:
            continue
        uuids = [visible[i]] if i in visible else list(b)
        for u in uuids:
            if u in b:
                name = next((r["name"] for r in tables.get(h, []) if r["uuid"] == u), u)
                bad.append(f"n{i} on {h.dest}: {name} (compute capability {b[u]})")
    if bad:
        sys.exit(f"{ebin} has no CUDA code for: " + "; ".join(bad) +
                 ": build it for these GPUs too (-DCMAKE_CUDA_ARCHITECTURES)")


# ------------------------------------------------------------------- 3. copies

# What every node opens, wherever it runs. The PQ codes (pq_codes.bin) only a bootstrap reads,
# and rtier_node opens them only then.
NODE_INDEX = ("meta.txt", "pq_codebook.bin")
NODE_PARTS = ("manifest.txt", "list_part.bin")
# The partition of every page: only a remote raw-vector tier of several nodes and its data nodes
# open it (run_local.py, page_map).
PAGE_MAP = "page_part.bin"


def node_files(index: str, parts: str, gens: list, bootstrap: bool, graph: bool, pages: bool = True,
               pq: bool = True, page_map: bool = False) -> list:
    """(directory, its files) for the nodes of one host. Every node opens the index's meta and PQ
    codebook and the partitions' manifest, and, on a remote raw-vector tier of several nodes
    (page_map), the partition of every page (page_part.bin), by which it routes each read to the
    tier -- at its start, a node that joins later too. A node of the initial deployment also
    reads the PQ codes and the page file (its bootstrap; pq, pages: unless every such node of the
    host starts on a warmup snapshot of its codes, of its raw vectors), its segments and the graph
    (staged from the build output): all the segments go, since the initial placement is the
    controller's. A node that joins later gets these from its peers. Of each rebuild's next
    generation (gens: index and
    partition directories), the meta, codebook, PQ codes, graph and manifest: every node in the
    cluster at the rebuild switches to it, and its segments, with their holders, come from the
    controller. The rest of an index (postings, centroids, heads, layout maps) is the build's
    own. graph: rtier_node --graph index, every node loading the graph at startup."""
    man = rl.read_kv(os.path.join(parts, "manifest.txt"))
    idx, seg = list(NODE_INDEX), list(NODE_PARTS)
    if page_map:
        seg.append(PAGE_MAP)
    if bootstrap and pq:
        idx.append("pq_codes.bin")
    if bootstrap or graph:
        idx.append("graph.hnsw")
    if bootstrap and pages:
        idx.append(f"vectors_{man['layout']}.bin")
    if bootstrap:
        seg += [f"part-{p:05d}.seg" for p in range(int(man["num_partitions"]))]
    out = [(index, idx), (parts, seg)]
    for gi, gp in gens:  # a node opens a generation's PQ codes when it switches to it
        out += [(gi, list(NODE_INDEX) + ["pq_codes.bin", "graph.hnsw"]), (gp, list(NODE_PARTS))]
    return out


def tier_files(index: str, parts: str, page_map: bool = False) -> list:
    """(directory, its files) for a node of the Remote baseline's raw-vector tier: the page file it
    serves, the partitions' manifest, which names it and its geometry, and, in a tier of several
    nodes (page_map), the partition of every page, which decides the pages it serves."""
    man = rl.read_kv(os.path.join(parts, "manifest.txt"))
    seg = list(NODE_PARTS) + ([PAGE_MAP] if page_map else [])
    return [(index, [f"vectors_{man['layout']}.bin"]), (parts, seg)]


def sync(hosts: list, initial: int, files: list, index: str, parts: str, gens: list, graph: bool,
         out_dir: str, restored: list, with_pq: list, stores: list = (), store_files: list = ()) -> None:
    """Step 3: the copies, at the same paths, to every host in parallel: files (the binaries,
    config.yaml) and what its nodes open (node_files; restored: the initial nodes that start on a
    warmup snapshot, which read no page file; with_pq: those of them that start on its PQ codes
    too, which read none from the index). The hosts of the Remote baseline's tier (stores) get
    store_files (rtier_rawstore) and tier_files, and its data nodes read no page file; with more
    than one tier node, every host gets the partitions' page_part.bin too. A directory
    a host already sees at that path -- this machine itself, under any name, or a file system it
    shares -- is left alone: a marker file put in it here shows there (Koala's syncRepo skips the
    local machine by its addresses). rsync copies what changed only, so a host keeps the index
    from one run to the next."""
    bootstrap = set(hosts[:initial])
    pages = set() if stores else {hosts[i - 1] for i in range(1, initial + 1) if i not in restored}
    pq = {hosts[i - 1] for i in range(1, initial + 1) if i not in with_pq}
    page_map = len(stores) > 1  # one tier node holds every page: no table
    distinct = list(dict.fromkeys(list(hosts) + list(stores)))

    def plan_of(h: Host) -> list:
        entries = []
        if h in hosts:
            entries += [(os.path.dirname(f), [os.path.basename(f)]) for f in files] + \
                node_files(index, parts, gens, h in bootstrap, graph, h in pages, h in pq, page_map)
        if h in stores:
            entries += [(os.path.dirname(f), [os.path.basename(f)]) for f in store_files] + \
                tier_files(index, parts, page_map)
        merged = {}  # a host that runs nodes of both kinds gets each file once
        for d, names in entries:
            have = merged.setdefault(d, [])
            have += [n for n in names if n not in have]
        return list(merged.items())

    plans = {h: plan_of(h) for h in distinct}
    srcs = list(dict.fromkeys(d for plan in plans.values() for d, _ in plan))
    marker = f".rtier-same-{os.urandom(8).hex()}"
    marked = []
    for d in srcs:
        try:  # a directory that takes no marker here (read-only) is copied
            open(os.path.join(d, marker), "w").close()
            marked.append(d)
        except OSError:
            pass
    try:
        def shared(h: Host) -> set:
            out = h.run("\n".join(f"[ -e {shlex.quote(os.path.join(d, marker))} ] && echo {shlex.quote(d)}"
                                   for d in srcs) + "\ntrue", f"{h.dest}: looking for this machine's directories")
            return set(out.splitlines())
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(distinct))) as ex:
            same = dict(zip(distinct, ex.map(shared, distinct)))
    finally:
        for d in marked:
            os.remove(os.path.join(d, marker))

    def todo(h: Host) -> list:
        return [[os.path.join(d, n) for n in names] for d, names in plans[h] if d not in same[h]]

    def copy(h: Host) -> None:
        with open(os.path.join(out_dir, f"sync-{h.ssh}.log"), "w") as logf:
            for files in todo(h):
                h.rsync(files, os.path.dirname(files[0]), logf)

    far = [h for h in distinct if todo(h)]
    for h in distinct:
        if h not in far:
            log(f"{h.dest} has this machine's files already: nothing copied")
    if not far:
        return
    missing = [h.dest for h in far if not h.rsync_ok]
    if missing:
        sys.exit(f"no rsync on {', '.join(missing)}: install it there")
    lost = sorted({f for h in far for files in todo(h) for f in files if not os.path.isfile(f)})
    if lost:
        sys.exit("the nodes open files this machine does not have: " + ", ".join(lost))
    size = {h: sum(os.path.getsize(f) for files in todo(h) for f in files) for h in far}
    log("copying the binaries, config.yaml, the index and the partitions: " +
        ", ".join(f"{size[h] / 2**30:.2f} GiB to {h.dest}" for h in far))
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(far))) as ex:
        for f in [ex.submit(copy, h) for h in far]:
            f.result()
    log(f"copied in {time.monotonic() - started:.0f} s")


def check_libraries(hosts: list, bins: list) -> None:
    """After the copies: every host has the shared libraries the binaries link. Only the
    binaries are copied, and a library a host lacks (liburing, OpenMP, the CUDA runtime) would
    stop its node at its start, once the deployment has begun; ldd names it here instead, before
    anything starts. A Go binary links none (ldd: not a dynamic executable)."""
    script = "command -v ldd >/dev/null 2>&1 || { echo noldd; exit 0; }\n" + "\n".join(
        f"ldd {shlex.quote(b)} 2>&1 | sed -n 's|^[[:space:]]*\\([^[:space:]]*\\) => not found.*|lack={b}: \\1|p'"
        for b in bins) + "\ntrue"

    def check(h: Host) -> list:
        out = h.run(script, f"{h.dest}: ldd")
        if "noldd" in out.split():
            log(f"{h.dest}: no ldd, so the binaries' libraries are not checked there")
        return [f"{h.dest}: {line.split('=', 1)[1]}" for line in out.splitlines() if line.startswith("lack=")]

    distinct = list(dict.fromkeys(hosts))
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(distinct))) as ex:
        lack = [p for ps in ex.map(check, distinct) for p in ps]
    if lack:
        sys.exit("shared libraries missing on the hosts (install them there: the binaries are copied, "
                 "the libraries they link are not):\n  " + "\n  ".join(lack))


def drop_caches(hosts: list) -> None:
    """After the copies, before any node starts: where sudo asks no password, each host's page
    cache is emptied once more (step 1 empties it before the copies). What this run copied there
    or restored from a warmup snapshot would otherwise be cached in this run only, and not in the
    next one, which copies nothing: a rebuild's next generation, copied to the hosts for the
    first time on 2026-11-22, was staged from memory in 12 s, and from the disk in the next run in
    50 s (its 7 GB graph read at 180 MB/s). The sync before writes back what the copies left
    dirty, which can take minutes."""
    script = ("if sudo -n true 2>/dev/null; then sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null "
              "&& echo dropped=yes; fi; true")
    distinct = list(dict.fromkeys(hosts))
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(distinct))) as ex:
        out = list(ex.map(lambda h: h.run(script, f"{h.dest}: emptying the page cache", timeout=1800), distinct))
    kept = [h.dest for h, o in zip(distinct, out) if "dropped=yes" not in o.split()]
    note = f"; kept on {', '.join(kept)}: sudo asks a password there" if kept else ""
    log(f"page cache emptied on {len(distinct) - len(kept)} of {len(distinct)} hosts after the copies, "
        f"in {time.monotonic() - started:.0f} s{note}")


# ------------------------------------------------------------------- 4. processes

class Procs(rl.Procs):
    """run_local.py's processes, with remote ones: a remote process runs under ssh with the
    session's input open (WRAPPER), and closing it stops the process."""

    def start(self, name, cmd, prefix=(), wait_line=None, host=None):
        if host is None:
            return super().start(name, cmd, prefix=prefix, wait_line=wait_line)
        out = open(os.path.join(self.logdir, name + ".log"), "w")
        p = subprocess.Popen(host.session(list(prefix) + cmd), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE if wait_line else out, stderr=out, text=True)
        self.procs.append((name, p))
        if not wait_line:
            return None
        while True:  # a login shell may print something first
            line = p.stdout.readline()
            if not line or line.startswith(wait_line):
                break
            out.write(line)
        if not line:
            p.wait()
            raise RuntimeError(f"{name} did not start on {host.dest} ({p.returncode}; see {out.name})")
        threading.Thread(target=lambda: shutil.copyfileobj(p.stdout, out), daemon=True).start()
        return line.strip()

    def stop(self):
        for name, p in reversed(self.procs):
            if p.poll() is None:
                if p.stdin is not None:
                    try:
                        p.stdin.close()
                    except OSError:
                        pass
                else:
                    p.send_signal(signal.SIGINT)
        for name, p in self.procs:
            try:
                p.wait(timeout=20)  # the remote side escalates to SIGKILL after 10 s
            except subprocess.TimeoutExpired:
                p.kill()


def main(cfg_path: str, out_dir: str) -> None:
    cfg, reconfigs = rl.load_config(cfg_path)
    check_cluster_config(cfg)
    hosts, stores = hosts_of(cfg)
    stores = stores[:rl.remote_tier(cfg)]  # the Remote baseline's raw-vector tier: none without it
    nodes = cfg.get("Nodes", len(hosts))
    if nodes > len(hosts):
        sys.exit(f"Nodes is {nodes}, Hosts.Nodes names {len(hosts)} hosts: one per node")
    if nodes < len(hosts):
        log(f"Hosts.Nodes names {len(hosts)} hosts, Nodes is {nodes}: the first {nodes}")
    initial = cfg.get("InitialNodes", 1)
    if initial > len(hosts):
        sys.exit(f"InitialNodes is {initial}, Hosts.Nodes names {len(hosts)} hosts: one per node")
    warmup = cfg.get("Type") == "warmup"
    if warmup:  # no spare: no reconfiguration
        nodes = min(nodes, initial)
    hosts = hosts[:nodes]
    work, ebin, gbin = rl.paths_of(cfg)
    root = root_addr(cfg, hosts)
    index = os.path.abspath(cfg.get("IndexDir") or os.path.join(work, "index"))
    parts = os.path.join(work, "partitions")
    gens = [(rc["request"]["source"]["index_dir"], rc["request"]["source"]["parts_dir"])
            for rc in reconfigs if rc.get("rebuild")]
    gen_dirs = [d for g in gens for d in g]
    for d in gen_dirs:
        if not os.path.isdir(d):
            sys.exit(f"Reconfigurations: rebuild directory {d} does not exist")
    rl.record(cfg, out_dir)

    # 1. hosts, before the stages: a build can take hours
    log(f"{nodes} nodes on {len(set(hosts))} hosts, the controller and the load here ({root})" +
        (f"; the remote raw-vector tier's {len(stores)} nodes on {len(set(stores))} hosts" if stores else ""))
    tables = preflight(hosts, nodes, [work, index, parts, gbin, ebin] + gen_dirs, work, ebin, cfg, stores)
    visible = rl.node_gpus(cfg, nodes, lambda i: tables.get(hosts[i - 1], []))
    check_gpus(hosts, visible, tables, ebin)

    # 2. index, ground truth, partitions; the warmup snapshot on the hosts; 3. config.yaml, copies
    index, gt, parts = rl.stages(cfg)
    node_args = rl.node_args_of(cfg, index, parts, reconfigs, out_dir)
    graph = any(a == "--graph" and b == "index" for a, b in zip(node_args, node_args[1:]))
    key = rl.snapshot_key(cfg, index, parts)
    snap = rl.snapshot_path(cfg, key)
    host_of = {i: hosts[i - 1] for i in range(1, initial + 1)}
    restored, with_pq, manifest = ([], [], None) if warmup else rl.start_on_snapshot(
        snap, key, host_of, work, required=bool(cfg.get("RequireSnapshot")), pq_only=bool(stores))
    on_snapshot = sorted(set(restored) | set(with_pq))
    ctl_addr = cfg.get("ControllerAddr", f"{root}:7100")
    api_addr = cfg.get("APIAddr", f"{root}:7101")
    values = rl.system_values(cfg, ctl_addr, api_addr, index, parts, work, out_dir)
    # The files the controller makes for the nodes (a rebuild's segments) go out from here, and
    # every agent samples its node, itself and its machine for cgroups.jsonl here.
    values.update(ControllerBulkAddr=f"{root}:0", SampleInterval=cfg.get("SampleInterval", "1s"))
    rl.write_system_config(cfg, values, out_dir)
    bins = [os.path.join(gbin, "rtier-agent"), os.path.join(ebin, "rtier_node")]
    store_bins = [os.path.join(ebin, "rtier_rawstore")] if stores else []
    sync(hosts, initial, bins + [rl.experiment_config.SYSTEM_CONFIG], index, parts, gens, graph, out_dir, restored,
         with_pq, stores, store_bins)
    check_libraries(hosts, bins)
    if stores:
        check_libraries(stores, store_bins)
    drop_caches(hosts + stores)

    procs = Procs(out_dir)
    results = []
    tier = []
    try:
        # 4. controller here, then the remote raw-vector tier (the data nodes are given its
        # addresses), then the nodes in order
        procs.start("controller", [f"{gbin}/rtier-controller", "-config", rl.experiment_config.SYSTEM_CONFIG])
        api = rl.connect(api_addr, procs)
        for k, h in enumerate(stores, 1):
            name, d = f"s{k}", os.path.join(work, f"s{k}")
            line = procs.start(f"store-{name}", rl.store_command(ebin, index, parts, "0.0.0.0:0", d, k, len(stores),
                                                                 rl.store_args(cfg, node_args)),
                               wait_line="READY tcp=", host=h)
            tier.append(dict(rl.store_ready(name, h.addr, line, d), host=h))
            log(f"{name} on {h.dest} ({tier[-1]['addr']}) ready")
        if tier:
            node_args = node_args + ["--raw-remote", ",".join(t["addr"] for t in tier)]
        addrs = {}
        for i, h in enumerate(hosts, 1):
            name, node_dir = f"n{i}", os.path.join(work, f"n{i}")
            # Listening everywhere, known by the host's address: the one the others reach.
            ready = procs.start(f"node-{name}", rl.node_command(cfg, ebin, index, parts, "0.0.0.0:0", node_dir,
                                                                node_args + rl.snapshot_args(i, restored, with_pq, snap)),
                                prefix=rl.gpu_env(visible, i), wait_line="READY tcp=", host=h)
            addrs[i] = f"{h.addr}:{ready.split('=')[1]}"
            procs.start(f"agent-{name}", rl.agent_command(gbin, name, "0.0.0.0", addrs[i], node_dir, advertise=h.addr),
                        prefix=rl.gpu_env(visible, i), host=h)
            rl.wait_registered(api, name, procs)
            log(f"{name} on {h.dest} ({h.addr}) registered")
        api.close()

        if warmup:  # the initial deployment, its snapshot on the hosts, and nothing else
            st = rl.wait_deployment(cfg, Controller(api_addr, timeout=None))
            rl.take_snapshot(cfg, st, addrs, host_of, work, snap, key, procs, out_dir)
            return
        # 5. initial deployment, load, timed reconfigurations
        rl.drive(cfg, reconfigs, api_addr, gbin, gt, out_dir, procs, results, [],
                 on_deploy=(lambda st: rl.check_restored(st, manifest, on_snapshot, snap)) if on_snapshot else None)
    finally:
        # 7. clean up, then 6. results
        procs.stop()
        rl.collect_tier_stats(tier, out_dir, lambda t: t["host"].run(f"cat {shlex.quote(t['stats'])}",
                                                                     f"{t['name']}: its stats log", timeout=600))
        rl.finish(out_dir)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: run_cluster.py EXPERIMENT.json OUT_DIR")
    main(sys.argv[1], sys.argv[2])
