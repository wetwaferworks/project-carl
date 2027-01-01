#!/usr/bin/env python3
"""No-allocation-in-loops gate (Power of Ten, JD's Allocation Discipline).

Stage 1 (the baseline instrument): runs the campaign's direct
allocation census (gates/alloc_census.py) over the scope files and
fails if any acquiring call classified loop-body or loop-condition
is not recorded in gates/alloc-loop-remainder.txt. A recorded site
that no longer appears is shrinkage: reported, never a failure.

Stage 2 (GZ-02 supplement, Instrument Integrity P1): the lexical
census cannot see allocation inside a helper called from a loop,
allocation in a do-while condition, or allocation outside a
function's leading declaration block. The supplement closes those
three holes without touching the census:

  (a) Call-graph reachability. Every scope C file is compiled at
      -O0 -g (an analysis build: no inlining, so every direct call
      is a real call) and the call graph is read back from the
      compiled objects with nm and objdump -dlr: an edge exists
      where the compiler emitted a direct call, with its source
      line. A call site whose line falls in a lexical loop span
      (the census's own loop extents) seeds its callee as
      loop-reachable, and reachability closes over every further
      direct call. Any acquiring call in a loop-reachable function
      fails the gate, whatever its lexical class: allocation in a
      loop's dynamic extent is banned directly or indirectly.
  (b) Declaration scope. Any acquiring call the census classifies
      as "other" inside a function body (not in a loop, not in the
      leading declaration block) fails the gate. This is what
      catches the do-while-condition and out-of-block forms.

Stage 2 has no remainder mechanism: its findings are not
recordable away. If the analysis build or any instrument fails,
the gate fails closed (the GZ-01 lesson): a supplement that
cannot run certifies nothing. Known limits, stated plainly: the
graph carries direct calls only, so calls through function
pointers are outside it (the tree's dispatch is by switch, not
by pointer, by design); header-defined functions with no compiled
caller in scope (win_compat.h's gd_getline) are covered by stage 1
and check (b) but have no graph node.

Exit 0: no unrecorded loop-class sites and no stage 2 findings.
Exit 1: at least one violation or instrument failure (printed).
"""
import csv
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict, deque

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import alloc_census as ac  # noqa: E402  (the retained lexical census)

# The baseline's code-bearing scope files (18 C files plus the win_compat
# header, which carries gd_getline). Changing this list is a baseline
# amendment, not a gate edit.
# Amendment, 2027-01-01 (Prong 1 Step 4 closeout, coordinator decision
# under JD's delegation): the three grown-build production files are in
# scope (src/gen_spaces.c, src/gen_gstate.c, src/gen_grown.c), 21 C
# files plus the header. The discipline was already held in that code;
# the gate now watches it.
SCOPE = [
    "src/doom_env.c", "src/learner.c", "src/learner_u16.c", "src/main.c",
    "src/render.c", "src/gen_grown.c", "src/gen_gstate.c",
    "src/gen_spaces.c", "src/win_compat.h",
    "vendor/genesis/gen_audit.c", "vendor/genesis/gen_backward.c",
    "vendor/genesis/gen_e.c", "vendor/genesis/gen_forward.c",
    "vendor/genesis/gen_journal.c", "vendor/genesis/gen_learn.c",
    "vendor/genesis/gen_model.c", "vendor/genesis/gen_tasks.c",
    "vendor/genesis/gen_u16train.c", "vendor/genesis/gen_udec16.c",
    "tools/gnck_convert.c", "tools/gnck_eval.c", "tools/u16_check.c",
]

C_FILES = [f for f in SCOPE if f.endswith(".c")]

# The build's include set (build.sh), used for the analysis build.
# The last two entries are the Phase B library seam's flags from
# build.sh (the c-lib include path and UDEC_STATIC), required to
# compile src/gen_grown.c; no other scope file includes the library
# headers, so they are inert for the rest of the set.
INC = ["-Isrc", "-Ivendor/genesis/include", "-Ivendor/genesis",
       "-Ivendor/mjolnir/include", "-Ivendor/pchie/include",
       "-Ivendor/hs-doom/include", "-Ivendor/hs-doom/src/doom",
       "-I../../../udecimal-runtime/c-lib", "-DUDEC_STATIC"]


def key(row):
    fn = " ".join(row["function"].split())
    src = " ".join(row["source"].split())
    return "%s | %s | %s | %s" % (row["file"], fn, row["call"], src)


def stage1(rows):
    current = {}
    for r in rows:
        if r["class"] in ("loop-body", "loop-condition"):
            current[key(r)] = r
    recorded = set()
    with open(os.path.join(HERE, "alloc-loop-remainder.txt")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                recorded.add(line)
    extra = sorted(set(current) - recorded)
    gone = sorted(recorded - set(current))
    print("alloc gate: %d loop-class acquiring sites, %d recorded, "
          "%d unrecorded, %d closed since recording"
          % (len(current), len(recorded), len(extra), len(gone)))
    for k in gone:
        print("alloc gate: closed (remove from remainder): %s" % k)
    for k in extra:
        r = current[k]
        print("alloc gate: UNRECORDED loop allocation: %s:%s %s in %s"
              % (r["file"], r["line"], r["call"], r["function"]))
    return 1 if extra else 0


# ---------------- stage 2: call-graph supplement (GZ-02) ----------------

def _fn_name(text, span):
    head = text[span[0]:span[1]]
    paren = head.find("(")
    if paren >= 0:
        head = head[:paren]
    toks = [t for t in re.split(r"[\s\*]+", head.strip()) if t]
    return toks[-1] if toks else "?"


def _source_structures():
    """Per scope file: function spans (name, first line, last line)
    and loop extents as line ranges, from the census's own lexical
    machinery over the same stripped text the census classifies."""
    spans = {}
    loops = {}
    for rel in SCOPE:
        with open(os.path.join(ROOT, rel), encoding="utf-8",
                  errors="replace") as f:
            text = ac.strip_code(f.read())
        spans[rel] = [(_fn_name(text, sp), ac.line_of(text, sp[0]),
                       ac.line_of(text, sp[2]))
                      for sp in ac.func_spans(text)]
        conds, bodies = ac.loop_spans(text)
        loops[rel] = [(ac.line_of(text, a), ac.line_of(text, b))
                      for (a, b) in conds + bodies]
    return spans, loops


def _span_fn(spans, rel, line):
    best = None
    for (name, s, e) in spans.get(rel, []):
        if s <= line <= e and (best is None or s >= best[1]):
            best = (name, s, e)
    return best[0] if best else None


_LABEL_RE = re.compile(r"^[0-9a-f]+ <([^>]+)>:")
_SRC_RE = re.compile(r"^(.+):(\d+)( \(discriminator \d+\))?$")
_RELOC_RE = re.compile(
    r"^\s+[0-9a-f]+: R_X86_64_\w+\s+([A-Za-z_.$][\w.$]*)"
    r"([+-]0x[0-9a-f]+)?\s*$")
_CALL_RE = re.compile(r"^\s+[0-9a-f]+:\t.*\bcall\b")
_INSTR_RE = re.compile(r"^\s+[0-9a-f]+:\t")
_BRACKET_RE = re.compile(r"<([^>+]+)(?:\+0x[0-9a-f]+)?>")


def _object_edges(rel, obj):
    """Direct-call edges of one compiled object, read back with
    objdump -dlr: (caller function, callee symbol, source line)."""
    dump = subprocess.run(["objdump", "-dlr", obj],
                          capture_output=True, text=True)
    if dump.returncode != 0:
        raise RuntimeError("objdump failed on %s" % obj)
    edges = []
    cur_fn = None
    cur_line = None
    in_text = False
    pending = None  # (fn, line, bracket name or None)

    def flush():
        nonlocal pending
        if pending is not None:
            fn, line, bracket = pending
            if bracket and bracket != fn:
                edges.append((fn, bracket, line))
            pending = None

    for line in dump.stdout.splitlines():
        if line.startswith("Disassembly of section"):
            flush()
            sec = line.split("section", 1)[1].strip().rstrip(":")
            in_text = sec == ".text" or sec.startswith(".text.")
            cur_fn = None
            continue
        m = _LABEL_RE.match(line)
        if m and in_text:
            flush()
            cur_fn = m.group(1)
            continue
        m = _SRC_RE.match(line)
        if m and (m.group(1) == rel or m.group(1).endswith("/" + rel)):
            cur_line = int(m.group(2))
            continue
        if not in_text or cur_fn is None:
            continue
        m = _RELOC_RE.match(line)
        if m and pending is not None:
            fn, ln, _b = pending
            edges.append((fn, m.group(1), ln))
            pending = None
            continue
        if _CALL_RE.match(line):
            flush()
            bm = _BRACKET_RE.search(line)
            pending = (cur_fn, cur_line, bm.group(1) if bm else None)
            continue
        if _INSTR_RE.match(line):
            flush()
    flush()
    return edges


def stage2(rows):
    spans, loops = _source_structures()
    for r in rows:
        r["_fn"] = _span_fn(spans, r["file"], int(r["line"]))

    tmp = tempfile.mkdtemp(prefix="alloc-gate-graph-")
    try:
        defs_global = {}
        defs_local = set()
        raw_edges = []  # (rel, caller, callee symbol, line)
        for rel in C_FILES:
            obj = os.path.join(tmp, rel.replace("/", "_") + ".o")
            cmd = (["gcc", "-std=gnu11", "-O0", "-g"] + INC +
                   ["-c", rel, "-o", obj])
            comp = subprocess.run(cmd, cwd=ROOT, capture_output=True,
                                  text=True)
            if comp.returncode != 0:
                print("alloc gate: FAIL, call-graph analysis build "
                      "failed for %s; a supplement that cannot run "
                      "certifies nothing" % rel)
                print(comp.stderr)
                return 1
            nm = subprocess.run(["nm", obj], capture_output=True,
                                text=True)
            if nm.returncode != 0:
                print("alloc gate: FAIL, nm failed on the analysis "
                      "object for %s" % rel)
                return 1
            for line in nm.stdout.splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[1] in ("T", "W"):
                    defs_global.setdefault(parts[2], rel)
                elif len(parts) == 3 and parts[1] == "t":
                    defs_local.add((rel, parts[2]))
            try:
                for (caller, sym, line) in _object_edges(rel, obj):
                    raw_edges.append((rel, caller, sym, line))
            except RuntimeError as exc:
                print("alloc gate: FAIL, %s" % exc)
                return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    def resolve(rel, sym):
        if (rel, sym) in defs_local:
            return (rel, sym)
        if sym in defs_global:
            return (defs_global[sym], sym)
        return None

    def in_loop(rel, line):
        if line is None:
            return False
        return any(a <= line <= b for (a, b) in loops.get(rel, []))

    adj = defaultdict(set)
    seeds = {}
    for (rel, caller, sym, line) in raw_edges:
        target = resolve(rel, sym)
        if target is None:
            continue
        adj[(rel, caller)].add(target)
        if in_loop(rel, line):
            seeds.setdefault(target, (rel, caller, line))

    reach = set(seeds)
    dq = deque(seeds)
    while dq:
        node = dq.popleft()
        for nxt in adj.get(node, ()):
            if nxt not in reach:
                reach.add(nxt)
                dq.append(nxt)

    fail = 0
    graph_hits = 0
    for r in sorted(rows, key=lambda r: (r["file"], int(r["line"]))):
        node = (r["file"], r["_fn"]) if r["_fn"] else None
        if (r["class"] == "function-declaration" and node is not None
                and node in reach):
            wrel, wcaller, wline = seeds.get(node, (None, None, None))
            if wrel is not None:
                wit = "called from %s at %s:%s, inside a loop" % (
                    wcaller, wrel, wline)
            else:
                wit = "reachable from a loop call through the call graph"
            print("alloc gate: LOOP-REACHABLE allocation: %s:%s %s in "
                  "%s (%s)" % (r["file"], r["line"], r["call"],
                               r["_fn"], wit))
            graph_hits += 1
            fail = 1
    scope_hits = 0
    for r in sorted(rows, key=lambda r: (r["file"], int(r["line"]))):
        if r["class"] == "other" and r["_fn"]:
            print("alloc gate: allocation outside declaration scope: "
                  "%s:%s %s in %s" % (r["file"], r["line"], r["call"],
                                      r["_fn"]))
            scope_hits += 1
            fail = 1
    print("alloc gate: call-graph supplement: %d direct-call edges, "
          "%d loop-reachable functions, %d loop-reachable acquiring "
          "sites, %d out-of-scope acquiring sites"
          % (len(raw_edges), len(reach), graph_hits, scope_hits))
    return fail


def main():
    out = subprocess.run(
        [sys.executable, os.path.join(HERE, "alloc_census.py"), ROOT] + SCOPE,
        capture_output=True, text=True)
    if out.returncode != 0:
        print("alloc gate: census instrument failed")
        print(out.stderr)
        return 1
    rows = list(csv.DictReader(io.StringIO(out.stdout)))
    rc = stage1(rows)
    if stage2(rows):
        rc = 1
    if rc:
        print("alloc gate: FAIL")
        return 1
    print("alloc gate: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
