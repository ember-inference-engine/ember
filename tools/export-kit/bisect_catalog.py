#!/usr/bin/env python3
"""Catalog-only bisect over first-parent merges, same argv, runtime 0efec052.  #2479 c137782

usage: bisect_catalog.py fi|recipes
env: PREP_DIR=<run state dir>, OFF=<official-text-v14 dir>,
     LOOP_DIR=<parent of the recipes/flashinfer/runtime checkouts>, WORK=<scratch work dir>
  fi:      flashinfer 9c2f4325cc..bb90b6df15, recipes fixed at abfacfdf; bad = 100%-util spin within 300 s.
  recipes: recipes abfacfdf..9ffe5daa, flashinfer fixed at 9c2f4325cc; bad = catalog not done in 300 s.
Known ends: base good (recipes abfacfdf + fi 9c2f4325cc: 40.9 s, c135562); tip bad (c137762 pairs a/b).
A candidate whose venv fails to build, or whose run neither completes nor matches the bad signature, is skipped
(the nearest untested merge inside the bracket is tried instead).
Each step: debug-serve venv (built serially in a background worker, the possible next steps prebuilt while the
cards run), 5 idle readings (util 0, 0 apps), then measure-before-tuning.sh with STUCK_S=300.
Writes $PREP_DIR/bisect-<kind>.jsonl (one record per tested merge) and prints BISECT lines.
exit: 0 bisect finished, 2 usage/missing env, 2 cards not idle within 30 min
"""
import datetime
import json
import os
import pathlib
import queue
import re
import shlex
import subprocess
import sys
import threading
import time

KIT_DIR = pathlib.Path(__file__).resolve().parent


def _env(name, hint):
    value = os.environ.get(name)
    if not value:
        print(f"bisect_catalog.py: set {name} to {hint}", file=sys.stderr)
        raise SystemExit(2)
    return value


PREP_DIR = _env("PREP_DIR", "the run state directory")
OFF = _env("OFF", "the official-text-v14 directory")
LOOP_DIR = _env("LOOP_DIR", "the parent of the recipes/flashinfer/runtime checkouts")
WORK = _env("WORK", "the scratch work directory")
if len(sys.argv) != 2 or sys.argv[1] not in ("fi", "recipes"):
    print("usage: bisect_catalog.py fi|recipes", file=sys.stderr)
    raise SystemExit(2)
KIND = sys.argv[1]
if KIND == "fi":
    REPO, BASE, TIP, FIXED = "flashinfer", "9c2f4325cc", "bb90b6df15", "abfacfdf"
else:
    REPO, BASE, TIP, FIXED = "recipes", "abfacfdf", "9ffe5daa", "9c2f4325cc"
STUCK_S = 300
ENVS = f"{PREP_DIR}/bisect-env"
os.makedirs(ENVS, exist_ok=True)
RECORDS = f"{PREP_DIR}/bisect-{KIND}.jsonl"


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%SZ")


def say(*a):
    print("BISECT", KIND, now(), *a, flush=True)


def sh(cmd, env=None):
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                          env={**os.environ, **(env or {})})


def git(args):
    loop = shlex.quote(LOOP_DIR)
    r = sh(f"source {loop}/build-env.sh >/dev/null 2>&1; unset GIT_INDEX_FILE; git -C {loop}/{REPO} {args}")
    if r.returncode:
        sys.exit(f"git {args}: {r.stderr}")
    return r.stdout.strip()


def script(name):
    return shlex.quote(str(KIT_DIR / name))


MERGES = []  # oldest -> newest
for line in git(f"log --reverse --first-parent --format='%H%x09%s' {BASE}..{TIP}").splitlines():
    sha, subject = line.split("\t", 1)
    m = re.search(r"\(#(\d+)\)", subject)
    MERGES.append({"sha": sha, "pr": m.group(1) if m else "?", "subject": subject})
N = len(MERGES)


def pins(i):
    sha = MERGES[i]["sha"]
    return (FIXED, sha) if KIND == "fi" else (sha, FIXED)


def env_file(i):
    return f"{ENVS}/{KIND}-{i:02d}-{MERGES[i]['sha'][:10]}.env"


def tag_of(i):
    for line in open(env_file(i)):
        if line.startswith("TAG="):
            return line.strip()[4:]


# --- serial background builder -------------------------------------------------------------------------
built = {}  # idx -> True/False
build_q: "queue.Queue[int]" = queue.Queue()
queued = set()
cv = threading.Condition()


def build(i):
    r, f = pins(i)
    e = {"CURRENT_ENV": env_file(i), "NO_FETCH": "1"}
    rp = sh(f"cd {shlex.quote(PREP_DIR)} && bash {script('repin.sh')} {shlex.quote(r)} {shlex.quote(f)}", e)
    if rp.returncode:
        return False, f"repin rc {rp.returncode}: {rp.stderr[-300:]}"
    tag = tag_of(i)
    venv, blog = f"{OFF}/venv-debug-serve-{tag}", f"{PREP_DIR}/build-venvs-bisect-{tag}.log"
    if os.path.exists(f"{venv}/bin/python") and os.path.exists(blog) and "VENVS OK" in open(blog).read():
        return True, "venv exists"
    # a build interrupted by a pause leaves a venv (build_venv.sh refuses an existing one) and a dirty fi clone
    sh(f"rm -rf {shlex.quote(venv)} {shlex.quote(OFF)}/src/flashinfer-{f[:10]}*-debug-serve-bisect-{tag[9:]}")
    b = sh(f"cd {shlex.quote(PREP_DIR)} && KINDS=debug-serve PIN_CHECK=ancestor FI_SRC_SUFFIX=bisect-{tag[9:]} "
           f"bash {script('build-venvs.sh')} > {shlex.quote(blog)} 2>&1", e)
    tail = open(blog).read().strip().splitlines()[-1:]
    return b.returncode == 0, " ".join(tail)


def builder():
    while True:
        i = build_q.get()
        t0 = time.time()
        ok, note = build(i)
        say(f"venv idx={i} {MERGES[i]['sha'][:10]} {'OK' if ok else 'FAILED'} {time.time() - t0:.0f}s {note}")
        with cv:
            built[i] = ok
            cv.notify_all()


threading.Thread(target=builder, daemon=True).start()


def want(i):
    if i is not None and i not in queued:
        queued.add(i)
        build_q.put(i)


def wait_built(i):
    want(i)
    with cv:
        while i not in built:
            cv.wait()
        return built[i]


# --- cards ------------------------------------------------------------------------------------------------
def idle_reading():
    g = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits").stdout
    a = sh("nvidia-smi --query-compute-apps=pid --format=csv,noheader").stdout.strip()
    rows = [list(map(int, x.split(","))) for x in g.strip().splitlines()]
    return not a and all(u == 0 and m <= 2 for u, m in rows)


def wait_idle(limit_s=1800):
    t0, n = time.time(), 0
    while time.time() - t0 < limit_s:
        n = n + 1 if idle_reading() else 0
        if n >= 5:
            return True
        time.sleep(2)
    return False


def variant_of(i):
    return f"bisect-{KIND}-{i:02d}-{tag_of(i)[9:]}"


def measure(i):
    variant = variant_of(i)
    sh(f"cp {shlex.quote(env_file(i))} {shlex.quote(PREP_DIR + '/current.env')}")
    if not wait_idle():
        say("ABORT: cards not idle within 30 min")
        sys.exit(2)
    t0 = time.time()
    sh(f"cd {shlex.quote(PREP_DIR)} && STUCK_S={STUCK_S} bash {script('measure-before-tuning.sh')} "
       f"{shlex.quote(variant)} 0 > /dev/null 2>&1")
    return classify(i, variant, round(time.time() - t0))


def classify(i, variant, wall_s):
    out = f"{PREP_DIR}/debug-serve-nosa-{variant}"
    txt = open(f"{out}/measure.txt").read() if os.path.exists(f"{out}/measure.txt") else ""
    log = ""
    if os.path.exists(f"{out}/export.log"):
        log = open(f"{out}/export.log", "rb").read().decode("utf-8", "replace").replace("\r", "\n")
    rec = {"idx": i, **MERGES[i], "tag": tag_of(i), "variant": variant, "wall_s": wall_s}
    m = re.search(r"\[ +OK +\] Construct graph catalog\.\s+(\d+/\d+)\s+([\d.]+)s", log)
    drain = re.search(r"cards util 0 after (\d+) s", txt)
    rec["drain_after_readings_s"] = int(drain.group(1)) if drain else None
    if "before-tuning snapshot" in txt or m:
        rec.update(result="complete", catalog=m.group(1) if m else None, catalog_s=float(m.group(2)) if m else None)
    elif "STUCK:" in txt:
        snap = re.search(r"STUCK:.*snapshot \(index,used,util,draw\): (.*)", txt).group(1)
        util = [int(u) for u in re.findall(r"(\d+) %", snap)]
        rec.update(result="spin" if util and min(util) >= 90 else "stuck-nospin", snapshot=snap)
    else:
        err = re.findall(r"(?m)^.*(?:Error|FAILED|exited before).*$", txt + "\n" + log)
        oom = re.search(r"FAILED +\] Construct graph catalog", log) and "OutOfMemoryError" in log
        rec.update(result="catalog-oom" if oom else "error", detail=" | ".join(err[-3:])[:600])
    with open(RECORDS, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def catalog_oom(rec):
    d = rec.get("detail") or ""
    return rec["result"] == "catalog-oom" or (
        rec["result"] == "error" and "Construct graph catalog" in d and "OutOfMemoryError" in d)


def verdict(rec):
    if rec["result"] == "complete":
        return "good"
    if KIND == "fi":
        return "bad" if rec["result"] == "spin" else "skip"
    # recipes: good = catalog completes; a catalog that stalls or dies out of memory never completes (c137782)
    return "bad" if rec["result"] in ("spin", "stuck-nospin") or catalog_oom(rec) else "skip"


# --- bisect -----------------------------------------------------------------------------------------------
good, bad = -1, N - 1  # -1 = base (known good); N-1 = tip (known bad)
skipped = set()


def pick(lo, hi):
    cand = [k for k in range(lo + 1, hi) if k not in skipped]
    if not cand:
        return None
    mid = (lo + hi) // 2
    return min(cand, key=lambda k: (abs(k - mid), k))


def apply(i, v):
    global good, bad
    if v == "good":
        good = max(good, i)
    elif v == "bad":
        bad = min(bad, i)
    else:
        skipped.add(i)


# resume after a pause (c137854): let in-flight builds and measurements finish, replay recorded verdicts, and
# classify finished measurement dirs that have no record yet.
while sh("pgrep -f '[b]ash build-venvs.sh|[m]easure-before-tuning.sh'").stdout.strip():
    time.sleep(10)
seen = set()
if os.path.exists(RECORDS):
    for line in open(RECORDS):
        rec = json.loads(line)
        seen.add(rec["idx"])
        apply(rec["idx"], verdict(rec))
for i in range(N):
    if i in seen or not os.path.exists(env_file(i)):
        continue
    mt = f"{PREP_DIR}/debug-serve-nosa-{variant_of(i)}/measure.txt"
    if os.path.exists(mt) and re.search(r"cards util 0 after|CARDS STILL BUSY", open(mt).read()):
        rec = classify(i, variant_of(i), None)
        apply(i, verdict(rec))
        say(f"result idx={i} {MERGES[i]['sha'][:10]} (#{MERGES[i]['pr']}) -> {verdict(rec)} ({rec['result']}) [from finished run dir]")
if seen or good >= 0 or bad < N - 1 or skipped:
    say(f"resume bracket good={good} bad={bad} skipped={sorted(skipped)}")

say(f"start {REPO} {BASE}..{TIP}: {N} first-parent merges; fixed {'recipes' if KIND == 'fi' else 'flashinfer'} {FIXED}")
while True:
    i = pick(good, bad)
    if i is None:
        break
    # prebuild the two possible next steps behind this one
    want(i)
    want(pick(good, i))
    want(pick(i, bad))
    if not wait_built(i):
        skipped.add(i)
        say(f"skip idx={i} {MERGES[i]['sha'][:10]} (#{MERGES[i]['pr']}): venv build failed")
        continue
    say(f"test idx={i}/{N - 1} {MERGES[i]['sha'][:10]} (#{MERGES[i]['pr']}) bracket good={good} bad={bad}")
    rec = measure(i)
    v = verdict(rec)
    say(f"result idx={i} {MERGES[i]['sha'][:10]} (#{MERGES[i]['pr']}) -> {v} ({rec['result']}"
        f"{', catalog ' + str(rec.get('catalog_s')) + ' s' if rec['result'] == 'complete' else ''}"
        f"{', drain ' + str(rec['drain_after_readings_s']) + ' s' if rec.get('drain_after_readings_s') else ''})")
    if v == "good":
        good = i
    elif v == "bad":
        bad = i
    else:
        skipped.add(i)
first_bad = MERGES[bad]
between = [MERGES[k]["sha"][:10] for k in range(good + 1, bad) if k in skipped]
say(f"DONE first_bad idx={bad} {first_bad['sha']} PR #{first_bad['pr']} | last_good "
    f"{'base ' + BASE if good < 0 else MERGES[good]['sha']} | untestable in between: {between or 'none'}")
say(f"DONE subject: {first_bad['subject'][:200]}")
