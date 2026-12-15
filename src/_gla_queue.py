"""GLA 45-run queue scheduler (9 arms x 5 seeds), 1200-step budget.

Each item is one _gla_run.py invocation; results land atomically in ROOT/gla_runs/.
The scheduler runs at most CONCURRENCY workers, logs live progress, and writes a
merged manifest when all are done. Resumable: finished (json+pt) pairs are skipped.
"""
import json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
PY = sys.executable
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'gla_runs'
LOG = ROOT / 'log_gla_queue.txt'
SEEDS = [0, 1, 2, 3, 4]
CONCURRENCY = 2
THREADS = '2'
STEPS = 1200

# (group, arm) -> same-seed pairing: members of a pair must share bitwise init.
ITEMS = []
for arm in ('square', 'square_ffn', 'wide'):
    ITEMS.append(('WP1a', arm))
for arm in ('square', 'square_ffn', 'wide'):
    ITEMS.append(('WP1b', arm))
for arm in ('ds', 'ds_ffn', 'hetero'):
    ITEMS.append(('WP2', arm))


def done(group, arm, seed):
    stem = RUNS / f'{group}_{arm}_seed{seed}'
    return stem.with_suffix('.json').exists() and stem.with_suffix('.pt').exists()


def launch(group, arm, seed, env, log):
    cmd = [PY, str(HERE / '_gla_run.py'), '--group', group, '--arm', arm,
           '--seed', str(seed), '--steps', str(STEPS),
           '--out-dir', str(RUNS)]
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                         env=env, cwd=str(HERE))
    print(f'launched {group}/{arm} seed={seed} pid={p.pid} {time.strftime("%H:%M:%S")}',
          flush=True)
    return group, arm, seed, p


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS,
               OPENBLAS_NUM_THREADS=THREADS)
    queue = [(g, arm, s) for (g, arm) in ITEMS for s in SEEDS if not done(g, arm, s)]
    print(f'QUEUE total={45} todo={len(queue)} steps={STEPS} concurrency={CONCURRENCY} '
          f'{time.strftime("%H:%M:%S")}', flush=True)
    t0 = time.perf_counter()
    running, completed = [], 0
    log = open(LOG, 'a', encoding='utf-8')
    while queue or running:
        while queue and len(running) < CONCURRENCY:
            g, arm, s = queue.pop(0)
            running.append(launch(g, arm, s, env, log))
        # wait on the oldest worker
        g, arm, s, p = running.pop(0)
        rc = p.wait()
        completed += 1
        print(f'[{completed}/45] {g}/{arm} seed={s} rc={rc} '
              f'elapsed={time.perf_counter()-t0:.0f}s {time.strftime("%H:%M:%S")}',
              flush=True)
    log.close()
    wall = time.perf_counter() - t0

    rows = []
    for f in sorted(RUNS.glob('*.json')):
        if '.FAILED_' in f.name:      # archived failed/restarted run, not a result
            continue
        try:
            rows.append(json.load(open(f, encoding='utf-8')))
        except Exception as e:
            print(f'WARN bad json {f.name}: {e}', flush=True)
    # De-duplicate by (group, arm, seed), keeping the escaped/restarted version.
    best = {}
    for r in rows:
        k = (r['group'], r['arm'], r['seed'])
        prev = best.get(k)
        if prev is None or (prev.get('first_escape_step') is None
                            and r.get('first_escape_step') is not None):
            best[k] = r
    rows = [best[k] for k in sorted(best)]
    merged = ROOT / 'results' / 'results_gla_45runs.json'
    payload = {
        'protocol': {'steps': STEPS, 'b_a': 2.0, 'lr': 2e-3, 'wd': 0.01,
                     'scheduler': 'OneCycleLR(pct_start=0.1)',
                     'batch': 64, 'train_length': 256, 'chunk': 32, 'window': 32,
                     'probe': 'disabled (logging-only escape step)',
                     'grid': [list(c) for c in
                              ((1024, 64), (1024, 120), (2048, 64),
                               (2048, 120), (4096, 64), (4096, 120))],
                     'device': 'cuda', 'wall_seconds': round(wall, 1),
                     'n_runs': len(rows)},
        'results': rows,
    }
    merged.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'ALL DONE wall={wall:.0f}s runs={len(rows)} wrote {merged}', flush=True)


if __name__ == '__main__':
    main()
