"""Gate 4: single-seed GLA smoke test (d=128, seed=0). No full queue."""
import argparse, json, time
from pathlib import Path
import torch
import torch.nn.functional as F
import benchmark_cottt as B
from _gla_model import RectGLAModel
from _gla_model import LOG_A_INIT as DEFAULT_LOG_A_INIT

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=200)
ap.add_argument('--log-a-init', type=float, default=DEFAULT_LOG_A_INIT)
ap.add_argument('--out', default=str(ROOT / 'results_gla_smoke.json'))
ap.add_argument('--init-seed', type=int, default=0,
                help='model init seed = seed + 1000*attempt; data stream stays at 10000+seed')
ap.add_argument('--seed', type=int, default=0, help='protocol seed (fixes data stream)')
ap.add_argument('--arm', default='both', choices=['both', '51x51', '104x25'])
a = ap.parse_args()

dev = torch.device('cuda' if torch.cuda.is_available() else torch.device('cpu'))
print('device', dev, 'steps', a.steps, 'log_a_init', a.log_a_init,
      'init_seed', a.init_seed, 'seed', a.seed, 'arm', a.arm, flush=True)
summary = {'steps': a.steps, 'log_a_init': a.log_a_init, 'init_seed': a.init_seed,
           'seed': a.seed, 'device': str(dev), 'arms': {}}

ARMS = [('51x51', 51, 51), ('104x25', 104, 25)]
if a.arm != 'both':
    ARMS = [r for r in ARMS if r[0] == a.arm]
for arm, dk, dv in ARMS:
    torch.manual_seed(a.init_seed)
    model = RectGLAModel(256, 128, dk, dv, C=32, window=32).to(dev)
    # allow one global b_a adjustment, applied identically to all arms
    with torch.no_grad():
        model.mem.wa2.bias.fill_(a.log_a_init)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=.1)
    gen = torch.Generator(device=dev).manual_seed(10000 + a.seed)
    losses, t0 = [], time.perf_counter()
    ok = True
    for step in range(a.steps):
        n = int(torch.randint(4, 25, (1,), device=dev, generator=gen))
        x, y = B.mqar(64, 256, n, 256, dev, gen)
        model.train(); opt.zero_grad(set_to_none=True)
        ce = F.cross_entropy(model(x, task='mqar').flatten(0, 1), y.flatten(), ignore_index=-100)
        if not torch.isfinite(ce):
            ok = False
            print(f'{arm} NONFINITE at step {step}', flush=True)
            break
        ce.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step(); sched.step()
        if (step + 1) % 50 == 0 or step == 0:
            losses.append((step + 1, float(ce.detach())))
            print(f'{arm} step={step+1:3d} ce={float(ce.detach()):.4f}', flush=True)
    elapsed = time.perf_counter() - t0
    summary['arms'][arm] = {
        'finite': ok, 'losses': losses, 'final_ce': losses[-1][1] if losses else None,
        'escaped_probe': bool(losses and losses[-1][1] <= 4.5),
        'seconds': round(elapsed, 2), 'sec_per_600': round(elapsed * 600 / a.steps, 1),
        'params': sum(p.numel() for p in model.parameters()),
        'state_bytes': B.ml_state_bytes(model, dev),
    }
    del model, opt, sched
    if dev.type == 'cuda':
        torch.cuda.empty_cache()

p = Path(a.out)
p.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print('wrote', p)
print(json.dumps(summary, indent=2))
