"""Per-state liveness for the heterogeneous dual-shape model.

The two seeds of the first run disagreed wildly (n120@1024: 76.1 vs 91.6), which
usually means one of the two states is doing all the work in one seed and both
cooperate in the other. This measures, for each state, the accuracy lost when
that state alone is ablated.
"""
import json, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_cottt as B

ROOT = Path(__file__).resolve().parents[1]
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@torch.no_grad()
def probe(model, T=1024, n=120, batch=16, seed=15003):
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    x, y = B.mqar(batch, T, n, 256, dev, gen)
    mask = y != -100
    acc = lambda: float((model(x).argmax(-1)[mask] == y[mask]).float().mean()*100)
    full = acc()
    out = {'acc': full}
    for i, m in enumerate(model.mems):
        orig = m.forward
        m.forward = lambda xx, write_limit=None: torch.zeros(xx.size(0), xx.size(1),
                                                             model.emb.embedding_dim, device=xx.device)
        out[f'no_state{i}'] = acc()
        m.forward = orig
    return out


if __name__ == '__main__':
    files = {'results_hetero_seed03.json': [0, 3],
             'results_hetero_more.json': [1, 2, 4, 5]}
    for fn, seeds in files.items():
        p = ROOT / fn
        if not p.exists(): continue
        d = json.load(open(p, encoding='utf-8'))
        for r in d['results'].get('hetero', []):
            model = B.make_hetero_model(0, dev, d=128, shapes=((51, 51), (96, 27)), C=32, window=32)
            model.load_state_dict(torch.load(r['checkpoint'], map_location=dev)['model'])
            pr = probe(model)
            print(f"seed{r['seed']}  acc={pr['acc']:6.2f}  "
                  f"no_square={pr['no_state0']:6.2f} (gain {pr['acc']-pr['no_state0']:+6.2f})  "
                  f"no_rect={pr['no_state1']:6.2f} (gain {pr['acc']-pr['no_state1']:+6.2f})", flush=True)
            del model
            if dev.type == 'cuda': torch.cuda.empty_cache()
