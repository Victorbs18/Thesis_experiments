import sys, json, csv
sys.path.insert(0, r'C:\Users\Usuario\Thesis_experiments\analysis')
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import CONFIGS, load_preds, fit_line

ALGOS = ['ERM', 'IRM', 'VREx', 'GroupDRO', 'CORAL', 'DANN']
CHANCE = {'pacs': 1 / 7, 'acsincome': 0.5, 'coloredmnist': 0.5, 'rotatedmnist': 0.1}
NAMES = ['ColoredMNIST per-trial (env2)', 'RotatedMNIST (env5)', 'ACSIncome (env9 MI)',
         'PACS ResNet50 (env0)', 'PACS ResNet50 (env1)', 'PACS CLIP (env0)', 'PACS CLIP (env1)']
DIV_THRESHOLD = 2.0
ROOT = r'C:\Users\Usuario\Thesis_experiments'


def model_rows(name):
    cfg = next(c for c in CONFIGS if c['name'] == name)
    pdir, te, n_envs = cfg['preds_dir'], cfg['test_env_idx'], cfg['n_envs']
    tr = [e for e in range(n_envs) if e != te]
    recs = json.load(open(cfg['records_path']))
    algos = [a for a in ALGOS if any(r['algorithm'] == a for r in recs)]
    seeds = sorted(set(r['args']['hparams_seed'] for r in recs))
    trials = sorted(set(r['args']['trial_seed'] for r in recs))
    chance = CHANCE[cfg['dtype']]

    @lru_cache(maxsize=None)
    def P(a, s, t, e):
        return load_preds(pdir, a, s, t, e)

    def id_dis(a, sa, b, sb):
        v = [np.mean([(P(a, sa, t, e) != P(b, sb, t, e)).mean() for e in tr])
             for t in trials if P(a, sa, t, tr[0]) is not None and P(b, sb, t, tr[0]) is not None]
        return np.mean(v) if v else np.nan

    def accs(a, s):
        rs = [r for r in recs if r['algorithm'] == a and r['args']['hparams_seed'] == s]
        per_env = np.array([[r[f'env{e}_out_acc'] for e in tr] for r in rs]).mean(0)
        above = per_env.mean() - chance
        rel = per_env.std() / above if above > 1e-6 else np.inf
        return per_env.mean(), np.mean([r[f'env{te}_out_acc'] for r in rs]), rel

    ee_id = np.nanmean([id_dis('ERM', i, 'ERM', j) for i, j in combinations(seeds, 2)])
    erm = [accs('ERM', s) for s in seeds]
    erm_rel = np.mean([a[2] for a in erm if np.isfinite(a[2])])
    rows = []
    for algo in algos:
        for s in seeds:
            others = [i for i in seeds if not (algo == 'ERM' and i == s)]
            d = np.nanmean([id_dis('ERM', i, algo, s) for i in others]) / ee_id
            id_acc, ood_acc, rel = accs(algo, s)
            rows.append(dict(algo=algo, seed=s, div=d, spread=rel / erm_rel, id_acc=id_acc, ood_acc=ood_acc))
    return [r for r in rows if np.isfinite(r['div'])], algos


def rule_pick(pool, direction):
    """Returns (model, flag)."""
    tdv = max(pool, key=lambda r: r['id_acc'])
    if direction == 'ERM-LIKE':
        return tdv, ''
    divergent = [r for r in pool if r['div'] > DIV_THRESHOLD and np.isfinite(r['spread'])]
    if not divergent:
        return tdv, 'no alternative found -> highest ID acc'
    return min(divergent, key=lambda r: r['spread']), ''


all_out, plot_data = [], []
for name in NAMES:
    rows, algos = model_rows(name)
    rho, p = spearmanr([r['div'] for r in rows], [r['spread'] for r in rows])
    acl = fit_line([r['id_acc'] for r in rows], [r['ood_acc'] for r in rows])['R']
    direction = 'UNLIKE-ERM' if rho < 0 else 'ERM-LIKE'
    ok = 'correct' if (rho < 0) == (acl < 0) else 'WRONG'
    print(f'\n=== {name} ===')
    print(f'direction statistic {rho:+.2f} (p={p:.2g}) -> {direction} | actual ACL R {acl:+.3f} ({ok})')
    print(f'  {"algorithm":10s} | {"our rule":>22s} | {"train-domain val":>22s} | {"oracle":>22s} | note')
    per_algo = []
    for algo in algos + ['ALL']:
        pool = rows if algo == 'ALL' else [r for r in rows if r['algo'] == algo]
        ours, flag = rule_pick(pool, direction)
        tdv = max(pool, key=lambda r: r['id_acc'])
        orc = max(pool, key=lambda r: r['ood_acc'])
        fmt = lambda r: (f'{r["algo"]} s{r["seed"]} {100*r["ood_acc"]:.1f}' if algo == 'ALL'
                         else f's{r["seed"]} {100*r["ood_acc"]:.1f}')
        print(f'  {algo:10s} | {fmt(ours):>22s} | {fmt(tdv):>22s} | {fmt(orc):>22s} | {flag}')
        all_out.append(dict(dataset=name, direction=direction, acl=round(acl, 3), algorithm=algo,
                            rule_model=f'{ours["algo"]} s{ours["seed"]}', rule_ood=round(ours['ood_acc'], 4),
                            tdv_model=f'{tdv["algo"]} s{tdv["seed"]}', tdv_ood=round(tdv['ood_acc'], 4),
                            oracle_model=f'{orc["algo"]} s{orc["seed"]}', oracle_ood=round(orc['ood_acc'], 4),
                            note=flag))
        per_algo.append((algo, ours['ood_acc'], tdv['ood_acc'], orc['ood_acc'], bool(flag)))
    plot_data.append((name, direction, acl, per_algo))

with open(ROOT + r'\selection_per_algo.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(all_out[0].keys()))
    w.writeheader(); w.writerows(all_out)

fig, axes = plt.subplots(2, 4, figsize=(26, 11))
for ax, (name, direction, acl, per_algo) in zip(axes.flat, plot_data):
    x = np.arange(len(per_algo)); wdt = 0.27
    ax.bar(x - wdt, [100 * a[1] for a in per_algo], wdt, label='our rule', color='tab:blue')
    ax.bar(x, [100 * a[2] for a in per_algo], wdt, label='training-domain validation', color='tab:orange')
    ax.bar(x + wdt, [100 * a[3] for a in per_algo], wdt, label='oracle (test labels)', color='lightgrey')
    for i, a in enumerate(per_algo):
        if a[4]:
            ax.text(x[i] - wdt, 100 * a[1] + 1, '*', ha='center', fontsize=14)
    ax.set_xticks(x); ax.set_xticklabels([a[0] for a in per_algo])
    lo = min(100 * min(a[1], a[2]) for a in per_algo)
    ax.set_ylim(max(0, lo - 10), 100)
    ax.set_ylabel('OOD accuracy (%)')
    ax.set_title(f'{name}\nrule direction: {direction} | actual ACL R={acl:+.2f}', fontsize=10)
    ax.legend(fontsize=7, loc='lower right')
axes.flat[-1].axis('off')
axes.flat[-1].text(0.02, 0.7,
                   'Per algorithm, one seed is selected by:\n'
                   '  our rule: ERM-like -> highest ID acc;\n'
                   '            unlike-ERM -> steadiest seed with\n'
                   '            divergence > 2 (* = none diverged,\n'
                   '            falls back to highest ID acc)\n'
                   '  training-domain validation: highest ID acc\n'
                   '  oracle: highest OOD acc (uses test labels)\n'
                   'ALL = selection over every trained model.',
                   fontsize=11, family='monospace', va='top')
plt.tight_layout()
plt.savefig(ROOT + r'\selection_per_algo.png', dpi=90)
print('\nsaved selection_per_algo.png and selection_per_algo.csv')
