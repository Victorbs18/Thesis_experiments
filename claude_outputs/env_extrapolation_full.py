import sys, json, csv, random
sys.path.insert(0, r'C:\Users\Usuario\Thesis_experiments\analysis')
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.stats import spearmanr, norm, pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import CONFIGS, load_preds

ALGOS = ['ERM', 'IRM', 'VREx', 'GroupDRO', 'CORAL', 'DANN']
CHANCE = {'pacs': 1 / 7, 'acsincome': 0.5, 'coloredmnist': 0.5, 'rotatedmnist': 0.1}
NAMES = ['ColoredMNIST per-trial (env2)', 'RotatedMNIST (env5)', 'ACSIncome (env9 MI)',
         'PACS ResNet50 (env0)', 'PACS ResNet50 (env1)', 'PACS CLIP (env0)', 'PACS CLIP (env1)']
EPS = 1e-3
N_AGL_PAIRS = 1500
ROOT = r'C:\Users\Usuario\Thesis_experiments'
probit = lambda p: norm.ppf(np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS))


def line(x_acc, y_acc):
    """ACL-style line in probit space: probit(y) = slope * probit(x) + bias, plus Pearson R."""
    px, py = probit(x_acc), probit(y_acc)
    slope, bias = np.polyfit(px, py, 1)
    return slope, bias, pearsonr(px, py)[0]


def analyze(name):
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

    models = [(a, s) for a in algos for s in seeds
              if all(P(a, s, t, e) is not None for t in trials for e in range(n_envs))]
    acc = {}
    for a, s in models:
        rs = [r for r in recs if r['algorithm'] == a and r['args']['hparams_seed'] == s]
        acc[(a, s)] = {e: np.mean([r[f'env{e}_out_acc'] for r in rs]) for e in range(n_envs)}
    id_acc = np.array([np.mean([acc[m][e] for e in tr]) for m in models])
    true_ood = np.array([acc[m][te] for m in models])

    # ---- OUR METHOD -------------------------------------------------------------
    # step 1: position of every environment = mean disagreement with the majority vote (no labels)
    c = {}
    for e in range(n_envs):
        vals = []
        for t in trials:
            stack = np.stack([P(a, s, t, e) for a, s in models])
            counts = np.stack([(stack == k).sum(0) for k in range(int(stack.max()) + 1)])
            vals.append((stack != counts.argmax(0)).mean())
        c[e] = np.mean(vals)
    x_tr = np.array([c[e] for e in tr])
    # steps 2-3: per model, line probit(acc) = a + b*c through the training envs, evaluated at c(test)
    est_ours = []
    for m in models:
        b, a = np.polyfit(x_tr, probit([acc[m][e] for e in tr]), 1)
        est_ours.append(norm.cdf(a + b * c[te]))
    est_ours = np.array(est_ours)

    # ---- BASELINE: Agreement-on-the-Line (Baek et al.) --------------------------
    # fit probit(OOD agreement) = slope * probit(ID agreement) + bias over model pairs,
    # then apply that line to each model's ID accuracy.
    rng = random.Random(0)
    pairs = list(combinations(range(len(models)), 2))
    pairs = rng.sample(pairs, min(N_AGL_PAIRS, len(pairs)))
    agr_id, agr_ood = [], []
    for i, j in pairs:
        (a1, s1), (a2, s2) = models[i], models[j]
        agr_id.append(np.mean([np.mean([(P(a1, s1, t, e) == P(a2, s2, t, e)).mean() for e in tr]) for t in trials]))
        agr_ood.append(np.mean([(P(a1, s1, t, te) == P(a2, s2, t, te)).mean() for t in trials]))
    agl_slope, agl_bias, agl_r = line(agr_id, agr_ood)
    est_agl = norm.cdf(agl_slope * probit(id_acc) + agl_bias)

    healthy = id_acc >= chance + 0.25 * (np.median(id_acc) - chance)   # grading view only
    return dict(name=name, models=models, id_acc=id_acc, true=true_ood, ours=est_ours, agl=est_agl,
                healthy=healthy, c=c, te=te, agl_r=agl_r, n_tr=len(tr))


def grade(r, mask):
    ids, true = r['id_acc'][mask], r['true'][mask]
    t_slope, t_bias, t_r = line(ids, true)
    out = {'true': (t_slope, t_bias, t_r)}
    for k in ['ours', 'agl']:
        est = r[k][mask]
        e_slope, e_bias, e_r = line(ids, est)
        out[k] = dict(slope=e_slope, bias=e_bias, R=e_r, mae=np.mean(np.abs(est - true)),
                      rank=spearmanr(est, true)[0], pick=true[int(np.argmax(est))])
    out['naive_mae'] = np.mean(np.abs(ids - true))
    out['tdv'] = true[int(np.argmax(ids))]
    out['oracle'] = true.max()
    out['n'] = int(mask.sum())
    return out


results = [analyze(n) for n in NAMES]

rows = []
for r in results:
    for i, (a, s) in enumerate(r['models']):
        rows.append(dict(dataset=r['name'], algorithm=a, hparams_seed=s, failed_run=not r['healthy'][i],
                         id_acc=round(r['id_acc'][i], 4), true_ood=round(r['true'][i], 4),
                         est_ood_ours=round(r['ours'][i], 4), est_ood_agl=round(r['agl'][i], 4),
                         err_ours=round(r['ours'][i] - r['true'][i], 4), err_agl=round(r['agl'][i] - r['true'][i], 4)))
with open(ROOT + r'\ood_estimates_per_model.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

for view, maskf in [('ALL MODELS', lambda r: np.ones(len(r['true']), bool)),
                    ('WITHOUT FAILED RUNS (near chance on training envs)', lambda r: r['healthy'])]:
    print(f'\n######## {view} ########')
    print(f'{"dataset":30s} {"n":>4s} | {"TRUE slope/bias/R":>20s} | {"OURS slope/bias/R":>20s} {"MAE":>6s} {"rank":>5s} {"pick":>6s} | '
          f'{"AGL slope/bias/R":>20s} {"MAE":>6s} {"rank":>5s} {"pick":>6s} | {"MAE ID=OOD":>10s} {"TDV":>6s} {"oracle":>6s}')
    for r in results:
        g = grade(r, maskf(r))
        fmt = lambda t: f'{t[0]:+.2f}/{t[1]:+.2f}/{t[2]:+.2f}'
        o, a = g['ours'], g['agl']
        print(f'{r["name"]:30s} {g["n"]:4d} | {fmt(g["true"]):>20s} | {fmt((o["slope"], o["bias"], o["R"])):>20s} '
              f'{100*o["mae"]:5.1f}% {o["rank"]:+5.2f} {100*o["pick"]:5.1f}% | {fmt((a["slope"], a["bias"], a["R"])):>20s} '
              f'{100*a["mae"]:5.1f}% {a["rank"]:+5.2f} {100*a["pick"]:5.1f}% | {100*g["naive_mae"]:9.1f}% {100*g["tdv"]:5.1f}% {100*g["oracle"]:5.1f}%')

fig, axes = plt.subplots(2, 4, figsize=(24, 11))
for ax, r in zip(axes.flat, results):
    g = grade(r, np.ones(len(r['true']), bool))
    h = r['healthy']
    ax.scatter(100 * r['true'][h], 100 * r['ours'][h], s=16, alpha=0.7, c='tab:blue',
               label=f'ours: slope {g["ours"]["slope"]:+.2f}, MAE {100*g["ours"]["mae"]:.1f}%')
    ax.scatter(100 * r['true'][h], 100 * r['agl'][h], s=16, alpha=0.5, c='tab:orange',
               label=f'AGL: slope {g["agl"]["slope"]:+.2f}, MAE {100*g["agl"]["mae"]:.1f}%')
    ax.scatter(100 * r['true'][~h], 100 * r['ours'][~h], s=40, marker='x', c='tab:red', label='failed runs (ours)')
    ax.plot([0, 100], [0, 100], 'k:', lw=0.7)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel('true OOD accuracy (%)'); ax.set_ylabel('estimated OOD accuracy (%)')
    ax.set_title(f'{r["name"]}\ntrue ACL slope {g["true"][0]:+.2f}, R {g["true"][2]:+.2f}', fontsize=10)
    ax.legend(fontsize=7, loc='upper left')
axes.flat[-1].axis('off')
axes.flat[-1].text(0.02, 0.7,
                   'Each dot = one trained model.\n'
                   'ours: per-model line through the training envs,\n'
                   '      extended to the test env position\n'
                   '      (position = model disagreement, no labels)\n'
                   'AGL : Baek et al. agreement-on-the-line\n'
                   'red x = failed runs (near chance on train envs)\n'
                   'dotted line = perfect estimate',
                   fontsize=11, family='monospace', va='top')
plt.tight_layout()
plt.savefig(ROOT + r'\ood_estimates_per_model.png', dpi=90)
print('\nsaved ood_estimates_per_model.png and ood_estimates_per_model.csv')
