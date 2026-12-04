"""
Tier 0 on the real ColoredMNIST models (no retraining): true ACL vs AGL vs the ERM-referenced estimate
for every test color agreement p, plus a noise-free version of the estimate.

Every image is either 'agree' (color == label) or 'conflict', and every quantity is an average over images,
so at test agreement p:  value(p) = p * mean(agree) + (1 - p) * mean(conflict).

  true ACL         probit line of acc(p) vs ID accuracy (test labels: grading only)
  ERM-ref (real)   the estimator as used everywhere: two training points measured on env0 / env1
  noise-free       the same estimator with the two training points rebuilt from the training envs' pooled
                   GROUP means: its limit with infinite training data (needs the groups: ColoredMNIST only)
  AGL              Baek et al.: probit line of test agreement vs ID agreement over all model pairs

Run from the repo root:  python analysis/tier0_coloredmnist.py
Writes figures/tier0_coloredmnist.png and tables/tier0_coloredmnist.csv
"""
import csv

import numpy as np
from scipy.stats import norm

from core.acl import disagreement, extrapolate
from core.data import Dataset
from core.plotting import AQUA, BLUE, GREEN, INK, ORANGE, RED, plt, save, style
from core.stats import agreement_matrix, fit_line, probit

DATASET = 'ColoredMNIST per-trial vast (env2)'
TEST_P = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def image_table(ds, trial, env, split='out'):
    """Per image: correctness of every model (models, images), pool disagreement with the ERM consensus,
    and whether the color agrees with the label."""
    stack = ds.stack(ds.models, trial, env, split)
    is_erm = np.array([m['algo'] == 'ERM' for m in ds.models])
    labels = ds.labels(trial, env, split)
    return stack == labels, disagreement(stack, is_erm, ds.n_classes), ds.colors(trial, env, split) == labels, stack


def collect(ds):
    """Group means per model / per env, averaged over trials, and agreement matrices for AGL."""
    per_trial = []
    for t in ds.trials:
        out, pool = {}, {'acc_a': [], 'acc_c': [], 'c_a': [], 'c_c': [], 'n_a': [], 'n_c': []}
        for e in ds.train_envs + [ds.test_env]:
            correct, dis, agree, stack = image_table(ds, t, e)
            out[e] = dict(acc=correct.mean(1), p=agree.mean(), c=dis.mean(),
                          acc_a=correct[:, agree].mean(1), acc_c=correct[:, ~agree].mean(1),
                          c_a=dis[agree].mean(), c_c=dis[~agree].mean())
            if e == ds.test_env:
                out[e]['agr_a'] = agreement_matrix(stack[:, agree], ds.n_classes)
                out[e]['agr_c'] = agreement_matrix(stack[:, ~agree], ds.n_classes)
            else:
                out[e]['agr'] = agreement_matrix(stack, ds.n_classes)
                for k in ('acc_a', 'acc_c', 'c_a', 'c_c'):
                    pool[k].append(out[e][k])
                pool['n_a'].append(agree.sum()); pool['n_c'].append((~agree).sum())
        # training-env groups pooled over the training envs (weighted by image counts)
        weighted = lambda k, n: sum(v * w for v, w in zip(pool[k], pool[n])) / sum(pool[n])
        out['pool'] = {k: weighted(k, 'n_a' if k.endswith('_a') else 'n_c') for k in ('acc_a', 'acc_c', 'c_a', 'c_c')}
        per_trial.append(out)
    mean = lambda f: np.mean([f(o) for o in per_trial], axis=0)
    te, tr = ds.test_env, ds.train_envs
    return dict(
        id_acc=np.array([m['id_acc'] for m in ds.models]),
        train_acc=np.stack([mean(lambda o, e=e: o[e]['acc']) for e in tr], axis=1),
        c_train=np.array([mean(lambda o, e=e: o[e]['c']) for e in tr]),
        p_train=np.array([mean(lambda o, e=e: o[e]['p']) for e in tr]),
        **{f'test_{k}': mean(lambda o, k=k: o[te][k]) for k in ('acc_a', 'acc_c', 'c_a', 'c_c', 'agr_a', 'agr_c')},
        **{f'pool_{k}': mean(lambda o, k=k: o['pool'][k]) for k in ('acc_a', 'acc_c', 'c_a', 'c_c')},
        agr_id=mean(lambda o: np.mean([o[e]['agr'] for e in tr], axis=0)))


def noise_free(d, c_test):
    """Estimate with the training points rebuilt from pooled group means at the real training p's."""
    acc = np.stack([q * d['pool_acc_a'] + (1 - q) * d['pool_acc_c'] for q in d['p_train']], axis=1)
    c = [q * d['pool_c_a'] + (1 - q) * d['pool_c_c'] for q in d['p_train']]
    return extrapolate(acc, c, c_test)[0], c


def sweep(d):
    pairs = np.triu_indices(len(d['id_acc']), k=1)
    rows = []
    for p in TEST_P:
        mix = lambda k: p * d[f'test_{k}_a'] + (1 - p) * d[f'test_{k}_c']
        true, c_test = mix('acc'), mix('c')
        real, raw = extrapolate(d['train_acc'], d['c_train'], c_test)
        nf, nf_c = noise_free(d, c_test)
        agl = fit_line(d['agr_id'][pairs], mix('agr')[pairs])
        agl_est = norm.cdf(agl['slope'] * probit(d['id_acc']) + agl['intercept'])
        t = fit_line(d['id_acc'], true)
        row = dict(p=p, c_test=c_test, true_slope=t['slope'], true_R=t['R'],
                   k=(c_test - d['c_train'][0]) / (d['c_train'][1] - d['c_train'][0]),
                   k_noise_free=(c_test - nf_c[0]) / (nf_c[1] - nf_c[0]),
                   n_clipped=int(((raw <= 0) | (raw >= 1)).sum()))
        for name, est in [('real', real), ('noise_free', nf), ('agl', agl_est)]:
            s = agl['slope'] if name == 'agl' else fit_line(d['id_acc'], est)['slope']
            row.update({f'{name}_slope': s, f'{name}_slope_err': s - t['slope'],
                        f'{name}_sign_ok': (s < 0) == (t['slope'] < 0),
                        f'{name}_mae': 100 * np.mean(np.abs(est - true))})
        rows.append(row)
    return rows


def plot(rows, p_train):
    x = [r['p'] for r in rows]
    series = [('true ACL (uses labels)', 'true', INK, '-', 'o'),
              ('ERM-referenced estimate (real training envs)', 'real', BLUE, '--', 's'),
              ('ERM-referenced, noise-free training points', 'noise_free', AQUA, ':', '^'),
              ('AGL (Baek et al.)', 'agl', ORANGE, '-.', 'D')]
    panels = [('ACL slope', 'ACL slope (probit)', '{}_slope', series),
              ('Slope error  (red ring = wrong sign)', 'estimated − true slope', '{}_slope_err', series[1:]),
              ('Per-model accuracy error', 'mean |estimated − true| test accuracy (pts)', '{}_mae', series[1:])]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))
    for ax, (title, ylabel, field, ss) in zip(axes, panels):
        for label, key, color, ls, mk in ss:
            ys = [r[field.format(key)] for r in rows]
            ax.plot(x, ys, ls=ls, color=color, lw=2, marker=mk, markersize=6, label=label,
                    markerfacecolor=color if key == 'true' else 'white', markeredgewidth=1.4)
            if field == '{}_slope_err':
                bad = [(r['p'], y) for r, y in zip(rows, ys) if not r[f'{key}_sign_ok']]
                if bad:
                    ax.scatter(*zip(*bad), s=110, facecolors='none', edgecolors=RED, linewidths=1.6, zorder=5)
        if field != '{}_mae':
            ax.axhline(0, color='#999999', lw=0.8)
        for q in p_train:
            ax.axvline(q, color=GREEN, ls=':', lw=1)
        ax.axvline(0.1, color=RED, ls=':', lw=1)
        style(ax, 'test color agreement p', ylabel, title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    save(fig, 'figures/tier0_coloredmnist.png', 'ColoredMNIST, real models reweighted to every test color agreement p '
         '(green = training envs, red = real test)')


def main():
    d = collect(Dataset(DATASET))
    rows = sweep(d)
    print(f'training envs: p = {d["p_train"].round(3)}, c = {d["c_train"].round(4)} | group c pooled over training '
          f'envs: agree {d["pool_c_a"]:.4f} conflict {d["pool_c_c"]:.4f} | test env: agree {d["test_c_a"]:.4f} '
          f'conflict {d["test_c_c"]:.4f}')
    print(f'{"p":>5s} {"true":>6s} | {"real":>6s} {"err":>6s} | {"noise-free":>10s} {"err":>6s} | {"AGL":>6s} {"err":>6s}')
    for r in rows:
        print(f'{r["p"]:5.2f} {r["true_slope"]:+6.2f} | {r["real_slope"]:+6.2f} {r["real_slope_err"]:+6.2f} | '
              f'{r["noise_free_slope"]:+10.2f} {r["noise_free_slope_err"]:+6.2f} | {r["agl_slope"]:+6.2f} '
              f'{r["agl_slope_err"]:+6.2f}')
    for key in ('real', 'noise_free', 'agl'):
        print(f'  {key:10s}: correct sign {sum(r[f"{key}_sign_ok"] for r in rows)}/{len(rows)}, mean |slope error| '
              f'{np.mean([abs(r[f"{key}_slope_err"]) for r in rows]):.2f}, '
              f'mean error {np.mean([r[f"{key}_mae"] for r in rows]):.1f} pts')
    with open('tables/tier0_coloredmnist.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()}
                     for r in rows])
    plot(rows, d['p_train'])


if __name__ == '__main__':
    main()
