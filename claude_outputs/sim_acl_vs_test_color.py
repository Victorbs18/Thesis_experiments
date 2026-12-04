"""
Simulated ColoredMNIST: how does the ACL slope change with the test color agreement?

Toy model (not the real CNN runs):
  - label = digit class flipped with prob 0.25         -> shape alone is right 75% of the time
  - color agrees with the label with prob p_env         -> train envs p = 0.9, 0.8 (as in ColoredMNIST)
  - a model mixes color and shape evidence with weight alpha (1 = pure color, 0 = pure shape)
For each test color agreement p_test: true ACL slope/R over the model population, what the
direction rule predicts, and what the extrapolation (method 2) estimates.
"""
import numpy as np
from scipy.stats import norm, pearsonr, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
N = 40000
TRAIN_P = [0.9, 0.8]
TEST_P = np.round(np.arange(0.0, 1.0001, 0.05), 2)
ALPHAS = np.linspace(0.05, 0.95, 40)
EPS = 1e-3
probit = lambda p: norm.ppf(np.clip(np.asarray(p, float), EPS, 1 - EPS))


def make_env(p_color):
    digit = rng.integers(0, 2, N)
    label = digit ^ (rng.random(N) < 0.25)
    color = np.where(rng.random(N) < p_color, label, 1 - label)
    shape_evidence = rng.normal(2 * digit - 1, 1.0)
    return label, color, shape_evidence


def predict(env, alpha):
    _, color, shape = env
    return (alpha * 3.0 * (2 * color - 1) + (1 - alpha) * shape > 0).astype(int)


def acl_line(id_acc, ood_acc):
    slope, _ = np.polyfit(probit(id_acc), probit(ood_acc), 1)
    return slope, pearsonr(probit(id_acc), probit(ood_acc))[0]


train_envs = [make_env(p) for p in TRAIN_P]
train_preds = [[predict(env, a) for a in ALPHAS] for env in train_envs]
train_acc = np.array([[(pr == env[0]).mean() for pr in preds] for env, preds in zip(train_envs, train_preds)]).T
id_acc = train_acc.mean(1)


def position(preds):
    """method 2: mean disagreement with the majority vote (no labels)"""
    stack = np.stack(preds)
    majority = (stack.mean(0) > 0.5).astype(int)
    return (stack != majority).mean()


c_train = np.array([position(p) for p in train_preds])

# direction rule (uses training envs only -> same answer for every test env)
erm_like = ALPHAS >= 0.75
erm_preds = [train_preds[e][i] for e in range(2) for i in np.where(erm_like)[0]]
div = []
for i in range(len(ALPHAS)):
    d = np.mean([(train_preds[e][i] != train_preds[e][j]).mean() for e in range(2) for j in np.where(erm_like)[0]])
    div.append(d)
spread = train_acc.std(1) / (id_acc - 0.5)
rho = spearmanr(div, spread)[0]
rule_sign = -1 if rho < 0 else 1
print(f'direction rule: Spearman(divergence, spread) = {rho:+.2f} -> predicts ACL {"negative" if rule_sign < 0 else "positive"} for EVERY test env')

rows = []
ood_true_all, ood_est_all = [], []   # [test p][model]
for p in TEST_P:
    test = make_env(p)
    test_preds = [predict(test, a) for a in ALPHAS]
    ood_acc = np.array([(pr == test[0]).mean() for pr in test_preds])
    true_slope, true_r = acl_line(id_acc, ood_acc)
    c_test = position(test_preds)
    est = []
    for i in range(len(ALPHAS)):
        b, a = np.polyfit(c_train, probit(train_acc[i]), 1)
        est.append(norm.cdf(a + b * c_test))
    est_slope, _ = acl_line(id_acc, np.array(est))
    rows.append((p, true_slope, true_r, est_slope, c_test, ood_acc.max(), ood_acc[ALPHAS.argmax()]))
    ood_true_all.append(ood_acc)
    ood_est_all.append(np.array(est))
    print(f'test color agreement {p:4.2f}: true ACL slope {true_slope:+6.2f} (R {true_r:+.2f}) | '
          f'method-2 estimate {est_slope:+6.2f} | rule says {"neg" if rule_sign < 0 else "pos"} | '
          f'position c={c_test:.3f} (train {c_train[0]:.3f}, {c_train[1]:.3f})')

rows = np.array(rows)
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(rows[:, 0], rows[:, 1], 'o-', color='black', label='true ACL slope (simulated)')
ax.plot(rows[:, 0], rows[:, 3], 's--', color='tab:blue', label='method 2 estimate (extrapolation)')
ax.axhline(0, color='grey', lw=0.7)
ax.fill_between([0, 1], 0, -100 if rule_sign < 0 else 100, color='tab:orange', alpha=0.08,
                label=f'direction rule: always predicts {"negative" if rule_sign < 0 else "positive"}')
for p in TRAIN_P:
    ax.axvline(p, color='tab:green', ls=':', lw=1.2)
ax.axvline(0.1, color='tab:red', ls=':', lw=1.2)
ax.text(0.85, ax.get_ylim()[1] if False else 0, ' train envs', color='tab:green', fontsize=9, va='bottom')
ax.text(0.1, 0, ' ColoredMNIST test', color='tab:red', fontsize=9, va='bottom')
ax.set_ylim(min(rows[:, 1].min(), rows[:, 3].min()) - 0.5, max(rows[:, 1].max(), rows[:, 3].max()) + 0.5)
ax.set_xlabel('test environment: how often color agrees with the label')
ax.set_ylabel('ACL slope (probit space)')
ax.set_title('Simulated ColoredMNIST (train color agreement 90% / 80%): ACL slope vs test color agreement')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(r'C:\Users\Usuario\Thesis_experiments\figures\sim_acl_vs_test_color.png', dpi=100)
print('saved figures/sim_acl_vs_test_color.png')

# Second figure: OOD accuracy (not slope) vs test color agreement, for a few models.
# black = observed accuracy on the simulated test env, blue = method-2 estimate (no test labels)
ood_true_all = np.array(ood_true_all)
ood_est_all = np.array(ood_est_all)
show = [0, 13, 26, 39]   # alpha = 0.05 (mostly shape) ... 0.95 (mostly color)
fig, axes = plt.subplots(1, len(show), figsize=(16, 4.5), sharey=True)
for ax, i in zip(axes, show):
    ax.plot(TEST_P, ood_true_all[:, i] * 100, 'o-', color='black', label='observed OOD acc')
    ax.plot(TEST_P, ood_est_all[:, i] * 100, 's--', color='tab:blue', label='method 2 estimate')
    for p in TRAIN_P:
        ax.axvline(p, color='tab:green', ls=':', lw=1.2)
    ax.axvline(0.1, color='tab:red', ls=':', lw=1.2)
    ax.set_title(f'alpha = {ALPHAS[i]:.2f} (ID acc {id_acc[i]*100:.1f}%)')
    ax.set_xlabel('test color agreement')
    ax.grid(alpha=0.3)
axes[0].set_ylabel('OOD accuracy (%)')
axes[0].legend(fontsize=9)
fig.suptitle('Simulated ColoredMNIST: OOD accuracy vs test color agreement '
             '(alpha = weight on color; green = train envs 0.8/0.9, red = ColoredMNIST test 0.1)')
plt.tight_layout()
plt.savefig(r'C:\Users\Usuario\Thesis_experiments\figures\sim_ood_acc_vs_test_color.png', dpi=100)
print('saved figures/sim_ood_acc_vs_test_color.png')
