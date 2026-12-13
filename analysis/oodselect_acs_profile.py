"""
Who are the people in OODSelect's negative-ACL subsets of ACSIncome-MI? Compares the raw census features
inside each cached selection (results_oodselect/acsincome_env9/selection_<k>.npz) with the whole MI test env.

MI rows are in folktables order (the census file psam_p26.csv after the ACSIncome filter); oodselect_acsincome.py
checked that this order matches the training pipeline's labels exactly.

Run from the repo root:  python analysis/oodselect_acs_profile.py
Writes tables/oodselect_acsincome_env9_profile.csv
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from core.data import ROOT

SEL_DIR = os.path.join(ROOT, 'results_oodselect', 'acsincome_env9')
OUT = os.path.join(ROOT, 'tables', 'oodselect_acsincome_env9_profile.csv')
COW = {1: 'private for-profit', 2: 'private non-profit', 3: 'local gov', 4: 'state gov', 5: 'federal gov',
       6: 'self-employed (not inc.)', 7: 'self-employed (inc.)', 8: 'family business (unpaid)'}
# 2018 ACS OCCP code ranges -> major occupation group
OCC_GROUPS = [(10, 440, 'management'), (500, 960, 'business/finance'), (1005, 1240, 'computer/math'),
              (1305, 1560, 'engineering'), (1600, 1980, 'science'), (2001, 2060, 'community/social'),
              (2100, 2180, 'legal'), (2205, 2555, 'education'), (2600, 2920, 'arts/media'),
              (3000, 3550, 'healthcare'), (3601, 3655, 'healthcare support'), (3700, 3960, 'protective'),
              (4000, 4160, 'food service'), (4200, 4255, 'cleaning/maintenance'), (4330, 4655, 'personal care'),
              (4700, 4965, 'sales'), (5000, 5940, 'office/admin'), (6005, 6130, 'farming'),
              (6200, 6950, 'construction/extraction'), (7000, 7640, 'installation/repair'),
              (7700, 8990, 'production'), (9005, 9760, 'transportation'), (9800, 9830, 'military')]


def occ_group(code):
    for lo, hi, name in OCC_GROUPS:
        if lo <= code <= hi:
            return name
    return 'other'


def load_mi():
    cols = ['AGEP', 'COW', 'SCHL', 'MAR', 'OCCP', 'POBP', 'RELP', 'WKHP', 'SEX', 'RAC1P', 'PINCP', 'PWGTP']
    df = pd.read_csv(os.path.join(ROOT, 'data', '2018', '1-Year', 'psam_p26.csv'), usecols=cols)
    df = df[(df.AGEP > 16) & (df.PINCP > 100) & (df.WKHP > 0) & (df.PWGTP >= 1)].reset_index(drop=True)
    df['label'] = (df.PINCP > 50000).astype(int)
    df['occ'] = df.OCCP.astype(int).map(occ_group)
    df['cow'] = df.COW.astype(int).map(COW)
    return df


def profile(df):
    """One column of summary statistics."""
    p = {'n': len(df), 'income >= 50k (%)': 100 * df.label.mean(), 'median income ($)': df.PINCP.median(),
         'age (mean)': df.AGEP.mean(), 'hours/week (mean)': df.WKHP.mean(),
         'bachelor or higher (%)': 100 * (df.SCHL >= 21).mean(), 'female (%)': 100 * (df.SEX == 2).mean(),
         'born in Michigan (%)': 100 * (df.POBP == 26).mean()}
    p.update({f'class: {k} (%)': 100 * v for k, v in df.cow.value_counts(normalize=True).items()})
    p.update({f'occupation: {k} (%)': 100 * v for k, v in df.occ.value_counts(normalize=True).items()})
    return p


def main():
    df = load_mi()
    cols = {'all MI': profile(df)}
    for path in sorted(glob.glob(os.path.join(SEL_DIR, 'selection_*.npz')), key=lambda p: int(re.findall(r'\d+', p)[-1])):
        k = int(re.findall(r'\d+', os.path.basename(path))[0])
        soft = np.load(path, allow_pickle=True)['soft']
        sub = df.iloc[np.argsort(-soft)[:k]]
        cols[f'subset {100 * k / len(df):.0f}% (n={k})'] = profile(sub)
        hi = sub[sub.label == 1]
        cols[f'  of which >=50k (n={len(hi)})'] = profile(hi)
    table = pd.DataFrame(cols)
    order = [r for r in table.index if not r.startswith(('class:', 'occupation:'))]
    for prefix in ('class:', 'occupation:'):
        rows = [r for r in table.index if r.startswith(prefix)]
        order += sorted(rows, key=lambda r: -np.nan_to_num(table.loc[r].iloc[1:].max()))
    table = table.loc[order]
    with pd.option_context('display.width', 250, 'display.max_rows', 100, 'display.float_format', '{:.1f}'.format):
        print(table)
    table.round(2).to_csv(OUT)
    print(f'\nsaved {OUT}')


if __name__ == '__main__':
    main()
