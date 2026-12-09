"""Graphiques statistiques : régression, ACP, Tukey, seaborn, graphiques complexes."""
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from plutovizu import Chart
from plutovizu.chart import _tukey_letters


def test_dendrogram_leaves_and_threshold(df):
    c = Chart(df).dendrogram(labels='cat', columns=['a', 'b'], color_threshold=1.5)
    assert c.linkage.shape == (len(df) - 1, 4)
    assert len(c.ax.get_xticklabels()) == len(df)


def test_regression_perfect_line():
    d = pd.DataFrame({'x': np.arange(10.0), 'y': 2 * np.arange(10.0) + 1})
    c = Chart(d).regression('x', 'y')
    assert c.regression_stats['r2'] == pytest.approx(1.0)
    assert c.regression_stats['coefs'] == pytest.approx([2, 1])


def test_regression_quadratic_has_no_pvalue(essai):
    c = Chart(essai).regression('dose', 'rendement', order=2)
    assert c.regression_stats['p'] is None and 0 < c.regression_stats['r2'] <= 1


def test_regression_too_few_points_raises():
    with pytest.raises(ValueError):
        Chart(pd.DataFrame({'x': [1, 2], 'y': [1, 2]})).regression('x', 'y', order=2)


def test_pca_biplot(essai):
    c = Chart(essai).pca_biplot(columns=['dose', 'rep', 'rendement'], group='variete')
    assert c.pca['explained_variance_ratio'].sum() == pytest.approx(1.0)
    assert list(c.pca['loadings'].index) == ['dose', 'rep', 'rendement']
    assert len(c.ax.get_legend().get_texts()) == 3


def test_mean_bar_heights_are_means(essai):
    c = Chart(essai).mean_bar('variete', 'rendement', error='ci95')
    heights = [p.get_height() for p in c.ax.patches]
    expected = essai.groupby('variete')['rendement'].mean().reindex(['V1', 'V2', 'V3'])
    assert heights == pytest.approx(expected.tolist())


def test_mean_bar_with_hue_groups(essai):
    c = Chart(essai).mean_bar('dose', 'rendement', hue='variete', points=True)
    assert len(c.ax.patches) == 4 * 3


def test_mean_bar_bad_error_raises(essai):
    with pytest.raises(ValueError):
        Chart(essai).mean_bar('variete', 'rendement', error='iqr')


def test_interaction_one_line_per_level(essai):
    c = Chart(essai).interaction('dose', 'variete', 'rendement')
    assert len(c.ax.get_legend().get_texts()) == 3


def test_qqplot(df):
    c = Chart(df).qqplot('a')
    assert len(c.ax.collections[0].get_offsets()) == len(df)


def test_ternary_points_inside_triangle():
    sol = pd.DataFrame({'sable': [70, 20, 40], 'limon': [20, 60, 40], 'argile': [10, 20, 20]})
    c = Chart(sol).ternary('sable', 'limon', 'argile')
    pts = c.ax.collections[-1].get_offsets()
    h = np.sqrt(3) / 2
    assert ((pts[:, 1] >= 0) & (pts[:, 1] <= h) & (pts[:, 0] >= 0) & (pts[:, 0] <= 1)).all()


def test_pca_arrows_inside_axes():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(20, 4)), columns=list('abcd'))
    d['d'] *= 0.01  # variable quasi indépendante → flèche longue sur un autre axe
    c = Chart(d).pca_biplot()
    (x0, x1), (y0, y1) = c.ax.get_xlim(), c.ax.get_ylim()
    for t in c.ax.texts:
        x, y = t.get_position()
        assert x0 <= x <= x1 and y0 <= y <= y1


def test_tukey_letters_separated_and_identical():
    rng = np.random.default_rng(0)
    far = [pd.Series(rng.normal(m, 0.1, 8)) for m in (10, 5, 0)]
    assert _tukey_letters(far) == ['a', 'b', 'c']
    same = [pd.Series(rng.normal(0, 1, 8)) for _ in range(3)]
    assert _tukey_letters(same) == ['a', 'a', 'a']


def test_tukey_letters_overlap():
    # A > C nettement (écart 3), B à mi-chemin (écart 1.5 non significatif) → a, ab, b
    dev = np.array([-2.0, 2.0] * 5)  # mêmes écarts dans chaque groupe : écart-type ≈ 2
    g = [pd.Series(m + dev) for m in (3.0, 1.5, 0.0)]
    assert _tukey_letters(g) == ['a', 'ab', 'b']


def test_mean_bar_letters(essai):
    c = Chart(essai).mean_bar('variete', 'rendement', letters=True)
    assert set(c.tukey_letters) == {'V1', 'V2', 'V3'}
    c2 = Chart(essai).mean_bar('dose', 'rendement', hue='variete', letters=True)
    assert len(c2.tukey_letters) == 4 * 3


@pytest.mark.parametrize('method, kwargs', [
    ('kde', dict(x='rendement', hue='variete')), ('ecdf', dict(x='rendement')),
    ('strip', dict(x='variete', y='rendement')), ('swarm', dict(x='variete', y='rendement')),
    ('boxen', dict(x='variete', y='rendement')), ('pointplot', dict(x='dose', y='rendement')),
    ('countplot', dict(x='variete')), ('residplot', dict(x='dose', y='rendement')),
])
def test_seaborn_axes_level(essai, method, kwargs):
    c = getattr(Chart(essai), method)(**kwargs)
    assert c.sns_grid is None and c.ax.has_data()


@pytest.mark.parametrize('build', [
    lambda d: Chart(d).pairplot(vars=['dose', 'rendement'], hue='variete'),
    lambda d: Chart(d).jointplot('dose', 'rendement'),
    lambda d: Chart(d).clustermap(columns=['dose', 'rep', 'rendement']),
    lambda d: Chart(d).seaborn('relplot', x='dose', y='rendement', col='variete', kind='line'),
])
def test_seaborn_figure_level(essai, build):
    c = build(essai).title('Titre').labels('x', 'y').tight_layout()
    assert c.sns_grid is not None and c.fig is c.sns_grid.figure
    assert c.fig._suptitle.get_text() == 'Titre'


def test_seaborn_unknown_raises(df):
    with pytest.raises(ValueError):
        Chart(df).seaborn('pas_une_fonction')


def test_pareto_vital_few_and_cumul():
    df = pd.DataFrame({'cause': list('ABCDE'), 'n': [50, 25, 15, 6, 4]})
    c = Chart(df).pareto('cause', 'n')
    t = c.pareto_table
    assert t['cumul'].tolist() == [50, 75, 90, 96, 100]
    assert t['classe'].tolist() == ['essentielle'] * 3 + ['secondaire'] * 2  # A+B+C franchit 80 %
    counted = Chart(pd.DataFrame({'e': list('aaab')})).pareto('e').pareto_table
    assert counted['valeur'].tolist() == [3, 1]


def test_control_chart_limits_flag_outliers():
    v = [10.0, 10.2, 9.9, 10.1, 9.8, 10.0] * 3 + [13.0, 10.1]
    c = Chart(pd.DataFrame({'lot': range(20), 'y': v})).control_chart('lot', 'y')
    lim = c.control_limits
    mr = np.abs(np.diff(v)).mean() / 1.128
    assert lim['lsc'] == pytest.approx(np.mean(v) + 3 * mr)
    assert c.control_table['hors_limites'].tolist() == [False] * 18 + [True, False]


def test_marimekko_widths_and_bland_altman():
    df = pd.DataFrame({'r': ['N', 'N', 'S'], 'c': ['a', 'b', 'a'], 'v': [30, 10, 60]})
    c = Chart(df).marimekko('r', 'c', 'v')
    assert c.marimekko_table.loc['S', 'a'] == 60
    m = pd.DataFrame({'a': [10, 12, 14, 16.0], 'b': [9, 11.5, 13, 15.5]})
    ag = Chart(m).bland_altman('a', 'b').agreement
    assert ag['biais'] == pytest.approx(0.75)
    assert ag['n'] == 4


def test_raincloud_and_seaborn_grids():
    df = pd.DataFrame({'g': ['a'] * 10 + ['b'] * 10, 'v': np.arange(20.0), 'x': np.tile(np.arange(10.0), 2)})
    Chart(df).raincloud('g', 'v')
    for c in (Chart(df).relplot('x', 'v', col='g'), Chart(df).displot('v', col='g'),
              Chart(df).catplot('g', 'v', kind='box'), Chart(df).lmplot('x', 'v', hue='g')):
        assert c.sns_grid is not None


def test_seaborn_grids_follow_figsize_and_dpi():
    df = pd.DataFrame({'g': ['a'] * 10 + ['b'] * 10, 'v': np.arange(20.0), 'x': np.tile(np.arange(10.0), 2)})
    c = Chart(df, figsize=(9, 3), dpi=150).relplot('x', 'v', col='g', height=5, aspect=2)
    assert tuple(c.fig.get_size_inches()) == (9, 3) and c.fig.dpi == 150     # figsize > height/aspect
    assert tuple(Chart(df).catplot('g', 'v', figsize=(5, 4)).fig.get_size_inches()) == (5, 4)
    assert tuple(Chart(df, figsize=(6, 6)).pairplot(['v', 'x']).fig.get_size_inches()) == (6, 6)
    assert tuple(Chart(df).displot('v', height=2, aspect=1).fig.get_size_inches()) == (2, 2)
    assert tuple(Chart(df, figsize=(7, 5)).clustermap(['v', 'x']).fig.get_size_inches()) == (7, 5)
    with tempfile.TemporaryDirectory() as d:
        Chart(df, figsize=(2, 1), dpi=50).line('x', 'v').save(os.path.join(d, 'a.png'), bbox_inches=None)
        assert plt.imread(os.path.join(d, 'a.png')).shape[:2] == (50, 100)   # save() reprend dpi
