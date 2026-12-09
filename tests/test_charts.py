"""Graphiques de base : barres, lignes, camembert, 3D, polaire, ridgeline, bump…"""
import numpy as np
import pandas as pd
import pytest
from helpers import _links_df

from plutovizu import Chart


def test_pie_returns_self():
    d = pd.DataFrame({'val': [10, 20, 30], 'label': ['A', 'B', 'C']})
    c = Chart(d)
    assert c.pie('val', labels='label') is c


def test_bar_grouped_and_stacked():
    d = pd.DataFrame({'an': ['2019', '2020'], 'a': [1, 2], 'b': [3, 4]})
    grouped = Chart(d).bar('an', ['a', 'b'], show_values=True)
    assert len(grouped.ax.patches) == 4 and len(grouped.ax.get_legend().get_texts()) == 2
    stacked = Chart(d).bar('an', ['a', 'b'], stacked=True)
    tops = sorted(p.get_y() + p.get_height() for p in stacked.ax.patches)
    assert tops[-2:] == pytest.approx([4, 6])        # empilement a + b


def test_stem_step_band_errorbar(df):
    Chart(df).stem('x', 'a')
    Chart(df).step('x', ['a', 'b'], fill=True)
    d = df.assign(lo=df['a'] - 1, hi=df['a'] + 1)
    Chart(d).band('x', 'lo', 'hi', y='a')
    c = Chart(df).errorbar('x', 'a', yerr=0.2, group='cat', line=True)
    assert len(c.ax.get_legend().get_texts()) == df['cat'].nunique()


def test_eventplot_dates():
    d = pd.DataFrame({'date': pd.to_datetime(['2024-03-01', '2024-04-15', '2024-05-02']),
                      'variete': ['A', 'B', 'A']})
    c = Chart(d).eventplot('date', group='variete')
    assert [t.get_text() for t in c.ax.get_yticklabels()] == ['A', 'B']


def test_hist2d_and_bihistogram(df):
    Chart(df).hist2d('a', 'b', bins=5)
    d = pd.DataFrame({'age': [10, 12, 30, 35, 36, 50], 'sexe': ['F', 'H', 'F', 'H', 'H', 'F']})
    c = Chart(d).bihistogram('age', 'sexe', bins=[0, 20, 40, 60], horizontal=True)
    widths = [p.get_width() for p in c.ax.patches]
    assert sorted(widths) == [-2, -1, 0, 1, 1, 1]       # H vers la gauche, F vers la droite
    with pytest.raises(ValueError):
        Chart(df).bihistogram('a', 'cat')                # plus de deux groupes


def test_as_grid_detection(grille, points):
    assert Chart(grille)._as_grid('x', 'y', 'z')[2][0].shape == (7, 9)
    assert Chart(points)._as_grid('x', 'y', 'ph') is None


def test_contour_mesh_grid_and_scattered(grille, points):
    Chart(grille).contour('x', 'y', 'z')
    Chart(grille).mesh('x', 'y', 'z')
    Chart(points).contour('x', 'y', 'ph', show_points=True, show_mesh=True)
    Chart(points).mesh('x', 'y', 'ph', show_points=True)


def test_vector_field(grille, points):
    for kind in ('quiver', 'barbs', 'stream'):
        Chart(grille).vector_field('x', 'y', 'u', 'v', kind=kind)
    with pytest.raises(ValueError, match='grille'):
        Chart(points).vector_field('x', 'y', 'u', 'v', kind='stream')


def test_3d_charts(grille, points):
    assert Chart(points).scatter3d('x', 'y', 'ph').ax.name == '3d'
    Chart(points).line3d('x', 'y', 'ph')
    for kind in ('surface', 'wireframe'):
        Chart(grille).surface('x', 'y', 'z', kind=kind)
    Chart(points).surface('x', 'y', 'ph')                     # trisurf automatique
    d = pd.DataFrame({'v': ['A', 'A', 'B'], 's': ['s1', 's2', 's1'], 'r': [3, 4, 5]})
    c = Chart(d).bar3d('v', 's', 'r')
    assert len(c.fig.axes) == 1                               # l'ancien axe 2D est retiré


def test_timeline():
    d = pd.DataFrame({'date': pd.to_datetime(['2024-06-01', '2024-07-15', '2024-10-20']),
                      'etape': ['Semis', 'Désherbage', 'Récolte']})
    c = Chart(d).timeline('date', 'etape')
    assert [t.get_text() for t in c.ax.texts] == ['Semis', 'Désherbage', 'Récolte']


def test_confidence_ellipse_axes():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({'x': rng.normal(0, 2, 4000), 'y': rng.normal(0, 1, 4000)})
    c = Chart(d).confidence_ellipse('x', 'y', level=0.95)
    e = c.ax.patches[0]
    from scipy.stats import chi2
    k = 2 * np.sqrt(chi2.ppf(0.95, 2))
    assert max(e.width, e.height) == pytest.approx(k * 2, rel=0.05)   # écart-type 2
    assert min(e.width, e.height) == pytest.approx(k * 1, rel=0.05)   # écart-type 1


def test_donut_simple_and_nested():
    d = pd.DataFrame({'g': ['A', 'A', 'B'], 'n': ['a1', 'a2', 'b1'], 'v': [2, 3, 5]})
    simple = Chart(d).donut('v', labels='n', center_text='10')
    assert len(simple.ax.patches) == 3
    nested = Chart(d).donut('v', labels='n', group='g')
    assert len(nested.ax.patches) == 3 + 2                    # éléments + groupes


def test_polar_kinds():
    d = pd.DataFrame({'dir': ['N', 'E', 'S', 'O'] * 2, 'f': [5, 3, 2, 4, 1, 2, 1, 1],
                      'vit': ['faible'] * 4 + ['fort'] * 4})
    c = Chart(d).polar('dir', 'f', group='vit', compass=True)
    assert c.ax.name == 'polar' and len(c.ax.patches) == 8
    Chart(d).polar('dir', 'f', kind='line')
    deg = pd.DataFrame({'angle': [0, 90, 180, 270], 'r': [1, 2, 3, 4]})
    Chart(deg).polar('angle', 'r', kind='scatter')


def test_pivot_heatmap(essai):
    c = Chart(essai).pivot_heatmap('dose', 'variete', 'rendement')
    assert c.pivot_table.shape == (3, 4)


def test_radial_and_progress_bars():
    d = pd.DataFrame({'act': ['Pub', 'Lettre'], 'pct': [75, 25]})
    c = Chart(d).radial_bar('pct', labels='act')
    filled = [p for p in c.ax.patches if p.theta2 == 90]   # les rails vont de 0 à 360
    assert sorted(round(90 - p.theta1) for p in filled) == [90, 270]   # 25 % et 75 % d'un tour
    Chart(d).progress_bar(80)
    Chart(d).progress_bar('pct', labels='act')


@pytest.mark.parametrize('scale', [1e-3, 1, 50_000])
def test_ridgeline_visible_whatever_the_units(scale):
    rng = np.random.default_rng(3)
    d = pd.DataFrame({'v': np.concatenate([rng.normal(m, 0.2, 150) for m in (1, 2, 3)]) * scale,
                      'g': np.repeat(['A', 'B', 'C'], 150)})
    c = Chart(d).ridgeline('v', 'g', overlap=1.5)
    heights = []
    for poly in c.ax.collections:                      # une surface remplie par groupe
        ys = poly.get_paths()[0].vertices[:, 1]
        heights.append(ys.max() - ys.min())
    assert len(heights) == 3
    assert max(heights) == pytest.approx(1.5, rel=0.01)   # la plus haute crête = overlap lignes
    assert min(heights) > 0.5                             # toutes nettement visibles
    pos = {t.get_text(): y for t, y in zip(c.ax.get_yticklabels(), c.ax.get_yticks())}
    assert pos['A'] > pos['B'] > pos['C']              # premier groupe en haut


def test_ridgeline_needs_data():
    with pytest.raises(ValueError):
        Chart(pd.DataFrame({'v': [1.0], 'g': ['A']})).ridgeline('v', 'g')


def test_pyramid():
    pop = pd.DataFrame({'age': ['0-4', '5-9', '10+'], 'h': [5, 4, 2], 'f': [6, 4, 1]})
    c = Chart(pop).pyramid('age', 'h', 'f', show_values=True)
    widths = [p.get_width() for p in c.ax.patches]
    assert widths == [-5, -4, -2, 6, 4, 1]
    assert c.ax.xaxis.get_major_formatter()(-4, 0) == '4'
    assert [t.get_text() for t in c.ax.get_yticklabels()] == ['0-4', '5-9', '10+']
    assert {'h', 'f'} <= {t.get_text() for t in c.ax.texts}


def test_bump_ranks_keep_order(classement):
    from matplotlib.patches import PathPatch
    c = Chart(classement).bump('journee', 'rang', 'equipe')
    assert c.ranks.loc['J3'].to_dict() == {'A': 3, 'B': 1, 'C': 2}
    assert sum(isinstance(p, PathPatch) for p in c.ax.patches) == 3          # une courbe par équipe
    pts = {col.get_label(): col.get_offsets()[:, 1].tolist() for col in c.ax.collections}
    assert pts['A'] == [1, 2, 3]                                             # rang 1 conservé (pas inversé)
    assert c.ax.yaxis_inverted()
    assert [t.get_text() for t in c.ax.texts] == ['A', 'B', 'C']             # noms en bout de ligne


def test_bump_values_highlight_ordinal(classement):
    vals = classement.assign(score=lambda d: 10 - d['rang'])                 # plus fort = 1er
    c = Chart(vals).bump('journee', 'score', 'equipe', values=True, highlight=['B'], ordinal=True)
    assert c.ranks.loc['J2'].to_dict() == {'A': 2, 'B': 1, 'C': 3}
    assert [t.get_text() for t in c.ax.get_yticklabels()][:2] == ['1er', '2e']
    with pytest.raises(ValueError):
        Chart(vals).bump('journee', 'score', 'equipe', values=True, highlight=['Z'])
    with pytest.raises(ValueError):
        Chart(classement).bump('journee', 'rang', 'equipe', curve_force=2)
    with pytest.raises(ValueError):
        Chart(classement.iloc[:-1]).bump('journee', 'rang', 'equipe')       # période incomplète


def test_rounded_leaves_bump_curves(classement, tmp_path):
    c = Chart(classement).bump('journee', 'rang', 'equipe').rounded(6)
    before = [p.get_path().vertices.copy() for p in c.ax.patches]
    c.save(tmp_path / 'b.png')
    assert all(np.allclose(a, p.get_path().vertices) for a, p in zip(before, c.ax.patches))


def test_histogram_log_hue_smooth():
    d = pd.DataFrame({'p': [1, 10, 10, 100, 1000, 10000] * 5, 'g': list('aabbcc') * 5})
    c = Chart(d).histogram('p', bins=4, log=True, hue='g', order=['c', 'b', 'a'], smooth=True)
    assert c.ax.get_xscale() == 'log'
    tops = [p.get_y() + p.get_height() for p in c.ax.patches[-4:]]
    assert sum(tops) == 30 and len(c.ax.lines) == 1              # empilées : total en haut
    assert c.ax.get_legend_handles_labels()[1] == ['c', 'b', 'a']


def test_line_direct_labels_and_tick_format():
    d = pd.DataFrame({'x': range(10), 'a': range(10), 'b': [9.0] * 9 + [9.2]})
    c = Chart(d).line('x', ['a', 'b'], direct_labels=True)
    assert {t.get_text() for t in c.ax.texts} == {'a', 'b'}
    c = Chart(d).line('x', ['a', 'b'], direct_labels='end', value_format='{:.1f} %')
    ends = {t.get_text(): t.xy[1] for t in c.ax.texts}
    assert set(ends) == {'9.0 %', '9.2 %'} and abs(ends['9.2 %'] - ends['9.0 %']) > 0.2  # écartées
    c.tick_format(y='{:.0f} %')
    assert c.ax.yaxis.get_major_formatter()(5, 0) == '5 %'
    c = Chart(d).line('x', 'b', direct_labels='end', value_format=lambda v: f'{v:.1f}'.replace('.', ','))
    assert c.ax.texts[-1].get_text() == '9,2'


def test_equal_aspect_charts_fill_figsize():
    """Chord, Venn, waffle : l'axe remplit la figure au lieu d'un carré (figsize respecté)."""
    df = pd.DataFrame({'a': [True, False], 'b': [True, True], 'g': ['x', 'y'], 'v': [30, 12]})
    for c in (Chart(_links_df(), figsize=(8, 4)).chord('s', 't', 'v'),
              Chart(df, figsize=(8, 4)).venn(['a', 'b']),
              Chart(df, figsize=(8, 4)).waffle('g', 'v')):
        c.fig.canvas.draw()
        assert c.ax.get_position().width > 0.7          # carré : ~0.39


def test_stem_colormap_and_hlines():
    import matplotlib.colors as mc
    df = pd.DataFrame({'x': range(5), 'y': [-0.4, -0.1, 0.2, 0.5, 0.9]})
    c = Chart(df).stem('x', 'y', cmap=['#000080', '#ff0000'], hlines=[-0.4, 0.4, 0.8])
    pts = c.ax.collections[-1].get_facecolors()
    assert mc.to_hex(pts[0]) == '#000080' and mc.to_hex(pts[-1]) == '#ff0000'
    assert list(c.ax.get_yticks()) == [-0.4, 0.0, 0.4, 0.8]
