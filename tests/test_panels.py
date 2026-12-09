"""Composition de figures : Panels et Chart(panel=…)."""
import io
import os
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import SubFigure
from PIL import Image

from plutovizu import Chart, Panels, cm

DOCS = pathlib.Path(__file__).resolve().parent.parent / 'docs'


@pytest.fixture
def clim():
    return pd.DataFrame({
        'mois': list('JFMAMJJASOND'),
        'temp': [24, 26, 27, 27, 26, 25, 24, 24, 24, 25, 25, 24],
        'precip': [16, 24, 87, 117, 93, 148, 143, 216, 167, 109, 30, 33]})


def _inside(ax, panel, renderer, tol=2):
    """L'axe (zone de tracé) est-il dans les limites de son panneau ?"""
    a, p = ax.get_window_extent(renderer), panel.bbox
    return (a.x0 >= p.x0 - tol and a.x1 <= p.x1 + tol
            and a.y0 >= p.y0 - tol and a.y1 <= p.y1 + tol)


# ── construction de la grille ────────────────────────────────────────────────

def test_grid_and_indexing():
    p = Panels(2, 3)
    assert len(p) == 6 and all(isinstance(s, SubFigure) for s in p)
    assert p[0] is p[(0, 0)] and p[5] is p[(1, 2)] and p[-1] is p[5]
    with pytest.raises(IndexError):
        p[(2, 0)]
    with pytest.raises(KeyError):
        p['A']
    # taille par défaut : chaque panneau aussi grand qu'un graphique seul
    assert np.allclose(p.fig.get_size_inches(), (3 * 16 / 2.54, 2 * 10 / 2.54))


def test_mosaic_spans_and_names():
    p = Panels(mosaic='AB;AC', figsize=(8, 6))
    assert len(p) == 3
    with pytest.raises(TypeError):
        p[(0, 0)]
    p.fig.draw_without_rendering()
    a, b, c = p['A'].bbox, p['B'].bbox, p['C'].bbox
    assert a.height == pytest.approx(b.height + c.height, rel=0.05)   # A sur deux lignes
    assert b.width == pytest.approx(c.width, rel=0.01)


@pytest.mark.parametrize('mosaic', ['AB;BA', 'AB;A'])
def test_mosaic_invalid(mosaic):
    with pytest.raises(ValueError):
        Panels(mosaic=mosaic)


def test_mosaic_empty_cell():
    p = Panels(mosaic='A.;BB')
    assert len(p) == 2


def test_bad_arguments():
    with pytest.raises(ValueError):
        Panels(labels='1')
    with pytest.raises(ValueError):
        Panels(0, 2)
    with pytest.raises(TypeError):
        Chart(pd.DataFrame({'x': [1]}), panel=plt.figure())


# ── un graphique par panneau, sans déborder ──────────────────────────────────

def test_chart_draws_in_its_panel(df):
    p = Panels(1, 2)
    c = Chart(df, panel=p[1]).line('x', 'a')
    assert c.fig is p[1] and c.ax in p[1].axes
    assert p[0].axes == [] and p.charts == [c]
    assert c._root is p.fig and c._in_panel


def test_standalone_chart_unchanged(df):
    c = Chart(df)
    assert c._root is c.fig and not c._in_panel
    assert c._panels_owner is None


def test_one_chart_per_panel(df):
    p = Panels(1, 2)
    Chart(df, panel=p[0]).line('x', 'a')
    with pytest.raises(ValueError, match='déjà'):
        Chart(df, panel=p[0])


def test_figsize_ignored_in_panel_warns(df):
    p = Panels(1, 2)
    with pytest.warns(UserWarning, match='figsize'):
        Chart(df, figsize=(3, 3), panel=p[0])


def test_axes_replacing_charts_stay_in_their_panel(df):
    """radar (fig.clear), polar et 3D (axe remplacé), heatmap (barre de couleur)…"""
    p = Panels(2, 3)
    Chart(df, panel=p[0]).bar('cat', 'a')
    radar = pd.DataFrame({'g': ['A', 'B'], 'u': [3, 4], 'v': [2, 5], 'w': [4, 1]})
    Chart(radar, panel=p[1]).radar(['u', 'v', 'w'], group='g')
    Chart(df, panel=p[2]).polar('a', 'b')
    Chart(df, panel=p[3]).scatter3d('x', 'a', 'b')
    Chart(df, panel=p[4]).heatmap()
    Chart(df, panel=p[5]).line('x', 'a')
    assert len(p[0].axes) == 1                     # le radar n'a pas effacé ses voisins
    assert p[1].axes[0].name == 'polar' and p[2].axes[0].name == 'polar'
    assert p[3].axes[0].name == '3d' and len(p[4].axes) == 2   # heatmap + barre de couleur
    p.fig.draw_without_rendering()
    r = p.fig._get_renderer()
    for panel in p:
        assert all(_inside(ax, panel, r) for ax in panel.axes)


def test_multi_axes_chart_in_panel():
    sol = pd.DataFrame({'haut': [0, 20, 40], 'bas': [20, 40, 80], 'pH': [5.5, 6, 6.4],
                        'MO': [3, 1.5, 0.8], 'argile': [18, 25, 32]})
    p = Panels(1, 2)
    c = Chart(sol, panel=p[1]).soil_properties('haut', ['pH', 'MO', 'argile'], bottom='bas')
    c.title('Profil')
    assert len(p[1].axes) == 3 and p[0].axes == []
    assert p[1]._suptitle is not None and p.fig._suptitle is None   # titre du panneau seul


# ── lettres, titre, légende ───────────────────────────────────────────────────

def _letters(p):
    return [t.get_text() for panel in p for t in panel.texts]


@pytest.mark.parametrize('style, expected', [
    ('A', ['A', 'B', 'C']), ('a', ['a', 'b', 'c']), ('(a)', ['(a)', '(b)', '(c)']),
    ('A.', ['A.', 'B.', 'C.']), (None, [])])
def test_panel_letters(df, style, expected):
    p = Panels(1, 3, labels=style)
    for i in range(3):
        Chart(df, panel=p[i]).line('x', 'a')
    p.save(io.BytesIO(), dpi=30)
    assert _letters(p) == expected


def test_letters_follow_mosaic_and_skip_empty_panels(df):
    p = Panels(mosaic='XY;XZ', labels='(a)')
    Chart(df, panel=p['X']).line('x', 'a')
    Chart(df, panel=p['Z']).bar('cat', 'b')
    p.save(io.BytesIO(), dpi=30)
    assert _letters(p) == ['(x)', '(z)']
    assert not p['Y'].get_visible()                # panneau vide masqué


def test_title_and_caption(df):
    p = Panels(1, 2).title('Figure 1').caption('Source : terrain')
    Chart(df, panel=p[0]).line('x', 'a')
    assert p.fig._suptitle.get_text() == 'Figure 1'
    assert p.fig._supxlabel.get_text() == 'Source : terrain'


def test_legend_outside_stays_in_panel_without_overlap(clim):
    p = Panels(1, 2, figsize=cm(24, 9))
    c = Chart(clim, panel=p[1]).ombrothermic('mois', 'temp', 'precip')
    p.save(io.BytesIO(), dpi=60)
    r = p.fig._get_renderer()
    leg = c.ax.get_legend().get_window_extent(r)
    right = max(a.get_tightbbox(r).x1 for a in p[1].axes if a.get_legend() is None
                or a is not c.ax)
    assert leg.x0 >= right - 1                    # à droite de l'axe secondaire et de son titre
    assert leg.x1 <= p.fig.bbox.x1 + 1            # dans la figure


# ── enregistrement et affichage ──────────────────────────────────────────────

def test_save_whole_figure(df, tmp_path):
    p = Panels(1, 2, figsize=(6, 3))
    Chart(df, panel=p[0]).line('x', 'a')
    Chart(df, panel=p[1]).bar('cat', 'b')
    assert p.save(tmp_path / 'f.png', dpi=50, bbox_inches=None) is p
    assert Image.open(tmp_path / 'f.png').size == (300, 150)


def test_chart_save_in_panel_saves_whole_figure(df, tmp_path):
    p = Panels(1, 2, figsize=(6, 3))
    c = Chart(df, panel=p[0]).line('x', 'a')
    Chart(df, panel=p[1]).bar('cat', 'b')
    assert c.save(tmp_path / 'f.png', dpi=50, bbox_inches=None) is c
    assert Image.open(tmp_path / 'f.png').size == (300, 150)


def test_rounding_and_translation_applied_per_panel(df):
    p = Panels(1, 2)
    Chart(df, panel=p[0]).bar('cat', 'a').rounded(6)
    Chart(df, panel=p[1]).bar('cat', 'a').labels(xlabel='Température').translate('en')
    p.save(io.BytesIO(), dpi=30)
    from matplotlib.patches import PathPatch
    assert any(isinstance(a, PathPatch) for a in p[0].axes[0].patches)    # coins arrondis
    assert p[1].axes[0].get_xlabel() == 'Temperature'


@pytest.mark.filterwarnings('ignore:FigureCanvasAgg is non-interactive')
def test_show_closes_the_whole_figure(df):
    p = Panels(1, 2)
    Chart(df, panel=p[0]).line('x', 'a')
    num = p.fig.number
    p.show()
    assert num not in plt.get_fignums()


def test_tight_layout_and_set_style_in_panel(df):
    p = Panels(1, 2)
    Chart(df, panel=p[0]).line('x', 'a')
    c = Chart(df, panel=p[1]).tight_layout()        # sans effet, sans erreur
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        c.set_style('default')
    c.line('x', 'b')
    assert len(p[0].axes) == 1 and len(p[1].axes) == 1


def test_local_theme_colours_its_panel(df):
    p = Panels(1, 2)
    Chart(df, panel=p[0]).line('x', 'a')
    Chart(df, panel=p[1], theme='neon').line('x', 'a')
    assert p[1].get_facecolor() != p[0].get_facecolor()


def test_word_cloud_sized_to_panel():
    textes = pd.DataFrame({'t': ['riz maïs riz mil sorgho riz maïs']})
    p = Panels(1, 2, figsize=(8, 3), dpi=100)
    Chart(textes, panel=p[0]).word_cloud(text='t')
    seul = Chart(textes, figsize=(4, 3), dpi=100).word_cloud(text='t')   # même taille qu'un panneau
    w_panel = p[0].axes[0].images[0].get_array().shape[1]
    w_seul = seul.ax.images[0].get_array().shape[1]
    assert w_panel == pytest.approx(w_seul, rel=0.05)   # taille du panneau, pas de la figure


@pytest.mark.parametrize('method, kwargs', [
    ('relplot', dict(x='x', y='a')), ('pairplot', dict(vars=['a', 'b'])),
    ('clustermap', dict(columns=['a', 'b']))])
def test_figure_level_charts_refused_in_panel(df, method, kwargs):
    p = Panels(1, 2)
    with pytest.raises(ValueError, match='panneau'):
        getattr(Chart(df, panel=p[0]), method)(**kwargs)


# ── chaque graphique de la galerie dans un panneau ───────────────────────────

FIGURE_LEVEL = {'relplot', 'displot', 'catplot', 'lmplot', 'jointplot', 'pairplot', 'clustermap'}


@pytest.fixture(scope='module')
def catalogue():
    pytest.importorskip('geopandas')
    if not (DOCS / '_vignettes.py').exists():
        pytest.skip('docs/ absent (paquet source)')
    import runpy
    cwd = os.getcwd()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ns = runpy.run_path(str(DOCS / '_vignettes.py'), run_name='vignettes_test')
    finally:
        os.chdir(cwd)
    return ns['CATALOGUE']


def test_every_gallery_chart_in_a_panel(catalogue):
    """Les 121 graphiques de la galerie, chacun à côté d'un voisin qu'il ne doit pas toucher."""
    assert len(catalogue) >= 121
    voisin = pd.DataFrame({'x': [0, 1, 2], 'y': [1, 3, 2]})
    refused, failed = set(), {}
    for name, _, _, _, make in catalogue:
        p = Panels(1, 2, figsize=(12, 5))
        Chart(voisin, panel=p[0]).line('x', 'y')
        g = make.__globals__
        saved = g['C'], g['Chart']
        made = []

        def in_panel(d, *args, **kwargs):          # 1er graphique dans le panneau ; les
            made.append(d)                         # suivants (couleurs empruntées…) à part
            return Chart(d, panel=p[1]) if len(made) == 1 else Chart(d)
        g['C'] = g['Chart'] = in_panel
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                make()
                p.save(io.BytesIO(), dpi=25)
            assert len(p[0].axes) == 1, 'voisin modifié'
            p.fig.draw_without_rendering()
            r = p.fig._get_renderer()
            assert all(_inside(ax, p[1], r, tol=4) for ax in p[1].axes
                       if ax.get_visible() and not ax.get_label() == '<colorbar>'
                       and ax.name != '3d'), 'axe hors de son panneau'
        except ValueError as e:
            if name in FIGURE_LEVEL and 'panneau' in str(e):
                refused.add(name)
            else:
                failed[name] = repr(e)
        except AssertionError as e:
            failed[name] = str(e)
        finally:
            g['C'], g['Chart'] = saved
            plt.close('all')
    assert not failed, failed
    assert refused == FIGURE_LEVEL
