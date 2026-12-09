"""Thèmes plutovizu, thèmes seaborn et morethemes."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from helpers import _hex, needs_mt

import plutovizu.themes as themes_mod
from plutovizu import MORETHEMES, SEABORN, Chart, list_themes, set_theme, theme_context


@pytest.mark.parametrize('name', list_themes('plutovizu'))
def test_every_theme_renders(df, name):
    set_theme(name)
    c = (Chart(df).line('x', ['a', 'b']).title('t').labels('x', 'y')
         .grid().set_legend())
    c.fig.canvas.draw()  # valide police, cmap, etc. au rendu
    assert matplotlib.colors.same_color(c.fig.get_facecolor(),
                                        plt.rcParams['figure.facecolor'])


def test_theme_applies_to_title_and_background(df):
    c = Chart(df, theme='pluto').line('x', 'a').title('Titre')
    assert matplotlib.colors.to_hex(c.fig.get_facecolor()) == '#14123a'   # bleu nuit du logo
    assert matplotlib.colors.to_hex(c.ax.title.get_color()) == '#f7f6ff'


def test_switching_theme_resets_previous_settings():
    set_theme('editorial')             # grille horizontale seule
    set_theme('pluto')
    assert plt.rcParams['axes.grid.axis'] == 'both'
    set_theme(None)
    assert plt.rcParams['axes.facecolor'] == 'white'


def test_theme_context_is_scoped():
    before = plt.rcParams['axes.facecolor']
    with theme_context('neon'):
        assert plt.rcParams['axes.facecolor'] == '#0f0a1e'
    assert plt.rcParams['axes.facecolor'] == before


def test_chart_theme_is_local(df):
    set_theme('editorial')
    before = plt.rcParams['axes.facecolor']
    Chart(df, theme='neon').font(size=20)
    assert plt.rcParams['axes.facecolor'] == '#0f0a1e'     # actif pendant la chaîne
    c = Chart(df)                                            # graphique suivant : thème de fond
    assert matplotlib.colors.same_color(c.fig.get_facecolor(), plt.rcParams['figure.facecolor'])
    assert plt.rcParams['axes.facecolor'] == before and plt.rcParams['font.size'] != 20
    Chart(df, theme='neon').show()                           # show() rétablit aussi
    assert plt.rcParams['axes.facecolor'] == before
    Chart(df, theme='neon'); set_theme('pluto'); Chart(df)  # set_theme explicite gagne
    assert matplotlib.colors.to_hex(plt.rcParams['axes.facecolor']) != before


def test_unknown_theme_raises():
    with pytest.raises(ValueError, match='Disponibles'):
        set_theme('inexistant')


def test_every_theme_has_description():
    from plutovizu import DESCRIPTIONS
    assert set(DESCRIPTIONS) == set(list_themes())


@needs_mt
@pytest.mark.parametrize('name', sorted(MORETHEMES))
def test_every_morethemes_theme_renders(df, name, monkeypatch):
    monkeypatch.setattr(themes_mod, '_load_font', lambda theme: None)  # pas de réseau
    with theme_context(name):
        c = Chart(df).line('x', ['a', 'b']).title('t').grid().set_legend()
        c.fig.canvas.draw()


@needs_mt
def test_morethemes_listed_and_resolvable():
    assert 'wsj' in list_themes('morethemes') and 'wsj' in list_themes()
    assert 'brand' not in list_themes()
    assert set(list_themes('plutovizu')).isdisjoint(list_themes('morethemes'))


@needs_mt
def test_morethemes_font_offline_falls_back(monkeypatch):
    import pyfonts
    def offline(*a, **k):
        raise ConnectionError('pas de réseau')
    monkeypatch.setattr(pyfonts, 'load_google_font', offline)
    with pytest.warns(UserWarning, match='indisponible'):
        set_theme('wsj')
    assert plt.rcParams['font.family'] == ['sans-serif']


def test_seaborn_themes_and_context():
    assert set(list_themes('seaborn')) == set(SEABORN) and len(SEABORN) == 5
    set_theme('seaborn-darkgrid', context='poster')
    assert plt.rcParams['axes.facecolor'] == '#EAEAF2'
    assert plt.rcParams['font.size'] > 15
    set_theme('pluto')
    assert plt.rcParams['font.size'] == 10   # le contexte poster ne fuit pas
    with pytest.raises(ValueError):
        set_theme('pluto', context='cinema')


def test_prezi_theme():
    assert 'prezi' in list_themes('plutovizu')
    with theme_context('prezi'):
        assert plt.rcParams['axes.titlelocation'] == 'center'
        assert plt.rcParams['axes.titleweight'] == 'normal'


def test_import_applies_editorial_by_default():
    import subprocess
    import sys
    code = ("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
            "import plutovizu; print(plt.rcParams['axes.grid.axis'], "
            "plt.rcParams['axes.spines.left'], plutovizu.DEFAULT_THEME)")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ['y', 'False', 'editorial']   # réglages propres à editorial


def test_set_theme_without_argument_is_editorial():
    set_theme('neon')
    set_theme()
    assert plt.rcParams['axes.grid.axis'] == 'y'


@pytest.mark.parametrize('theme', ['editorial', 'neon', 'sahel'])
def test_waterfall_and_dumbbell_follow_theme(theme):
    with theme_context(theme):
        palette = [_hex(c) for c in plt.rcParams['axes.prop_cycle'].by_key()['color']]
        w = Chart(pd.DataFrame({'p': ['a', 'b'], 'v': [5, -2]})).waterfall('p', 'v')
        assert [_hex(p.get_facecolor()) for p in w.ax.patches] == palette[:2]
        d = Chart(pd.DataFrame({'k': ['x'], 'a': [1], 'b': [2]})).dumbbell('k', 'a', 'b')
        assert [_hex(col.get_facecolor()[0]) for col in d.ax.collections] == palette[:2]


@pytest.mark.parametrize('theme', ['editorial', 'pluto'])
def test_hexbin_and_heatmap_follow_theme(df, theme):
    with theme_context(theme):
        h = Chart(df).hexbin('a', 'b', gridsize=5)
        assert h.ax.collections[0].get_cmap().name == plt.rcParams['image.cmap']
        m = Chart(df).heatmap()
        im = m.ax.images[0]
        first = _hex(plt.rcParams['axes.prop_cycle'].by_key()['color'][0])
        assert _hex(im.cmap(1.0)) == first                              # r = +1 → 1re couleur
        fond = matplotlib.colors.to_rgba(plt.rcParams['axes.facecolor'])
        assert np.allclose(im.cmap(0.5), fond, atol=0.02)  # r = 0 → fond (256 paliers)
        assert im.norm.vmin == -1 and im.norm.vmax == 1
        # texte lisible : sombre sur cellule claire, blanc sur cellule foncée
        for t in m.ax.texts:
            r = float(t.get_text())
            assert t.get_color() == Chart._ink_on(im.cmap(im.norm(r)))
