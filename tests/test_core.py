"""Fonctionnement général de Chart : création, méthodes chaînables, palettes,
polices, annotations, légendes, coins arrondis, enregistrement et affichage."""
import io
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from helpers import _hex

from plutovizu import Chart, get_fonts


def test_get_fonts_returns_list():
    fonts = get_fonts()
    assert isinstance(fonts, list)
    assert len(fonts) > 0


def test_get_fonts_sorted():
    fonts = get_fonts()
    assert fonts == sorted(fonts)


def test_get_fonts_pattern():
    fonts = get_fonts(pattern='arial')
    assert all('arial' in f.lower() for f in fonts)


def test_chart_init_attributes(df):
    c = Chart(df)
    assert c.data is df
    assert c.chart_type is None
    assert c.custom_palettes == {}
    assert c.current_palette is None
    assert c.fig is not None
    assert c.ax is not None


def test_line_returns_self(df):
    c = Chart(df)
    assert c.line('x', 'a') is c


def test_bar_returns_self(df):
    c = Chart(df)
    assert c.bar('cat', 'a') is c


def test_scatter_returns_self(df):
    c = Chart(df)
    assert c.scatter('x', 'a') is c


def test_histogram_returns_self(df):
    c = Chart(df)
    assert c.histogram('a') is c


def test_boxplot_returns_self(df):
    c = Chart(df)
    assert c.boxplot(['a', 'b']) is c


def test_area_returns_self(df):
    c = Chart(df)
    assert c.area('x', ['a', 'b']) is c


def test_violin_returns_self(df):
    c = Chart(df)
    assert c.violin(['a', 'b']) is c


def test_heatmap_returns_self(df):
    c = Chart(df)
    assert c.heatmap() is c


def test_title_returns_self(df):
    c = Chart(df)
    assert c.title('Mon titre') is c


def test_labels_returns_self(df):
    c = Chart(df)
    assert c.labels(xlabel='X', ylabel='Y') is c


def test_grid_returns_self(df):
    c = Chart(df)
    assert c.grid() is c


def test_tight_layout_returns_self(df):
    c = Chart(df)
    assert c.tight_layout() is c


def test_set_style_returns_self(df):
    c = Chart(df)
    assert c.set_style('default') is c


def test_set_colors_seaborn_returns_self(df):
    c = Chart(df)
    assert c.set_colors('deep') is c


def test_set_colors_list_returns_self(df):
    c = Chart(df)
    assert c.set_colors(['red', 'blue', 'green']) is c


def test_create_custom_palette_stores(df):
    c = Chart(df)
    c.create_custom_palette('test', ['#FF0000', '#00FF00', '#0000FF'])
    assert 'test' in c.custom_palettes
    assert c.custom_palettes['test'] == ['#FF0000', '#00FF00', '#0000FF']


def test_create_custom_palette_invalid_color_ignored(df):
    c = Chart(df)
    with pytest.warns(UserWarning, match='not_a_color_xyz'):
        c.create_custom_palette('p', ['red', 'not_a_color_xyz'])
    assert c.custom_palettes['p'] == ['red']


def test_create_custom_palette_no_valid_color_raises(df):
    with pytest.warns(UserWarning), pytest.raises(ValueError):
        Chart(df).create_custom_palette('p', ['not_a_color_xyz'])


def test_unknown_palette_raises(df):
    with pytest.raises(ValueError):
        Chart(df).set_colors('palette_inexistante')
    with pytest.raises(ValueError):
        Chart(df).preview_palette('palette_inexistante')
    with pytest.raises(ValueError):
        Chart.print_available_palettes(category='inexistante')


def test_gradient_invalid_color_raises(df):
    with pytest.raises(ValueError):
        Chart(df).generate_gradient_palette('g', 'pas_une_couleur', 'red')


def test_font_missing_warns(df, monkeypatch):
    def introuvable(*a, **k):  # pas de réseau dans les tests : Google Fonts « échoue »
        raise RuntimeError('absente')
    monkeypatch.setattr('plutovizu.chart.load_font', introuvable)
    with pytest.warns(UserWarning, match='introuvable'):
        Chart(df).font('Police Qui N Existe Pas')


def test_generate_gradient_palette(df):
    c = Chart(df)
    c.generate_gradient_palette('grad', 'blue', 'red', n_colors=5)
    assert 'grad' in c.custom_palettes
    assert len(c.custom_palettes['grad']) == 5


def test_get_available_palettes_keys(df):
    palettes = Chart(df).get_available_palettes()
    assert 'seaborn_qualitative' in palettes
    assert 'matplotlib_sequential' in palettes
    assert 'custom' in palettes


def test_save_writes_file_and_returns_self(df, tmp_path):
    path = str(tmp_path / 'out.png')
    c = Chart(df)
    c.line('x', 'a')
    result = c.save(path)
    assert result is c
    assert os.path.exists(path)
    assert os.path.getsize(path) > 0


@pytest.mark.filterwarnings('ignore:FigureCanvasAgg is non-interactive')
def test_show_closes_only_its_figure(df):
    other = Chart(df)
    c = Chart(df).line('x', 'a')
    c.show()
    assert not plt.fignum_exists(c.fig.number)
    assert plt.fignum_exists(other.fig.number)


def test_get_figure(df):
    c = Chart(df)
    fig, ax = c.get_figure()
    assert fig is c.fig
    assert ax is c.ax


def test_set_colors_applies_to_this_chart_only(df):
    before = plt.rcParams['axes.prop_cycle']
    c = Chart(df).set_colors(['red', 'blue']).line('x', ['a', 'b'])
    assert [_hex(l.get_color()) for l in c.ax.lines] == ['#ff0000', '#0000ff']
    assert plt.rcParams['axes.prop_cycle'] == before            # aucun effet global
    nxt = Chart(df).line('x', ['a', 'b'])
    assert _hex(nxt.ax.lines[0].get_color()) != '#ff0000'


def test_custom_and_gradient_palettes_apply_now(df):
    c = Chart(df).create_custom_palette('p', ['green', 'orange']).line('x', ['a', 'b'])
    assert [_hex(l.get_color()) for l in c.ax.lines] == [_hex('green'), _hex('orange')]
    g = Chart(df).generate_gradient_palette('g', 'black', 'white', n_colors=2).line('x', ['a', 'b'])
    assert [_hex(l.get_color()) for l in g.ax.lines] == ['#000000', '#ffffff']


def test_named_palette_feeds_new_methods(essai):
    c = Chart(essai).set_colors('Set2').mean_bar('variete', 'rendement')
    import seaborn as sns
    assert _hex(c.ax.patches[0].get_facecolor()) == _hex(sns.color_palette('Set2')[0])


def test_bundled_fonts_and_defaults(df):
    from matplotlib import font_manager as fm

    import plutovizu
    assert {f.name for f in fm.fontManager.ttflist} >= {'Fira Sans', 'Inter'}
    assert fm.findfont(fm.FontProperties(family=['sans-serif'])).endswith('FiraSans-Regular.ttf')
    assert plutovizu.load_font('Inter', 'semibold').get_file().endswith('Inter-SemiBold.ttf')
    assert plutovizu.load_font('Fira Sans', 'bold', italic=True).get_file().endswith('FiraSans-BoldItalic.ttf')
    assert Chart(df).fig.get_size_inches() * 2.54 == pytest.approx([16, 10])
    assert plutovizu.cm(20, 12) == pytest.approx((20 / 2.54, 12 / 2.54))


def test_annotation_and_arrow(df):
    from matplotlib.patches import FancyArrowPatch
    c = (Chart(df).line('x', 'a')
         .annotation('Pic', xy=(5, 0.5), xytext=(2, 1.5))
         .arrow((0.1, 0.9), (0.3, 0.6), coords='axes')
         .arrow((0.1, 0.1), (0.2, 0.2), coords='figure'))
    assert [t.get_text() for t in c.ax.texts] == ['Pic']
    assert c.ax.texts[0].get_ha() == 'right'          # flèche vers la droite : texte qui finit au départ
    assert sum(isinstance(p, FancyArrowPatch) for p in c.ax.patches) == 2
    assert any(isinstance(p, FancyArrowPatch) for p in c.fig.patches)
    with pytest.raises(ValueError):
        Chart(df).arrow((0, 0), (1, 1), coords='pixels')


def test_rounded_corners_bars_and_pie(df, tmp_path):
    from matplotlib.patches import PathPatch, Rectangle
    c = Chart(df).bar('cat', 'b').rounded(8)
    n = len([p for p in c.ax.patches if isinstance(p, Rectangle)])
    c.save(tmp_path / 'b.png')
    paths = [p for p in c.ax.patches if isinstance(p, PathPatch)]
    assert len(paths) == n and not any(isinstance(p, Rectangle) for p in c.ax.patches)
    assert any(code == 3 for p in paths for code in p.get_path().codes)   # courbes (CURVE3)
    # les coins restent dans la barre d'origine (pas de débordement)
    parts = pd.DataFrame({'v': [40, 30, 30]})
    pie = Chart(parts).pie('v').rounded(6)
    pie.save(tmp_path / 'p.png')
    assert all(isinstance(p, PathPatch) for p in pie.ax.patches)
    with pytest.raises(ValueError):
        Chart(df).rounded(-1)


def test_round_path_keeps_shape():
    from matplotlib.path import Path

    from plutovizu.chart import _round_path
    square = Path([(0, 0), (100, 0), (100, 50), (0, 50), (0, 0)], closed=True)
    r = _round_path(square, 10)
    v = r.vertices
    assert v[:, 0].min() >= -1e-9 and v[:, 0].max() <= 100 + 1e-9 and v[:, 1].max() <= 50 + 1e-9
    assert (r.codes == Path.CURVE3).sum() == 8                    # 4 coins × (contrôle + fin)
    assert not r.contains_point((0.5, 0.5))                       # coin effectivement arrondi
    assert r.contains_point((50, 25))
    assert _round_path(Path([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)], closed=True), 0.4) is not None


def test_save_defaults_400dpi_and_format_from_extension(df, tmp_path):
    import matplotlib as mpl
    from PIL import Image
    assert mpl.rcParams['savefig.dpi'] == 400                     # thème : plt.savefig aussi
    Chart(df).line('x', 'a').save(tmp_path / 'g.png', bbox_inches=None)
    with Image.open(tmp_path / 'g.png') as im:
        assert im.size == (int(16 / 2.54 * 400), int(10 / 2.54 * 400))   # 16 × 10 cm à 400 dpi
    Chart(df).line('x', 'a').save(tmp_path / 'g.pdf')
    assert (tmp_path / 'g.pdf').read_bytes()[:4] == b'%PDF'


def test_default_rounding_8_points(df, tmp_path):
    from matplotlib.patches import PathPatch, Rectangle
    assert Chart.default_round == 8
    c = Chart(df).bar('cat', 'b')
    c.save(tmp_path / 'a.png')                                    # arrondi par défaut
    assert all(isinstance(p, PathPatch) for p in c.ax.patches)
    sharp = Chart(df).bar('cat', 'b').rounded(0)                   # coins vifs pour ce graphique
    sharp.save(tmp_path / 'b.png')
    assert all(isinstance(p, Rectangle) for p in sharp.ax.patches)
    prof = pd.DataFrame({'haut': [0, 20], 'bas': [20, 50], 'horizon': ['A', 'B']})
    sp = Chart(prof).soil_profile('haut', 'bas', 'horizon')        # formes jointives : pas d'arrondi
    sp.save(tmp_path / 'c.png')
    assert all(isinstance(p, Rectangle) for p in sp.ax.patches)
    try:
        Chart.default_round = 0                                    # désactivé pour la session
        off = Chart(df).bar('cat', 'b')
        off.save(tmp_path / 'd.png')
        assert all(isinstance(p, Rectangle) for p in off.ax.patches)
    finally:
        Chart.default_round = 8


def test_pypalettes_integration(df):
    from plutovizu import pypalette
    c = Chart(df).set_colors('Cross')
    assert c.current_palette[0] == '#c969a1'
    pals = c.get_available_palettes()
    assert 'Cross' in pals['pypalettes_qualitative'] and len(pals['pypalettes_sequential']) > 50
    c.preview_palette('Hiroshige')
    cmap = pypalette('Hiroshige', continuous=True)
    assert 'Hiroshige' in matplotlib.colormaps and cmap.N > 9
    with pytest.raises(ValueError):
        Chart(df).set_colors('PaletteQuiNExistePas')
    with pytest.raises(ValueError):
        pypalette('PaletteQuiNExistePas')


def test_legend_handles_rounded():
    from matplotlib.patches import FancyBboxPatch, Rectangle
    df = pd.DataFrame({'r': ['A', 'B'], 'x': [3, 5], 'y': [4, 1]})
    c = Chart(df).bar('r', ['x', 'y'])
    c._apply_rounding()
    assert all(isinstance(h, FancyBboxPatch) for h in c.ax.get_legend().legend_handles)
    c0 = Chart(df).bar('r', ['x', 'y']).rounded(0)
    c0._apply_rounding()
    assert all(type(h) is Rectangle for h in c0.ax.get_legend().legend_handles)


def test_ombrothermic_and_gantt_follow_palette():
    import matplotlib.colors as mc
    pal = ['#2a9d8f', '#e76f51', '#264653']
    d = pd.DataFrame({'m': list('JFMAMJJASOND'), 't': [8, 9, 12, 15, 19, 24, 27, 27, 23, 18, 12, 9],
                      'p': [70, 60, 55, 45, 30, 12, 4, 8, 35, 70, 85, 80]})
    c = Chart(d).set_colors(pal).ombrothermic('m', 't', 'p')
    assert mc.to_hex(c.ax.lines[0].get_color()) == pal[1]                 # température
    assert mc.to_hex(c.ax2.patches[0].get_facecolor()) == pal[0]          # précipitations
    assert len(c.ax2.patches) == 12                                       # mois répétés : 12 barres
    dry = [col for col in c.ax2.collections if col.get_hatch()]
    assert len(dry) == 5 and mc.to_hex(dry[0].get_edgecolor()[0]) == pal[1]   # mai → sept. hachurés
    c = Chart(d).ombrothermic('m', 't', 'p').set_colors(pal)                # set_colors APRÈS
    assert mc.to_hex(c.ax.lines[0].get_color()) == pal[1]
    assert mc.to_hex(c.ax2.patches[0].get_facecolor()) == pal[0]
    assert c.ax2.patches[0].get_facecolor()[3] == pytest.approx(0.6)      # transparence gardée
    dry = [col for col in c.ax2.collections if col.get_hatch()]
    assert mc.to_hex(dry[0].get_edgecolor()[0]) == pal[1]
    assert mc.to_hex(c.ax.yaxis.label.get_color()) == pal[1]
    g = pd.DataFrame({'t': ['a', 'b', 'c'], 'd': ['2024-01-01'] * 3, 'f': ['2024-01-05'] * 3,
                      'e': ['x', 'y', 'x']})
    c = Chart(g).set_colors(pal).gantt('t', 'd', 'f', group='e')
    leg = c.ax.legend()
    assert [mc.to_hex(h.get_facecolor()) for h in leg.legend_handles] == pal[:2]
    assert [mc.to_hex(p.get_facecolor()) for p in c.ax.patches] == [pal[0], pal[0], pal[1]]


def test_legend_moved_outside_axes():
    df = pd.DataFrame({'x': np.arange(10), 'a': np.arange(10.0), 'b': np.arange(10.0)[::-1]})
    for tight in (False, True):
        c = Chart(df).line('x', ['a', 'b'])
        c.ax.legend(loc='center')                       # en plein milieu du graphique
        if tight:
            c.tight_layout()
        c._legends_outside()
        r = c.fig._get_renderer()
        leg = c.ax.get_legend().get_window_extent(r).padded(-1)
        assert not any(leg.overlaps(a.get_window_extent(r)) for a in c.fig.axes)
        assert leg.x1 <= c.fig.bbox.x1                    # et visible en entier


def test_font_applies_to_existing_texts():
    c = Chart(pd.DataFrame({'x': [1, 2], 'y': [1, 2]})).line('x', 'y').title('T')
    c.font('Inter')
    assert 'Inter' in c.ax.xaxis.label.get_fontfamily()
    c.fig.draw_without_rendering()
    assert 'Inter' in c.ax.get_xticklabels()[0].get_fontfamily()


@pytest.mark.parametrize('size', [None, (3.4, 3.4)])
def test_wide_legend_never_squashes_the_chart(size):
    """Une légende plus large que la figure ne doit pas écraser le graphique (bug corrigé :
    radial_bar, likert, critical_path, exchange_complex tombaient à moins de 1 % de largeur)."""
    av = pd.DataFrame({'activite': ['Formation', 'Distribution des semences', 'Suivi des parcelles'],
                       'pct': [85, 60, 35]})
    c = Chart(av, figsize=size).radial_bar('pct', labels='activite')
    c.save(io.BytesIO(), dpi=40)
    assert c.ax.get_position().width > 0.3
