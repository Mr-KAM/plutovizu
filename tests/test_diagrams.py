"""Diagrammes et infographie : Sankey, cordes, Venn, logigrammes, gaufre…"""
import os
import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from helpers import _links_df

from plutovizu import Chart


def test_circle_packing_flat_areas_proportional(cultures):
    c = Chart(cultures).circle_packing('surface', labels='culture')
    assert len(c.ax.patches) == len(cultures)
    r = {circ.ex['label']: circ.r for circ in c.circles}
    assert (r['Riz'] / r['Manioc']) ** 2 == pytest.approx(40 / 8, rel=1e-6)


def test_circle_packing_grouped(cultures):
    c = Chart(cultures).circle_packing('surface', labels='culture', group='famille', show_values=True)
    assert len(c.ax.patches) == len(cultures) + 3          # 6 cultures + 3 familles
    levels = sorted({circ.level for circ in c.circles})
    assert levels == [1, 2]


def test_circle_packing_two_levels(cultures):
    cultures['cycle'] = ['annuel'] * 5 + ['pluriannuel']
    c = Chart(cultures).circle_packing('surface', labels='culture', group=['cycle', 'famille'])
    assert sorted({circ.level for circ in c.circles}) == [1, 2, 3]


def test_circle_packing_negative_raises(cultures):
    cultures.loc[0, 'surface'] = -1
    with pytest.raises(ValueError):
        Chart(cultures).circle_packing('surface')


def test_sankey_multilevel_and_legacy():
    c = Chart(_links_df()).sankey('s', 't', 'v')
    assert len(c.sankey_table) == 5 and c.sankey_table['v'].sum() == 95
    assert len(c.ax.patches) == 5 + 5                       # 5 rubans + 5 nœuds
    old = pd.DataFrame({'flux': [100, -60, -40], 'etiquette': ['in', 'a', 'b']})
    Chart(old).sankey('flux', 'etiquette')                  # ancienne forme matplotlib


def test_chord_matrix():
    c = Chart(_links_df()).chord('s', 't', 'v')
    assert c.chord_table.loc['A', 'B'] == 30 and c.chord_table.values.sum() == 95


def test_venn_counts_bool_and_items():
    df = pd.DataFrame({'a': [True, True, False, True], 'b': [True, False, True, False],
                       'c': [False, False, False, True]})
    t = Chart(df).venn(['a', 'b', 'c']).venn_table.set_index('zone')['n']
    assert t['a'] == 1 and t['a ∩ b'] == 1 and t['b'] == 1 and t['a ∩ c'] == 1 and t.sum() == 4
    items = pd.DataFrame({'x': ['p', 'q', 'r'], 'y': ['q', 'r', None]})
    t = Chart(items).venn(['x', 'y']).venn_table.set_index('zone')['n']
    assert (t['x'], t['y'], t['x ∩ y']) == (1, 0, 2)
    with pytest.raises(ValueError):
        Chart(df).venn(['a'])


def test_flowchart_layers_back_edges_and_labels():
    df = pd.DataFrame([('Début', 'Test ?', None), ('Test ?', 'Fin', 'oui'),
                       ('Test ?', 'Début', 'non')], columns=['a', 'b', 'l'])
    c = Chart(df).flowchart('a', 'b', label='l')
    lay = c.flow_layout.set_index('noeud')['niveau']
    assert (lay['Début'], lay['Test ?'], lay['Fin']) == (0, 1, 2)   # la boucle ne compte pas
    c.fig.draw_without_rendering()
    texts = [t.get_text() for t in c.ax.texts]
    assert {'oui', 'non'} <= set(texts)
    diamond = next(t for t in c.ax.texts if t.get_text() == 'Test ?')
    assert diamond.get_bbox_patch() is not None
    lr = Chart(df).flowchart('a', 'b', direction='LR').flow_layout.set_index('noeud')
    assert lr.loc['Fin', 'x'] == 2
    with pytest.raises(ValueError):
        Chart(df).flowchart('a', 'b', direction='XY')


def test_sequence_diagram_draws_messages():
    df = pd.DataFrame([('P', 'C', 'livre', False), ('C', 'C', 'calcule', False),
                       ('C', 'P', 'paie', True)], columns=['s', 'r', 'm', 'd'])
    c = Chart(df).sequence_diagram('s', 'r', 'm', dashed='d', numbered=True)
    assert {'1. livre', '2. calcule', '3. paie'} <= {t.get_text() for t in c.ax.texts}


def test_waffle_single_and_by_x():
    df = pd.DataFrame({'g': ['a', 'b'], 'v': [30, 12]})
    c = Chart(df).waffle('g', 'v')
    assert c.waffle_table['cases'].tolist() == [30, 12]
    assert sum(len(col.get_paths()) for col in c.ax.collections) == 42
    df = pd.DataFrame({'annee': [1, 1, 2, 2], 'g': ['a', 'b', 'a', 'b'], 'v': [50, 20, 70, 0]})
    c = Chart(df).waffle('g', 'v', x='annee', unit=5, columns=5, direct_labels=True)
    t = c.waffle_table.set_index(['annee', 'g'])['cases']
    assert (t[(1, 'a')], t[(1, 'b')], t[(2, 'a')], t[(2, 'b')]) == (10, 4, 14, 0)
    assert '70' in {x.get_text() for x in c.ax.texts}                # total de l'année 2


def test_infographic_helpers():
    import matplotlib.colors as mc
    df = pd.DataFrame({'x': list('abc'), 'y': [1, 2, 3]})
    c = (Chart(df).bar('x', 'y').title('Titre').subtitle('Sous-titre').caption('Source')
         .background('#f6eee3').labels('', ''))
    assert c.ax.get_xlabel() == '' and mc.to_hex(c.fig.get_facecolor()) == '#f6eee3'
    c.fig.draw_without_rendering()
    r = c.fig.canvas.get_renderer()
    title = c.ax.title if c.ax.get_title() else c.ax._left_title
    sub = next(t for t in c.ax.texts if t.get_text() == 'Sous-titre')
    cap = next(t for t in c.ax.texts if t.get_text() == 'Source')
    assert title.get_window_extent(r).y0 >= sub.get_window_extent(r).y1 - 1   # titre au-dessus
    assert cap.get_window_extent(r).y1 <= c.ax.xaxis.get_tightbbox(r).y0 + 1  # source dessous
    with tempfile.TemporaryDirectory() as d:
        c.save(os.path.join(d, 'f.png'), dpi=20, bbox_inches=None)
        px = plt.imread(os.path.join(d, 'f.png'))[1, 1, :3]
        assert mc.to_hex(px) == '#f6eee3'                                     # fond gardé
    c = Chart(pd.DataFrame({'x': [1, 2], 'a': [1, 2], 'b': [2, 1]})).line('x', ['a', 'b'])
    c.set_legend(location='below')
    c.fig.draw_without_rendering()
    assert c.ax.get_legend().get_window_extent().y1 <= c.ax.get_window_extent().y0
