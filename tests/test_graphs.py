"""Graphes et recherche opérationnelle : chemins, arbres, flots, PERT, TSP."""
import pandas as pd
import pytest

from plutovizu import Chart


def test_shortest_path_dijkstra(pistes):
    c = Chart(pistes).shortest_path('de', 'vers', 'A', 'D', weight='km')
    assert c.path == ['A', 'C', 'B', 'D'] and c.path_length == 8
    # orienté : D → A impossible
    from plutovizu import shortest_path
    with pytest.raises(ValueError):
        shortest_path(pistes, 'de', 'vers', 'D', 'A', weight='km', directed=True)
    with pytest.raises(ValueError):
        shortest_path(pistes, 'de', 'vers', 'A', 'Z')


def test_spanning_tree_total(pistes):
    c = Chart(pistes).spanning_tree('de', 'vers', weight='km')
    assert c.tree_weight == 8 and len(c.tree) == 3                   # 1 + 2 + 5


def test_max_flow_value_and_conservation():
    net = pd.DataFrame([('s', 'a', 3), ('s', 'b', 2), ('a', 'b', 1), ('a', 't', 2), ('b', 't', 3)],
                       columns=['de', 'vers', 'cap'])
    c = Chart(net).max_flow('de', 'vers', 'cap', 's', 't')
    assert c.flow_value == 5
    f = c.flow
    assert (f['flux'] <= f['cap'] + 1e-9).all()
    inflow_b = f.loc[f['vers'] == 'b', 'flux'].sum()
    assert inflow_b == pytest.approx(f.loc[f['de'] == 'b', 'flux'].sum())   # conservation
    dec = Chart(net.assign(cap=net['cap'] / 2)).max_flow('de', 'vers', 'cap', 's', 't')
    assert dec.flow_value == pytest.approx(2.5)                            # capacités décimales


def test_critical_path_schedule():
    t = pd.DataFrame({'t': ['A', 'B', 'C', 'D'], 'd': [3, 2, 4, 1], 'p': ['', 'A', 'A', 'B; C']})
    c = Chart(t).critical_path('t', 'd', 'p')
    s = c.schedule
    assert c.project_duration == 8
    assert s['critique'].to_dict() == {'A': True, 'B': False, 'C': True, 'D': True}
    assert s.at['B', 'marge'] == 2
    with pytest.raises(ValueError):
        Chart(pd.DataFrame({'t': ['A', 'B'], 'd': [1, 1], 'p': ['B', 'A']})).critical_path('t', 'd', 'p')


def test_tsp_route_square():
    pts = pd.DataFrame({'x': [0, 1, 0, 1], 'y': [0, 1, 1, 0], 'n': list('abcd')})
    c = Chart(pts).tsp_route('x', 'y', labels='n', start='a')
    assert c.tour_length == pytest.approx(4) and c.tour[0] == 'a'
    assert c.tour_table['ordre'].tolist() == [1, 2, 3, 4]


def test_network_and_arc_diagram(pistes):
    c = Chart(pistes).network('de', 'vers', weight='km', layout='circular')
    assert c.graph['degree'].to_dict() == {'A': 2, 'B': 3, 'C': 3, 'D': 2}
    pos = {'A': (0, 0), 'B': (1, 0), 'C': (0, 1), 'D': (1, 1)}
    assert Chart(pistes).network('de', 'vers', layout=pos).graph['positions'] == pos
    a = Chart(pistes).arc_diagram('de', 'vers', weight='km', order=list('DCBA'))
    assert len(a.ax.patches) == len(pistes)
    with pytest.raises(ValueError):
        Chart(pistes).arc_diagram('de', 'vers', order=['A'])
