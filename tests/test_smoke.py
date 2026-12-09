"""Tests « fumée » : chaque méthode publique de Chart doit tourner sans erreur.

`test_every_public_method_is_tested` échoue quand une méthode est ajoutée à Chart
sans être appelée dans aucun fichier de tests : il suffit alors d'ajouter un test.
"""
import inspect
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from plutovizu import Chart

TESTS = pathlib.Path(__file__).parent


@pytest.fixture
def ventes():
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        'annee': np.repeat([2020, 2021, 2022, 2023], 3),
        'region': ['Nord', 'Centre', 'Sud'] * 4,
        'cacao': rng.uniform(10, 50, 12).round(1),
        'cafe': rng.uniform(5, 30, 12).round(1),
        'anacarde': rng.uniform(1, 20, 12).round(1),
    })


# ── graphiques sans autre test ────────────────────────────────────────────────

def test_lollipop(ventes):
    couleurs = {'Nord': '#1b9e77', 'Centre': '#d95f02', 'Sud': '#7570b3'}
    c = Chart(ventes)
    assert c.lollipop('annee', 'cacao', 'region', colors=couleurs) is c
    assert len(c.ax.collections) >= 3                       # une série de bulles par groupe


def test_parallel_coordinates(ventes):
    c = Chart(ventes)
    assert c.parallel_coordinates(['cacao', 'cafe', 'anacarde'], group='region') is c
    assert len(c.ax.lines) >= len(ventes)                   # une ligne par observation


def test_radar(ventes):
    moyennes = ventes.groupby('region', as_index=False)[['cacao', 'cafe', 'anacarde']].mean()
    c = Chart(moyennes)
    assert c.radar(['cacao', 'cafe', 'anacarde'], group='region') is c
    assert c.ax.name == 'polar'


def test_streamgraph(ventes):
    par_an = ventes.groupby('annee', as_index=False)[['cacao', 'cafe', 'anacarde']].sum()
    c = Chart(par_an)
    assert c.streamgraph('annee', ['cacao', 'cafe', 'anacarde']) is c
    assert len(c.ax.collections) == 3                       # une couche par série


def test_treemap(ventes):
    total = ventes.groupby('region', as_index=False)['cacao'].sum()
    c = Chart(total)
    assert c.treemap('cacao', labels='region') is c
    assert len(c.ax.patches) == 3                           # un rectangle par région
    textes = ' '.join(t.get_text() for t in c.ax.texts)
    assert all(r in textes for r in ['Nord', 'Centre', 'Sud'])


# ── personnalisation sans autre test ─────────────────────────────────────────

def test_add_annotation(df):
    c = Chart(df).line('x', 'a')
    assert c.add_annotation(5, 0.5, 'Pic', arrow=True, color='red') is c
    assert any(t.get_text() == 'Pic' for t in c.ax.texts)


def test_set_limits(df):
    c = Chart(df).scatter('x', 'a')
    assert c.set_limits(xlim=(0, 20), ylim=(-5, 5)) is c
    assert c.ax.get_xlim() == (0, 20) and c.ax.get_ylim() == (-5, 5)


def test_rotate_labels(df):
    c = Chart(df).bar('cat', 'a')
    assert c.rotate_labels(x_rotation=45) is c
    c.fig.canvas.draw()
    assert all(t.get_rotation() == 45 for t in c.ax.get_xticklabels())


def test_get_and_print_available_fonts(capsys):
    polices = Chart(pd.DataFrame({'x': [1]})).get_available_fonts()
    assert polices == sorted(polices) and len(polices) > 0
    Chart.print_available_fonts(pattern='Fira', limit=3)
    sortie = capsys.readouterr().out
    assert '(filtered by "Fira")' in sortie and 'found' in sortie


# ── garde-fou : aucune méthode publique sans test ────────────────────────────

def test_every_public_method_is_tested():
    sources = ''.join(p.read_text(encoding='utf-8') for p in TESTS.glob('test_*.py'))
    publiques = [n for n, _ in inspect.getmembers(Chart, inspect.isfunction)
                 if not n.startswith('_')]
    non_testees = [n for n in publiques
                   if not re.search(rf"(\.{n}\(|['\"]{n}['\"])", sources)]
    assert not non_testees, f'Méthodes de Chart sans test : {non_testees}'
