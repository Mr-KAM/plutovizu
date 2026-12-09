"""Export HTML interactif : Chart.to_html et Panels.to_html."""
import html
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from plutovizu import Chart, Panels


@pytest.fixture
def regions():
    return pd.DataFrame({'region': ['Gbêkê', 'Poro', 'Bélier'], 'rendement': [3.1, 4.2, 2.8]})


def _tips(page):
    """Textes des infobulles, sans balises."""
    raw = re.findall(r'data-tip="([^"]*)"', page)
    return [re.sub('(<[^>]+>)+', ' | ', html.unescape(html.unescape(t))).strip(' |') for t in raw]


def _rects(page):
    return [tuple(map(float, m)) for m in re.findall(
        r'<rect class="pv-hit" x="([\d.-]+)" y="([\d.-]+)" width="([\d.]+)" height="([\d.]+)"', page)]


# ── page ──────────────────────────────────────────────────────────────────────

def test_page_structure_and_title(regions):
    page = Chart(regions).bar('region', 'rendement').title('Rendements').to_html()
    assert page.startswith('<!DOCTYPE html>') and '<svg id="pv-svg"' in page
    assert '<title>Rendements</title>' in page
    assert 'id="pv-reset"' in page and 'id="pv-png-dl"' in page
    assert '<metadata>' not in page and '<dc:date>' not in page     # page reproductible
    assert re.findall(r'(?:src|href)="https?://', page) == []      # rien à télécharger


def test_write_file_returns_self(regions, tmp_path):
    c = Chart(regions).bar('region', 'rendement')
    assert c.to_html(tmp_path / 'r.html', title='Récolte') is c
    text = (tmp_path / 'r.html').read_text(encoding='utf-8')
    assert '<title>Récolte</title>' in text and 'Gbêkê' in text


def test_export_is_reproducible(regions):
    one = Chart(regions).bar('region', 'rendement').to_html()
    two = Chart(regions).bar('region', 'rendement').to_html()
    assert one == two


def test_without_tooltips(regions):
    page = Chart(regions).bar('region', 'rendement').to_html(tooltips=False)
    assert 'class="pv-hit"' not in page and '<svg id="pv-svg"' in page


def test_labels_are_escaped():
    d = pd.DataFrame({'c': ['<script>alert(1)</script>', 'B'], 'v': [1, 2]})
    page = Chart(d).bar('c', 'v').to_html()
    assert '<script>alert(1)</script>' not in page.split('<script>\n(function')[0]


# ── infobulles ────────────────────────────────────────────────────────────────

def test_bar_tooltips_and_geometry(regions):
    page = Chart(regions).bar('region', 'rendement').labels(xlabel='Région', ylabel='t/ha').to_html()
    tips = _tips(page)
    assert tips == ['Région : Gbêkê | t/ha : 3,1', 'Région : Poro | t/ha : 4,2',
                    'Région : Bélier | t/ha : 2,8']
    rects = _rects(page)
    heights = np.array([r[3] for r in rects])
    assert heights / heights[0] == pytest.approx(np.array([3.1, 4.2, 2.8]) / 3.1, rel=1e-3)
    assert [r[0] for r in rects] == sorted(r[0] for r in rects)          # de gauche à droite


def test_grouped_and_horizontal_bars(regions):
    d = regions.assign(pluie=[1.1, 1.3, 1.0])
    tips = _tips(Chart(d).bar('region', ['rendement', 'pluie']).to_html())
    assert len(tips) == 6 and tips[3].startswith('pluie | ')
    tips = _tips(Chart(regions).bar('region', 'rendement', horizontal=True).to_html())
    assert tips[1] == 'y : Poro | x : 4,2'


def test_line_tooltips_dates_and_reference_lines_skipped():
    d = pd.DataFrame({'mois': pd.date_range('2024-01-01', periods=4, freq='MS'),
                      'riz': [2.1, 2.3, 2.2, 2.6]})
    c = Chart(d).line('mois', 'riz').reference_line('mean', of='riz').mark_extremes()
    tips = _tips(c.to_html())
    assert len(tips) == 4                                   # sommets seulement
    assert tips[1] == 'riz | x : 2024-02-01 | y : 2,3'


def test_scatter_tooltips(df):
    tips = _tips(Chart(df).scatter('x', 'a').to_html())
    assert len(tips) == len(df) and tips[0].startswith('x : 0 | y : ')


def test_heatmap_cells_without_colorbar(df):
    page = Chart(df[['x', 'a', 'b']]).heatmap().to_html()
    tips = _tips(page)
    assert len(tips) == 9                                   # 3 × 3 cases, pas la barre de couleur
    assert 'Corrélation (r) : 1' in tips[0]


def test_pivot_heatmap_cells():
    d = pd.DataFrame({'v': ['A', 'A', 'B', 'B'], 'dose': [0, 40, 0, 40], 'r': [3, 4, 3.5, 5]})
    tips = _tips(Chart(d).pivot_heatmap('dose', 'v', 'r').to_html())
    assert len(tips) == 4 and any('r (mean) : 5' in t for t in tips)


def test_pie_and_rounded_donut_parts():
    d = pd.DataFrame({'v': [50, 30, 20], 'l': ['Riz', 'Maïs', 'Mil']})
    tips = _tips(Chart(d).pie('v', labels='l').to_html())
    assert tips == ['Riz | part : 50,0 %', 'Maïs | part : 30,0 %', 'Mil | part : 20,0 %']
    c = Chart(d).donut('v', labels='l').rounded(6)          # secteurs remplacés à l'arrondi
    assert len(_tips(c.to_html())) == 3 and '<path class="pv-hit"' in c.to_html()


def test_radial_bars_have_no_part_tooltip():
    d = pd.DataFrame({'a': ['Formation', 'Semences'], 'p': [85, 60]})
    assert _tips(Chart(d).radial_bar('p', labels='a').to_html()) == []


def test_3d_exports_without_tooltips(df):
    page = Chart(df).scatter3d('x', 'a', 'b').to_html()
    assert '<svg id="pv-svg"' in page and _tips(page) == []


# ── panneaux ──────────────────────────────────────────────────────────────────

def test_panels_to_html(regions, df, tmp_path):
    p = Panels(1, 2).title('Figure 1')
    a = Chart(regions, panel=p[0]).bar('region', 'rendement')
    Chart(df, panel=p[1]).scatter('x', 'a')
    page = p.to_html()
    assert '<title>Figure 1</title>' in page and len(_tips(page)) == 3 + len(df)
    assert a.to_html(tmp_path / 'f.html') is a                # un panneau : toute la figure
    assert len(_tips((tmp_path / 'f.html').read_text(encoding='utf-8'))) == 3 + len(df)


# ── toute la galerie ──────────────────────────────────────────────────────────

def test_every_gallery_chart_exports(catalogue):
    failed, with_tips = {}, 0
    for name, _, _, _, make in catalogue:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                page = make().to_html()
            assert page.startswith('<!DOCTYPE html>') and '<svg id="pv-svg"' in page
            with_tips += 'class="pv-hit"' in page
        except Exception as e:                                # noqa: BLE001
            failed[name] = repr(e)
        finally:
            plt.close('all')
    assert not failed, failed
    assert with_tips >= 90                                    # infobulles sur la plupart
