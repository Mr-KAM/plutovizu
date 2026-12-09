"""Traduction des libellés des graphiques."""
import pandas as pd
import pytest

from plutovizu import Chart


def test_translate_builtin_and_back():
    d = pd.DataFrame({'m': list('abcdef'), 'p': [0, 50, 200, 150, 10, 0], 'e': [100] * 6})
    c = Chart(d).water_balance('m', 'p', 'e').title('Mon titre').translate('en')
    texts = lambda: [t.get_text() for t in c.ax.get_legend().texts]   # noqa: E731
    assert texts() == ['Precipitation (P)', 'Evapotranspiration (PET)', 'Surplus (P > PET)',
                       'Deficit (P < PET)']
    assert c.ax.get_title(loc='left') == 'Mon titre'                     # vos textes : inchangés en builtin
    c.translate('es')
    assert texts()[0] == 'Precipitación (P)'
    c.translate('ar')
    assert texts()[2].startswith('الفائض') and 'DejaVu Sans' in c.ax.get_legend().texts[0].get_fontfamily()
    c.translate('fr')
    assert texts()[0] == 'Précipitations (P)'
    with pytest.raises(ValueError):
        c.translate('de')                                       # pas de dictionnaire intégré
    # Libellés ambigus traduits seulement pour leur graphique ; graduations comprises
    days = pd.DataFrame({'d': pd.date_range('2024-01-01', periods=30), 'v': range(30)})
    c = Chart(days).calendar_heatmap('d', 'v').translate('en')
    c.fig.draw_without_rendering()
    assert [t.get_text() for t in c.ax.get_yticklabels()][:2] == ['Mon', 'Tue']
    c = Chart(pd.DataFrame({'x': ['Mar', 'Avr'], 'y': [1, 2]})).bar('x', 'y').translate('en')
    c.fig.draw_without_rendering()
    assert c.ax.get_xticklabels()[0].get_text() == 'Mar'       # mars, pas mardi


def test_translate_online(monkeypatch):
    from plutovizu import translations
    calls = []
    monkeypatch.setattr(translations, 'online',
                        lambda s, lang, src: calls.append(s) or f'<{lang}:{s}>')
    d = pd.DataFrame({'m': list('abcdef'), 'p': [0, 50, 200, 150, 10, 0], 'e': [100] * 6})
    c = Chart(d).water_balance('m', 'p', 'e').title('Bilan hydrique').translate('de', from_='online')
    assert c.ax.get_title(loc='left') == '<de:Bilan hydrique>'
    assert 'Bilan hydrique' in calls and '200' not in calls     # nombres : pas d'appel
    c = Chart(d).water_balance('m', 'p', 'e').translate('en', from_='online')
    assert c.ax.get_legend().texts[0].get_text() == 'Precipitation (P)'   # dictionnaire d'abord
