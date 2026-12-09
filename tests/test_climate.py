"""Climatologie : ombrothermique, Walter-Lieth, Emberger, bilan hydrique…"""
import numpy as np
import pandas as pd
import pytest

from plutovizu import Chart


def test_ombrothermic_returns_self(climate):
    c = Chart(climate)
    assert c.ombrothermic('mois', 'temp', 'precip') is c


def test_ombrothermic_creates_twin_axis(climate):
    c = Chart(climate)
    c.ombrothermic('mois', 'temp', 'precip')
    assert hasattr(c, 'ax2')


def test_print_ombrothermic_analysis_returns_self(climate):
    c = Chart(climate)
    assert c.print_ombrothermic_analysis('mois', 'temp', 'precip') is c


def test_ombrothermic_gaussen_scale(climate):
    c = Chart(climate).ombrothermic('mois', 'temp', 'precip')
    t_lo, t_hi = c.ax.get_ylim()
    p_lo, p_hi = c.ax2.get_ylim()
    assert t_lo <= climate['temp'].min() and climate['temp'].max() <= t_hi  # courbe visible
    assert p_hi == pytest.approx(2 * t_hi) and p_lo == pytest.approx(2 * t_lo)  # P = 2T


def test_walter_lieth_scale_and_summary(station):
    c = Chart(station).walter_lieth('mois', 'temp', 'pluie', tmin='tmin', station='Station A')
    precip_line = c.ax.lines[1].get_ydata()
    assert precip_line[5] == pytest.approx(50)          # 100 mm → ligne des 50 °C
    assert precip_line[6] == pytest.approx(60)          # 300 mm → 50 + 200/20
    labels = {t.get_text() for t in c.ax2.get_yticklabels()}
    assert {'100', '300'} <= labels
    assert c.climate_summary['p_totale'] == pytest.approx(927)
    assert 'J' in c.climate_summary['mois_secs'] and 'J3' not in c.climate_summary['mois_secs']


def test_climogram_closed_loop(station):
    d = pd.concat([station.assign(st='A'), station.assign(st='B', temp=station['temp'] - 5)])
    c = Chart(d).climogram('pluie', 'temp', month='mois', group='st')
    assert len(c.ax.lines) == 2 and len(c.ax.lines[0].get_xdata()) == 13   # boucle fermée


def test_water_balance(station):
    c = Chart(station).water_balance('mois', 'pluie', 'etp')
    assert c.water_table['bilan'].tolist() == (station['pluie'] - station['etp']).tolist()
    assert c.water_summary['excedent'] == pytest.approx(160 + 180 + 30)   # juil., août, sept.


def test_degree_days_and_stages():
    d = pd.DataFrame({'jour': pd.date_range('2024-06-01', periods=10),
                      'tmin': [10.0] * 10, 'tmax': [30.0] * 10})
    c = Chart(d).degree_days('jour', 'tmin', 'tmax', base=10, stages={'Levée': 50})
    assert c.gdd['dj'].tolist() == [10.0] * 10
    assert c.stage_dates['Levée'] == pd.Timestamp('2024-06-05')
    capped = Chart(d).degree_days('jour', 'tmin', 'tmax', base=10, cap=20)
    assert capped.gdd['dj'].iloc[0] == 5.0                      # (20 + 10) / 2 − 10


def test_wind_rose_sectors_and_total():
    d = pd.DataFrame({'dir': [355, 5, 90, 180, 270, 92], 'v': [1, 3, 5, 7, 9, 1]})
    c = Chart(d).wind_rose('dir', 'v', sectors=4)
    t = c.wind_table
    assert t.to_numpy().sum() == pytest.approx(100)
    assert t.loc[0].sum() == pytest.approx(100 * 2 / 6)         # 355° et 5° → nord
    assert c.ax.name == 'polar'


def test_anomaly_baselines():
    d = pd.DataFrame({'an': range(2000, 2010), 't': np.arange(10.0)})
    c = Chart(d).anomaly('an', 't', window=3)
    assert c.anomalies.mean() == pytest.approx(0)
    ref = Chart(d).anomaly('an', 't', baseline=(2000, 2004))
    assert ref.anomaly_reference == pytest.approx(2.0)


def test_climate_stripes():
    d = pd.DataFrame({'an': range(1990, 2020), 't': np.linspace(14, 15.5, 30)})
    c = Chart(d).climate_stripes('an', 't')
    faces = [p.get_facecolor() for p in c.ax.patches]
    assert len(faces) == 30
    assert faces[0][2] > faces[0][0] and faces[-1][0] > faces[-1][2]   # bleu → rouge


def test_ombrothermic_lines_hatched_dry_periods(station):
    c = Chart(station).ombrothermic('mois', 'temp', 'pluie', kind='lines')
    expected = station.loc[station['pluie'] < 2 * station['temp'], 'mois'].tolist()
    assert c.dry_months == expected
    hatched = [col for col in c.ax.collections if col.get_hatch()]
    assert hatched and hatched[0].get_label() == 'Période sèche'
    precip_line = c.ax.lines[1].get_ydata()
    assert precip_line == pytest.approx(station['pluie'] / 2)          # échelle P = 2T
    assert c.ax2.get_ylim()[1] == pytest.approx(2 * c.ax.get_ylim()[1])  # axe droit en mm


def test_ombrothermic_kind_validation(station):
    with pytest.raises(ValueError):
        Chart(station).ombrothermic('mois', 'temp', 'pluie', kind='aires')
    Chart(station).ombrothermic('mois', 'temp', 'pluie')                 # défaut : barres


def test_emberger_q2_and_classes(stations_emb):
    c = Chart(stations_emb).emberger('P', 'M', 'm', station='station')
    t = c.emberger_table.set_index('station')
    q2 = 2000 * 650 / ((30.5 + 273.15) ** 2 - (8 + 273.15) ** 2)
    assert t.at['A', 'Q2'] == pytest.approx(q2, abs=0.05)
    assert t['etage'].tolist() == ['Subhumide', 'Aride', 'Saharien']
    assert t['variante'].tolist() == ['hiver chaud', 'hiver froid', 'hiver tempéré']
    assert t.at['B', 'bioclimat'] == 'Aride à hiver froid'
    s = Chart(stations_emb).emberger('P', 'M', 'm', formula='stewart').emberger_table
    assert s['Q2'].iloc[0] == pytest.approx(3.43 * 650 / (30.5 - 8), abs=0.05)
    # limite oblique : Q2 = 0 + 20·m → A (m = 8, seuil 160) passe sous la 1re limite
    o = Chart(stations_emb).emberger('P', 'M', 'm', limits=[(0, 20), 200, 300, 400, 500]).emberger_table
    assert o['etage'].iloc[0] == 'Saharien'
    with pytest.raises(ValueError):
        Chart(stations_emb).emberger('P', 'M', 'm', limits=[10, 20])
    with pytest.raises(ValueError):
        Chart(stations_emb).emberger('P', 'm', 'M')                       # M < m


def test_emberger_monthly_aggregation():
    months = pd.DataFrame({'st': ['X'] * 12, 'p': [10] * 12,
                           'tx': np.linspace(15, 32, 12), 'tn': np.linspace(2, 18, 12)})
    t = Chart(months).emberger('p', 'tx', 'tn', station='st', monthly=True).emberger_table
    assert t[['P', 'M', 'm']].iloc[0].tolist() == pytest.approx([120, 32, 2])


def test_ecoclimatogram_zones():
    d = pd.DataFrame({'mois': ['J', 'F', 'M', 'A'], 'hr': [70, 50, 30, 85], 't': [26, 22, 33, 20]})
    c = Chart(d).ecoclimatogram('hr', 't', month='mois', optimum=(60, 80, 24, 30),
                                tolerance=(40, 90, 18, 34))
    assert c.ecoclimate['zone'].tolist() == ['optimale', 'favorable', 'défavorable', 'favorable']
    line = c.ax.lines[0]
    assert line.get_xdata()[-1] == 70 and len(line.get_xdata()) == 5            # boucle fermée
    with pytest.raises(ValueError):
        Chart(d).ecoclimatogram('hr', 't', optimum=(80, 60, 24, 30))             # min > max


def test_water_balance_legend_vertical():
    d = pd.DataFrame({'m': list('abcdef'), 'p': [0, 50, 200, 150, 10, 0], 'e': [100] * 6})
    leg = Chart(d).water_balance('m', 'p', 'e').ax.get_legend()
    assert leg._ncols == 1
    assert [t.get_text() for t in leg.texts] == ['Précipitations (P)', 'Évapotranspiration (ETP)',
                                                  'Excédent (P > ETP)', 'Déficit (P < ETP)']
