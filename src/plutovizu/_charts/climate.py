"""Climatologie : méthodes de Chart réunies dans ClimateMixin.

EN: Climate — ClimateMixin, mixed into Chart.
"""
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if TYPE_CHECKING:
    from ..chart import Chart


class ClimateMixin:
    """Climatologie / Climate."""

    def ombrothermic(self, month_col: str, temperature_col: str, precipitation_col: str,
                     temp_color: Optional[str] = None, precip_color: Optional[str] = None,
                     dry_period_color: Optional[str] = None, dry_period_alpha: float = 0.9,
                     show_threshold_line: bool = True, temp_scale_factor: float = 2.0,
                     kind: str = 'bars', hatch: str = '///',
                     humid_fill: bool = True) -> 'Chart':
        """
        EN: Draw an ombrothermic (Bagnouls-Gaussen) diagram showing monthly temperature
            and precipitation on dual axes with the p = 2T scale convention.
            Dry periods (precipitation < 2 × temperature) are highlighted.
        FR: Trace un diagramme ombrothermique (Bagnouls et Gaussen) montrant la température
            mensuelle et les précipitations sur deux axes avec la convention d'échelle p = 2T.
            Les périodes sèches (précipitations < 2 × température) sont mises en évidence.

        Args / Paramètres:
            month_col (str):
                EN: Column with month labels (x-axis).
                FR: Colonne avec les étiquettes de mois (axe x).
            temperature_col (str):
                EN: Column with mean monthly temperature (°C).
                FR: Colonne avec la température mensuelle moyenne (°C).
            precipitation_col (str):
                EN: Column with total monthly precipitation (mm).
                FR: Colonne avec les précipitations mensuelles totales (mm).
            temp_color (str):
                EN: Color for the temperature line. Default: 2nd colour of the theme / set_colors.
                FR: Couleur de la courbe de température. Défaut : 2e couleur du thème / set_colors.
            precip_color (str):
                EN: Color for the precipitation bars. Default: 1st colour of the theme / set_colors.
                FR: Couleur des barres de précipitations. Défaut : 1re couleur du thème / set_colors.
            dry_period_color (str):
                EN: Colour of the dry-period hatching. Default: temp_color.
                FR: Couleur des hachures de la période sèche. Défaut : temp_color.
            dry_period_alpha (float):
                EN: Opacity of the dry-period hatching. Default 0.9.
                FR: Opacité des hachures de la période sèche. Défaut 0.9.
            show_threshold_line (bool):
                EN: Draw the p = 2T reference line. Default True.
                FR: Afficher la ligne de référence p = 2T. Défaut True.
            temp_scale_factor (float):
                EN: Precipitation-to-temperature scale ratio (default 2.0 for p = 2T).
                FR: Rapport d'échelle précipitations/température (défaut 2.0 pour p = 2T).

        Returns / Retourne:
            Chart: self

            kind (str):
                EN: 'bars' (precipitation bars, default) or 'lines' (two curves, dry periods
                    hatched between the curves where P < factor × T).
                FR: 'bars' (barres de précipitations, défaut) ou 'lines' (deux courbes,
                    périodes sèches hachurées entre les courbes là où P < facteur × T).
            hatch (str):
                EN/FR: Motif des hachures de la période sèche : '///', '\\\\\\\\', 'xx', '...'.
            humid_fill (bool):
                EN/FR: kind='lines' : colore légèrement la période humide. Défaut True.

        Example / Exemple:
            chart.ombrothermic('Mois', 'Température (°C)', 'Précipitations (mm)')
            chart.ombrothermic('Mois', 'Température (°C)', 'Précipitations (mm)', kind='lines')
        """
        p = self._palette()                      # thème ou set_colors
        precip_color = precip_color or p[0]
        temp_color = temp_color or p[1 % len(p)]
        dry_period_color = dry_period_color or temp_color
        if kind == 'lines':
            return self._ombrothermic_lines(month_col, temperature_col, precipitation_col,
                                            temp_color, precip_color, dry_period_color,
                                            temp_scale_factor, hatch, humid_fill)
        if kind != 'bars':
            raise ValueError("kind doit valoir 'bars' ou 'lines'")
        self.chart_type = 'ombrothermic'
        self.ax.clear()
        self.ax.plot(range(len(self.data)), self.data[temperature_col],
                     color=temp_color, marker='o', linewidth=2,
                     label='Température', markersize=6)
        self.ax.set_ylabel(
            f'Température ({temperature_col.split("(")[-1].replace(")", "")})',
            color=temp_color)
        self.ax.tick_params(axis='y', labelcolor=temp_color)
        ax2 = self.ax.twinx()
        # Échelle de Gaussen : axe P = facteur × axe T, les deux partant de 0
        # (ou du minimum si températures négatives) → la courbe T coïncide avec le seuil.
        temps = self.data[temperature_col]
        t_low = min(0, temps.min())
        p_high = max(self.data[precipitation_col].max(), temp_scale_factor * temps.max()) * 1.1
        self.ax.set_ylim(t_low, p_high / temp_scale_factor)
        ax2.set_ylim(t_low * temp_scale_factor, p_high)
        # Courbe de température au-dessus des barres de précipitations
        self.ax.set_zorder(ax2.get_zorder() + 1)
        self.ax.patch.set_visible(False)
        ax2.bar(range(len(self.data)), self.data[precipitation_col],
                color=precip_color, alpha=0.6, label='Précipitations')
        ax2.set_ylabel(
            f'Précipitations ({precipitation_col.split("(")[-1].replace(")", "")})',
            color=precip_color)
        ax2.tick_params(axis='y', labelcolor=precip_color)
        x_pos = range(len(self.data[month_col]))
        temp_threshold = [temp_scale_factor * t for t in self.data[temperature_col]]
        dry_periods = []
        for i in range(len(self.data)):
            precip = self.data[precipitation_col].iloc[i]
            threshold = temp_threshold[i]
            if precip < threshold:
                dry_periods.append(i)
                ax2.fill_between([i - 0.4, i + 0.4],
                                 [precip, precip], [threshold, threshold],
                                 facecolor='none', hatch=hatch, linewidth=0,
                                 edgecolor=mcolors.to_rgba(dry_period_color, dry_period_alpha),
                                 label='Période sèche' if len(dry_periods) == 1 else '')
        if show_threshold_line:
            ax2.plot(x_pos, temp_threshold, color=temp_color, linestyle='--',
                     alpha=0.7, linewidth=1, label='p=2T (seuil de sécheresse)')
        self.ax.set_xticks(range(len(self.data[month_col])))
        self.ax.set_xticklabels(self.data[month_col], rotation=45, ha='right')
        lines1, labels1 = self.ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        self.ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        self.ax2 = ax2
        return self

    def _ombrothermic_lines(self, month_col, temperature_col, precipitation_col, temp_color,
                            precip_color, dry_color, factor, hatch, humid_fill) -> 'Chart':
        """Diagramme ombrothermique en deux courbes, périodes sèches hachurées (P < facteur × T)."""
        self.chart_type = 'ombrothermic'
        d = self.data
        n = len(d)
        pos = np.arange(n)
        T = d[temperature_col].to_numpy(float)
        P = d[precipitation_col].to_numpy(float)
        Ps = P / factor                                  # pluie sur l'échelle des températures
        # Interpolation fine : les hachures s'arrêtent exactement aux croisements des courbes
        xf = np.linspace(0, n - 1, 600)
        Tf, Pf = np.interp(xf, pos, T), np.interp(xf, pos, Ps)
        self.ax.fill_between(xf, Pf, Tf, where=Tf > Pf, interpolate=True, facecolor='none',
                             edgecolor=dry_color, hatch=hatch, linewidth=0, label='Période sèche')
        if humid_fill:
            self.ax.fill_between(xf, Tf, Pf, where=Pf >= Tf, interpolate=True, color=precip_color,
                                 alpha=0.12, linewidth=0, label='Période humide')
        self.ax.plot(pos, T, color=temp_color, marker='o', markersize=5, linewidth=2.2,
                     label='Température')
        self.ax.plot(pos, Ps, color=precip_color, marker='s', markersize=5, linewidth=2.2,
                     label=f'Précipitations (P = {factor:g}T)')
        low = min(0.0, T.min(), Ps.min())
        high = max(T.max(), Ps.max()) * 1.12
        self.ax.set_ylim(low, high)
        self.ax.set_xlim(-0.3, n - 0.7)
        self.ax.set_xticks(pos, d[month_col].astype(str).tolist())
        self.ax.set_ylabel(f'Température ({temperature_col.split("(")[-1].replace(")", "")})',
                           color=temp_color)
        ax2 = self.ax.twinx()                            # même courbe lue en mm : facteur × °C
        ax2.set_ylim(low * factor, high * factor)
        ax2.set_ylabel(f'Précipitations ({precipitation_col.split("(")[-1].replace(")", "")})',
                       color=precip_color)
        ax2.grid(False)
        ax2.spines['right'].set_visible(True)
        self.ax.legend(loc='upper left', fontsize=8)
        self.ax2 = ax2
        self.dry_months = d.loc[P < factor * T, month_col].tolist()
        return self

    def print_ombrothermic_analysis(self, month_col: str, temperature_col: str,
                                    precipitation_col: str,
                                    temp_scale_factor: float = 2.0) -> 'Chart':
        """
        EN: Print a textual month-by-month analysis of dry vs. wet periods
            based on the p = 2T criterion, followed by a summary count.
        FR: Affiche une analyse textuelle mois par mois des périodes sèches et humides
            selon le critère p = 2T, suivie d'un résumé du nombre de mois.

        Args / Paramètres:
            month_col (str):
                EN: Column with month labels.
                FR: Colonne avec les étiquettes de mois.
            temperature_col (str):
                EN: Column with mean monthly temperature (°C).
                FR: Colonne avec la température mensuelle moyenne (°C).
            precipitation_col (str):
                EN: Column with total monthly precipitation (mm).
                FR: Colonne avec les précipitations mensuelles totales (mm).
            temp_scale_factor (float):
                EN: Scale factor for the dryness threshold (default 2.0 → p < 2T = dry).
                FR: Facteur d'échelle pour le seuil de sécheresse (défaut 2.0 → p < 2T = sec).

        Returns / Retourne:
            Chart: self  (EN: allows chaining. / FR: permet le chaînage.)

        Example / Exemple:
            (Chart(df)
                .ombrothermic('Mois', 'T (°C)', 'P (mm)')
                .print_ombrothermic_analysis('Mois', 'T (°C)', 'P (mm)')
                .tight_layout()
                .show())
        """
        print("Analyse des périodes sèches et humides:")
        print("=" * 40)
        for i in range(len(self.data)):
            month = self.data[month_col].iloc[i]
            temp = self.data[temperature_col].iloc[i]
            precip = self.data[precipitation_col].iloc[i]
            threshold = temp_scale_factor * temp
            if precip < threshold:
                print(f"{month}: PÉRIODE SÈCHE - Précip: {precip:.1f}mm < Seuil: {threshold:.1f}mm")
            else:
                print(f"{month}: Période humide - Précip: {precip:.1f}mm ≥ Seuil: {threshold:.1f}mm")
        dry_months = sum(
            1 for i in range(len(self.data))
            if self.data[precipitation_col].iloc[i]
            < temp_scale_factor * self.data[temperature_col].iloc[i]
        )
        print(f"\nRésumé: {dry_months} mois secs sur {len(self.data)} mois")
        return self

    def walter_lieth(self, month: str, temp: str, precip: str, tmin: Optional[str] = None,
                     station: Optional[str] = None, temp_color: str = '#d1495b',
                     precip_color: str = '#2e86de') -> 'Chart':
        """
        EN: Walter–Lieth climate diagram: 10 °C ↔ 20 mm, precipitation scale compressed
            1:10 above 100 mm (solid fill); humid season shaded blue, arid season dotted
            red; frost months (tmin < 0) marked below the axis. Summary in self.climate_summary.
        FR: Climatogramme de Walter-Lieth : 10 °C ↔ 20 mm, échelle des pluies comprimée au
            1/10 au-delà de 100 mm (aplat) ; saison humide en bleu, saison sèche pointillée
            en rouge ; mois de gel (tmin < 0) sous l'axe. Résumé dans self.climate_summary.

        Example / Exemple:
            chart.walter_lieth('mois', 'temperature', 'pluie', station='Station A — 350 m')
        """
        self.chart_type = 'walter_lieth'
        d = self.data
        n = len(d)
        pos = np.arange(n)
        T = d[temp].to_numpy(float)
        P = d[precip].to_numpy(float)
        to_y = lambda p: np.where(p <= 100, p / 2, 50 + (p - 100) / 20)  # noqa: E731
        Py = to_y(P)
        xf = np.linspace(0, n - 1, 400)
        Tf, Pf = np.interp(xf, pos, T), np.interp(xf, pos, Py)
        self.ax.fill_between(xf, Tf, np.minimum(Pf, 50), where=Pf >= Tf, interpolate=True,
                             color=precip_color, alpha=0.25, linewidth=0, label='Saison humide')
        self.ax.fill_between(xf, Pf, Tf, where=Tf > Pf, interpolate=True, facecolor='none',
                             edgecolor=temp_color, hatch='...', linewidth=0, label='Saison sèche')
        self.ax.fill_between(xf, 50, Pf, where=Pf > 50, interpolate=True, color=precip_color,
                             alpha=0.85, linewidth=0, label='Pluie > 100 mm (1/10)')
        self.ax.plot(pos, T, color=temp_color, linewidth=2, label='Température')
        self.ax.plot(pos, Py, color=precip_color, linewidth=2, label='Précipitations')
        low = min(0.0, np.floor(T.min() / 10) * 10)
        high = max(50.0, np.ceil(max(T.max(), Py.max()) / 10) * 10)
        self.ax.set_ylim(low, high)
        self.ax.set_xlim(0, n - 1)
        self.ax.set_xticks(pos, d[month].astype(str).tolist())
        self.ax.set_ylabel('Température (°C)', color=temp_color)
        ax2 = self.ax.twinx()
        ax2.set_ylim(low, high)
        ticks = [y for y in np.arange(0, high + 1, 10) if y >= 0]
        labels = [f'{y * 2:.0f}' if y <= 50 else f'{100 + (y - 50) * 20:.0f}' for y in ticks]
        ax2.set_yticks(ticks, labels)
        ax2.set_ylabel('Précipitations (mm)', color=precip_color)
        ax2.grid(False)
        ax2.spines['right'].set_visible(True)
        if tmin is not None:
            frost = d[tmin].to_numpy(float) < 0
            for k in np.flatnonzero(frost):
                self.ax.axvspan(k - 0.5, k + 0.5, ymin=0, ymax=0.03, color='#5dade2')
        self.ax.text(0.99, 1.02, f'{T.mean():.1f} °C   {P.sum():.0f} mm', transform=self.ax.transAxes,
                     ha='right', va='bottom', fontsize=10, color=plt.rcParams['text.color'])
        if station:
            self.ax.text(0.01, 1.02, station, transform=self.ax.transAxes, ha='left', va='bottom',
                         fontsize=10, color=plt.rcParams['text.color'])
        self.ax.legend(loc='upper left', fontsize=8)
        self.ax2 = ax2
        self.climate_summary = {'t_moyenne': float(T.mean()), 'p_totale': float(P.sum()),
                                'mois_secs': d.loc[2 * T > P, month].tolist()}
        return self

    def climogram(self, precip: str, temp: str, month: Optional[str] = None,
                  group: Optional[str] = None, labels: bool = True) -> 'Chart':
        """
        EN: Climograph (hythergraph): monthly temperature against precipitation, joined into
            a closed loop — one loop per station to compare climates.
        FR: Climogramme (hythergramme) : température mensuelle selon les précipitations,
            points reliés en boucle fermée — une boucle par station pour comparer des climats.

        Example / Exemple:
            chart.climogram('pluie', 'temperature', month='mois', group='station')
        """
        self.chart_type = 'climogram'
        groups = self.data.groupby(group, sort=False) if group else [(None, self.data)]
        for (name, sub), c in zip(groups, self._palette() * 10):
            x = np.append(sub[precip].to_numpy(float), sub[precip].iloc[0])
            y = np.append(sub[temp].to_numpy(float), sub[temp].iloc[0])
            self.ax.plot(x, y, marker='o', markersize=5, color=c, label=name)
            if labels and month:
                for xm, ym, m in zip(sub[precip], sub[temp], sub[month]):
                    self.ax.annotate(str(m), (xm, ym), xytext=(4, 4), textcoords='offset points',
                                     fontsize=7, color=c)
        self.ax.set_xlabel('Précipitations (mm)')
        self.ax.set_ylabel('Température (°C)')
        if group:
            self.ax.legend(title=group)
        return self

    def ecoclimatogram(self, humidity: str, temp: str, month: Optional[str] = None,
                       group: Optional[str] = None, optimum: Optional[Tuple] = None,
                       tolerance: Optional[Tuple] = None, labels: bool = True,
                       zone_color: str = '#2e9e5b') -> 'Chart':
        """
        EN: Ecoclimatogram (Bodenheimer): monthly mean temperature against relative humidity,
            joined into a closed loop (one per station or year), compared with the optimum
            zone of a species (pest, locust, crop…) and optionally its wider tolerance zone.
            Zones are (humidity min, humidity max, temperature min, temperature max).
            Month-by-month position in `chart.ecoclimate` ('optimale', 'favorable',
            'défavorable').
        FR: Écoclimatogramme (Bodenheimer) : température moyenne mensuelle selon l'humidité
            relative, points reliés en boucle fermée (une par station ou par année), comparés
            à la zone optimale d'une espèce (ravageur, criquet, culture…) et éventuellement à
            sa zone de tolérance, plus large. Zones : (humidité min, humidité max,
            température min, température max). Position de chaque mois dans
            `chart.ecoclimate` ('optimale', 'favorable', 'défavorable').

        Args / Paramètres:
            humidity (str): EN/FR: Colonne de l'humidité relative moyenne mensuelle (%).
            temp (str): EN/FR: Colonne de la température moyenne mensuelle (°C).
            month (str, optional): EN/FR: Colonne des mois, écrits à côté des points.
            group (str, optional): EN/FR: Colonne des stations (ou années) : une boucle par groupe.
            optimum (tuple, optional): EN/FR: Zone optimale (hum_min, hum_max, t_min, t_max).
            tolerance (tuple, optional): EN/FR: Zone de tolérance, plus large (même format) : mois « favorables ».
            labels (bool): EN/FR: Écrit les mois à côté des points (avec `month`).
            zone_color (str): EN/FR: Couleur des zones optimale et de tolérance (distincte des courbes).

        Example / Exemple:
            chart.ecoclimatogram('humidite', 'temperature', month='mois',
                                 optimum=(60, 80, 24, 30), tolerance=(40, 90, 18, 34))
        """
        self.chart_type = 'ecoclimatogram'
        ink = plt.rcParams['axes.labelcolor']
        p = self._palette()
        for zone, alpha, name in ((tolerance, 0.10, 'Zone de tolérance'), (optimum, 0.22, 'Zone optimale')):
            if zone is None:
                continue
            if len(zone) != 4 or zone[0] >= zone[1] or zone[2] >= zone[3]:
                raise ValueError(f'{name} : (hum_min, hum_max, t_min, t_max) avec min < max attendu')
            h0, h1, t0, t1 = zone
            self.ax.add_patch(plt.Rectangle((h0, t0), h1 - h0, t1 - t0, facecolor=zone_color,
                                            alpha=alpha, edgecolor=zone_color, lw=1.2,
                                            ls='-' if zone is optimum else '--', zorder=0,
                                            label=name))

        def inside(zone, h, t):
            return zone is not None and zone[0] <= h <= zone[1] and zone[2] <= t <= zone[3]

        rows = []
        groups = self.data.groupby(group, sort=False) if group else [(None, self.data)]
        for (name, sub), c in zip(groups, p * 10):
            h, t = sub[humidity].to_numpy(float), sub[temp].to_numpy(float)
            self.ax.plot(np.append(h, h[0]), np.append(t, t[0]), color=c, lw=1.8,
                         marker='o', markersize=5, label=name, zorder=3)
            months = sub[month].astype(str).tolist() if month else [str(k + 1) for k in range(len(sub))]
            for hm, tm, mo in zip(h, t, months):
                where = ('optimale' if inside(optimum, hm, tm)
                         else 'favorable' if inside(tolerance, hm, tm) else 'défavorable')
                rows.append({'groupe': name, 'mois': mo, humidity: hm, temp: tm, 'zone': where})
                if labels and month:
                    self.ax.annotate(mo, (hm, tm), xytext=(4, 4), textcoords='offset points',
                                     fontsize=7, color=c, path_effects=self._halo(), zorder=4)
        self.ecoclimate = pd.DataFrame(rows)
        if not group:
            self.ecoclimate = self.ecoclimate.drop(columns='groupe')
        self.ax.set_xlabel('Humidité relative (%)')
        self.ax.set_ylabel('Température (°C)')
        if group or optimum is not None or tolerance is not None:
            self.ax.legend(loc='best', fontsize=8)
        return self

    # Étages et variantes du climagramme d'Emberger (échelle de Q2 la plus citée en
    # bioclimatologie méditerranéenne ; les limites exactes varient selon les auteurs).
    EMBERGER_STAGES = ('Saharien', 'Aride', 'Semi-aride', 'Subhumide', 'Humide', 'Perhumide')

    EMBERGER_LIMITS = (10, 45, 70, 110, 150)

    EMBERGER_VARIANTS = ('très froid', 'froid', 'frais', 'tempéré', 'chaud', 'très chaud')

    EMBERGER_M = (-3, 0, 3, 7, 10)

    def emberger(self, precip: str, tmax: str, tmin: str, station: Optional[str] = None,
                 monthly: bool = False, formula: str = 'emberger',
                 limits: Optional[List] = None, labels: bool = True,
                 log: bool = False) -> 'Chart':
        """
        EN: Emberger climagram: pluviothermic quotient Q2 against m (mean minimum of the
            coldest month), with the bioclimatic stages (Saharan to per-humid) and the winter
            variants (very cold to very hot). Q2 = 2000·P / (M² − m²), temperatures in kelvin
            (formula='emberger'), or Stewart's Q2 = 3.43·P / (M − m) (formula='stewart').
            One row per station (P annual, M, m), or monthly data with monthly=True
            (P = sum, M = highest monthly max, m = lowest monthly min).
            Stage limits: Q2 = 10, 45, 70, 110, 150 by default; `limits` accepts numbers or
            (a, b) pairs for oblique lines Q2 = a + b·m. Table in `chart.emberger_table`.
        FR: Climagramme d'Emberger : quotient pluviothermique Q2 selon m (minimum moyen du
            mois le plus froid), avec les étages bioclimatiques (saharien à perhumide) et les
            variantes thermiques (hiver très froid à très chaud). Q2 = 2000·P / (M² − m²),
            températures en kelvin (formula='emberger'), ou Q2 = 3,43·P / (M − m) de Stewart
            (formula='stewart'). Une ligne par station (P annuel, M, m), ou données mensuelles
            avec monthly=True (P = somme, M = plus fort maximum mensuel, m = plus faible
            minimum mensuel). Limites des étages : Q2 = 10, 45, 70, 110, 150 par défaut ;
            `limits` accepte des nombres ou des couples (a, b) pour des droites obliques
            Q2 = a + b·m. Tableau dans `chart.emberger_table`.

        Args / Paramètres:
            precip (str): EN/FR: Colonne des précipitations (mm) : annuelles, ou mensuelles avec monthly=True.
            tmax (str): EN/FR: Colonne M (°C) : moyenne des maxima du mois le plus chaud, ou maxima mensuels.
            tmin (str): EN/FR: Colonne m (°C) : moyenne des minima du mois le plus froid, ou minima mensuels.
            station (str, optional): EN/FR: Colonne du nom des stations (une ligne, ou 12 avec monthly=True).
            monthly (bool): EN/FR: Données mensuelles : P, M et m sont calculés par station.
            formula (str): EN/FR: 'emberger' (2000·P / (M² − m²), en kelvin) ou 'stewart' (3,43·P / (M − m)).
            limits (list, optional): EN/FR: 5 limites entre étages : nombres (Q2 constant) ou couples (a, b) pour Q2 = a + b·m.
            labels (bool): EN/FR: Écrit le nom des stations à côté des points.
            log (bool): EN/FR: Axe de Q2 en échelle logarithmique.

        Example / Exemple:
            chart.emberger('pluie', 'M', 'm', station='station')
            chart.emberger('pluie', 'tmax', 'tmin', station='station', monthly=True)
        """
        if formula not in ('emberger', 'stewart'):
            raise ValueError("formula doit valoir 'emberger' ou 'stewart'")
        limits = list(limits) if limits is not None else list(self.EMBERGER_LIMITS)
        if len(limits) != len(self.EMBERGER_STAGES) - 1:
            raise ValueError(f'limits : {len(self.EMBERGER_STAGES) - 1} limites attendues '
                             f'(entre {", ".join(self.EMBERGER_STAGES)})')
        self.chart_type = 'emberger'
        d = self.data
        if monthly:
            if not station:
                d = d.assign(_station='Station')
            key = station or '_station'
            d = d.groupby(key, sort=False).agg(P=(precip, 'sum'), M=(tmax, 'max'),
                                               m=(tmin, 'min')).reset_index()
            names = d[key].astype(str).tolist()
        else:
            d = pd.DataFrame({'P': d[precip], 'M': d[tmax], 'm': d[tmin]}).reset_index(drop=True)
            names = (self.data[station].astype(str).tolist() if station
                     else [str(k + 1) for k in range(len(d))])
        P, M, m = (d[c].to_numpy(float) for c in ('P', 'M', 'm'))
        if np.any(M <= m):
            raise ValueError('M (maximum du mois le plus chaud) doit dépasser m (minimum du mois le plus froid)')
        q2 = 2000 * P / ((M + 273.15) ** 2 - (m + 273.15) ** 2) if formula == 'emberger' \
            else 3.43 * P / (M - m)

        def limit(k, x):  # limite k entre deux étages, à la température m = x
            lim = limits[k]
            return np.full_like(np.asarray(x, float), lim, dtype=float) if np.isscalar(lim) \
                else lim[0] + lim[1] * np.asarray(x, float)

        stage = np.sum([q2 >= limit(k, m) for k in range(len(limits))], axis=0)
        variant = np.digitize(m, self.EMBERGER_M)
        self.emberger_table = pd.DataFrame({
            'station': names, 'P': P, 'M': M, 'm': m, 'Q2': q2.round(1),
            'etage': [self.EMBERGER_STAGES[k] for k in stage],
            'variante': [f'hiver {self.EMBERGER_VARIANTS[k]}' for k in variant]})
        self.emberger_table['bioclimat'] = (self.emberger_table['etage'] + ' à '
                                            + self.emberger_table['variante'])

        # ── Fond : étages (bandes colorées) et variantes (verticales)
        x0, x1 = min(-6.0, m.min() - 1.5), max(14.0, m.max() + 1.5)
        ytop = max(200.0, q2.max() * 1.2)
        ybot = 1.0 if log else 0.0
        xs = np.linspace(x0, x1, 50)
        bounds = [np.full_like(xs, ybot)] + [limit(k, xs) for k in range(len(limits))] \
            + [np.full_like(xs, ytop)]
        shades = matplotlib.colormaps['BrBG'](np.linspace(0.28, 0.78, len(self.EMBERGER_STAGES)))
        ink = plt.rcParams['axes.labelcolor']
        for k, name in enumerate(self.EMBERGER_STAGES):
            lo, hi = np.clip(bounds[k], ybot, ytop), np.clip(bounds[k + 1], ybot, ytop)
            self.ax.fill_between(xs, lo, hi, color=shades[k], alpha=0.35, linewidth=0, zorder=0)
            mid = np.sqrt(lo[-1] * hi[-1]) if log else (lo[-1] + hi[-1]) / 2
            if hi[-1] > lo[-1]:
                self.ax.text(x1 - 0.2, mid, name, ha='right', va='center', fontsize=8,
                             color=ink, fontweight='bold', alpha=0.8, zorder=1)
        for k in range(len(limits)):
            self.ax.plot(xs, limit(k, xs), color=ink, lw=0.7, alpha=0.6, zorder=1)
        for t in self.EMBERGER_M:
            self.ax.axvline(t, color=ink, lw=0.6, ls='--', alpha=0.5, zorder=1)
        edges = [x0, *self.EMBERGER_M, x1]
        for (a, b), name in zip(zip(edges, edges[1:]), self.EMBERGER_VARIANTS):
            self.ax.text((a + b) / 2, 1.01, name, transform=self.ax.get_xaxis_transform(),
                         ha='center', va='bottom', fontsize=7, color=ink)
        # ── Stations
        colors = self._palette()
        for k, (x, y, name) in enumerate(zip(m, q2, names)):
            self.ax.scatter(x, y, s=55, color=colors[k % len(colors)], zorder=3,
                            edgecolors=plt.rcParams['axes.facecolor'], linewidths=1.2)
            if labels:
                self.ax.annotate(name, (x, y), xytext=(6, 4), textcoords='offset points',
                                 fontsize=8, path_effects=self._halo(), zorder=4)
        if log:
            self.ax.set_yscale('log')
            self.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(ybot, ytop)
        self.ax.grid(False)
        self.ax.set_xlabel('m : minimum moyen du mois le plus froid (°C)')
        self.ax.set_ylabel('Q2' + (' (Stewart)' if formula == 'stewart' else ''))
        return self

    def water_balance(self, month: str, precip: str, etp: str, show_bars: bool = True,
                      surplus_color: str = '#2e86de', deficit_color: str = '#e67e22') -> 'Chart':
        """
        EN: Simplified water balance: precipitation against potential evapotranspiration
            (PET), surplus (P > PET) and deficit (P < PET) shaded. Table in self.water_table.
        FR: Bilan hydrique simplifié : précipitations face à l'évapotranspiration potentielle
            (ETP), excédent (P > ETP) et déficit (P < ETP) colorés. Tableau dans self.water_table.

        Example / Exemple:
            chart.water_balance('mois', 'pluie', 'etp')
        """
        self.chart_type = 'water_balance'
        d = self.data
        n = len(d)
        pos = np.arange(n)
        P, E = d[precip].to_numpy(float), d[etp].to_numpy(float)
        if show_bars:   # rappel discret de la courbe P : pas d'entrée de légende en double
            self.ax.bar(pos, P, width=0.6, color=surplus_color, alpha=0.2)
        xf = np.linspace(0, n - 1, 400)
        Pf, Ef = np.interp(xf, pos, P), np.interp(xf, pos, E)
        exc = self.ax.fill_between(xf, Ef, Pf, where=Pf >= Ef, interpolate=True,
                                   color=surplus_color, alpha=0.35, linewidth=0,
                                   label='Excédent (P > ETP)')
        def_ = self.ax.fill_between(xf, Pf, Ef, where=Ef > Pf, interpolate=True,
                                    color=deficit_color, alpha=0.35, linewidth=0,
                                    label='Déficit (P < ETP)')
        p_line, = self.ax.plot(pos, P, color=surplus_color, marker='o', markersize=4,
                               label='Précipitations (P)')
        e_line, = self.ax.plot(pos, E, color=deficit_color, marker='o', markersize=4,
                               label='Évapotranspiration (ETP)')
        self.ax.set_xticks(pos, d[month].astype(str).tolist())
        self.ax.set_ylabel('mm')
        # Légende verticale, à droite du graphique : les courbes, puis ce qu'elles délimitent
        self.ax.legend(handles=[p_line, e_line, exc, def_], ncol=1, loc='upper left',
                       bbox_to_anchor=(1.01, 1), borderaxespad=0)
        bilan = P - E
        self.water_table = pd.DataFrame({month: d[month].to_numpy(), 'P': P, 'ETP': E,
                                         'bilan': bilan})
        self.water_summary = {'excedent': float(bilan[bilan > 0].sum()),
                              'deficit': float(-bilan[bilan < 0].sum())}
        return self

    def degree_days(self, date: str, tmin: str, tmax: str, base: float = 10.0,
                    cap: Optional[float] = None, stages: Optional[Dict[str, float]] = None,
                    color: Optional[str] = None) -> 'Chart':
        """
        EN: Cumulative growing degree days, GDD = max(0, (Tmax + Tmin) / 2 − base), with
            Tmax capped at `cap`; `stages` {name: GDD} marks the date each stage is reached.
            Daily series in self.gdd, stage dates in self.stage_dates.
        FR: Degrés-jours de croissance cumulés, DJ = max(0, (Tmax + Tmin) / 2 − base), Tmax
            plafonnée à `cap` ; `stages` {nom: DJ} marque la date d'atteinte de chaque stade.
            Série journalière dans self.gdd, dates des stades dans self.stage_dates.

        Example / Exemple:
            chart.degree_days('jour', 'tmin', 'tmax', base=10, stages={'Floraison': 900})
        """
        self.chart_type = 'degree_days'
        d = self.data[[date, tmin, tmax]].dropna().sort_values(date)
        hi = d[tmax].clip(upper=cap) if cap is not None else d[tmax]
        daily = ((hi + d[tmin]) / 2 - base).clip(lower=0)
        cumul = daily.cumsum()
        c = color or self._palette()[0]
        self.ax.plot(d[date], cumul, color=c, linewidth=2.2)
        self.ax.fill_between(d[date], 0, cumul, color=c, alpha=0.12, linewidth=0)
        self.stage_dates = {}
        ink = plt.rcParams['text.color']
        for name, threshold in (stages or {}).items():
            reached = d.loc[cumul >= threshold, date]
            when = reached.iloc[0] if len(reached) else None
            self.stage_dates[name] = when
            self.ax.axhline(threshold, color=plt.rcParams['axes.labelcolor'], linewidth=0.8,
                            linestyle='--', alpha=0.6)
            if when is not None:
                self.ax.scatter([when], [threshold], color=c, zorder=3, s=30)
                label = f'{name}\n{when:%d/%m}' if hasattr(when, 'strftime') else f'{name}\n{when}'
                self.ax.annotate(label, (when, threshold), xytext=(-6, 6), textcoords='offset points',
                                 ha='right', va='bottom', fontsize=8, color=ink)
        self.ax.set_ylabel(f'Degrés-jours cumulés (base {base:g} °C)')
        self.ax.set_xlabel(date)
        self._concise_dates(date)
        self.gdd = pd.DataFrame({date: d[date].to_numpy(), 'dj': daily.to_numpy(),
                                 'dj_cumules': cumul.to_numpy()})
        return self

    def wind_rose(self, direction: str, speed: str, sectors: int = 16,
                  speed_bins: Optional[List[float]] = None, unit: str = 'm/s',
                  cmap: Optional[str] = None) -> 'Chart':
        """
        EN: Wind rose from raw observations: directions (degrees, 0 = north) grouped into
            `sectors`, speeds into classes, bars stacked in % of observations. Table in
            self.wind_table.
        FR: Rose des vents à partir des observations brutes : directions (degrés, 0 = nord)
            regroupées en `sectors` secteurs, vitesses en classes, barres empilées en % des
            observations. Tableau dans self.wind_table.

        Example / Exemple:
            chart.wind_rose('direction', 'vitesse', speed_bins=[0, 2, 4, 6, 10])
        """
        self.chart_type = 'wind_rose'
        d = self.data[[direction, speed]].dropna()
        width = 360 / sectors
        sector = (((d[direction] % 360) + width / 2) // width % sectors).astype(int)
        bins = list(speed_bins) if speed_bins else [0, 2, 4, 6, 8]
        edges = bins + [np.inf]
        names = [f'{a:g}–{b:g}' for a, b in zip(bins[:-1], bins[1:])] + [f'≥ {bins[-1]:g}']
        classes = pd.cut(d[speed], edges, right=False, labels=names)
        table = (pd.crosstab(sector, classes, normalize='all') * 100).reindex(
            index=range(sectors), columns=names, fill_value=0)
        ax = self._replace_axes(projection='polar')
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        theta = np.radians(np.arange(sectors) * width)
        colors = plt.get_cmap(cmap or plt.rcParams['image.cmap'])(np.linspace(0.25, 0.95, len(names)))
        bottom = np.zeros(sectors)
        for name, c in zip(names, colors):
            ax.bar(theta, table[name], width=np.radians(width) * 0.92, bottom=bottom, color=c,
                   edgecolor=plt.rcParams['axes.facecolor'], linewidth=0.6, label=name)
            bottom += table[name].to_numpy()
        ax.set_xticks(np.radians(np.arange(0, 360, 45)), ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0f} %'))
        ax.legend(title=f'Vitesse ({unit})', loc='upper left', bbox_to_anchor=(1.08, 1.0), fontsize=8)
        self.wind_table = table
        return self

    def anomaly(self, x: str, value: str, baseline: Optional[Union[float, Tuple]] = None,
                window: Optional[int] = None, pos_color: str = '#d6604d',
                neg_color: str = '#4393c3') -> 'Chart':
        """
        EN: Anomaly bars: departure of each value from a reference — the mean (default),
            a number, or the mean over a period (start, end) of x. Optional rolling mean.
        FR: Barres d'anomalies : écart de chaque valeur à une référence — la moyenne (défaut),
            un nombre, ou la moyenne sur une période (début, fin) de x. Moyenne glissante en option.

        Example / Exemple:
            chart.anomaly('annee', 'temperature', baseline=(1961, 1990), window=10)
        """
        self.chart_type = 'anomaly'
        d = self.data[[x, value]].dropna()
        if baseline is None:
            ref = d[value].mean()
        elif isinstance(baseline, tuple):
            ref = d.loc[d[x].between(*baseline), value].mean()
        else:
            ref = float(baseline)
        an = d[value] - ref
        self.ax.bar(d[x], an, color=np.where(an >= 0, pos_color, neg_color), width=0.8)
        self.ax.axhline(0, color=plt.rcParams['axes.labelcolor'], linewidth=1)
        if window:
            self.ax.plot(d[x], an.rolling(window, center=True, min_periods=1).mean(),
                         color=plt.rcParams['text.color'], linewidth=2,
                         label=f'Moyenne glissante ({window})')
            self.ax.legend()
        self.ax.set_ylabel(f'Écart à la référence ({value})')
        self.ax.set_xlabel(x)
        self.anomalies = pd.Series(an.to_numpy(), index=d[x].to_numpy(), name='anomalie')
        self.anomaly_reference = float(ref)
        return self

    def climate_stripes(self, x: str, value: str, cmap: str = 'RdBu_r',
                        show_years: bool = True) -> 'Chart':
        """
        EN: Climate stripes: one vertical stripe per period (year), colored by the departure
            from the mean on a diverging scale (cold blue → warm red).
        FR: Bandes climatiques : une bande verticale par période (année), colorée selon
            l'écart à la moyenne sur une échelle divergente (bleu froid → rouge chaud).

        Example / Exemple:
            chart.climate_stripes('annee', 'temperature')
        """
        self.chart_type = 'climate_stripes'
        d = self.data[[x, value]].dropna()
        an = (d[value] - d[value].mean()).to_numpy()
        lim = np.abs(an).max() or 1
        colors = plt.get_cmap(cmap)(mcolors.Normalize(-lim, lim)(an))
        pos = np.arange(len(d))
        self.ax.bar(pos, 1, width=1.0, color=colors, linewidth=0)
        self.ax.set_xlim(-0.5, len(d) - 0.5)
        self.ax.set_ylim(0, 1)
        self.ax.yaxis.set_visible(False)
        for side in self.ax.spines.values():
            side.set_visible(False)
        self.ax.grid(False)
        if show_years:
            step = max(1, len(d) // 8)
            self.ax.set_xticks(pos[::step], d[x].iloc[::step].astype(str).tolist())
        else:
            self.ax.xaxis.set_visible(False)
        return self
