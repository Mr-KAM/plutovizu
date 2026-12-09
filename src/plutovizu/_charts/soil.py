"""Pédologie : méthodes de Chart réunies dans SoilMixin.

EN: Soil science — SoilMixin, mixed into Chart.
"""
import warnings
from typing import TYPE_CHECKING, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if TYPE_CHECKING:
    from ..chart import Chart


class SoilMixin:
    """Pédologie / Soil science."""

    def soil_texture(self, sand: str, silt: str, clay: str, group: Optional[str] = None,
                     show_classes: bool = True, fill: bool = True, **kwargs) -> 'Chart':
        """
        EN: USDA soil texture triangle: the 12 texture classes (drawn and named) with
            the samples on top. The class of each sample is in self.texture_classes.
        FR: Triangle des textures USDA : les 12 classes (tracées et nommées) et les
            échantillons par-dessus. Classe de chaque échantillon dans self.texture_classes.

        Args / Paramètres:
            sand, silt, clay (str): EN/FR: Colonnes sable, limon, argile (% ou fractions).
            group (str, optional): EN/FR: Colonne de groupe (couleurs + légende).
            show_classes (bool): EN/FR: Trace les classes. Défaut True.
            fill (bool): EN/FR: Colore légèrement chaque classe. Défaut True.
            **kwargs: EN/FR: Transmis à ternary() (alpha, size, grid_step).

        Example / Exemple:
            chart.soil_texture('sable', 'limon', 'argile', group='parcelle')
        """
        from ..soil import USDA_POLYGONS, texture_class
        self.ternary(sand, silt, clay, group=group, **kwargs)
        self.chart_type = 'soil_texture'
        if show_classes:
            h = np.sqrt(3) / 2
            ink = plt.rcParams['axes.labelcolor']
            for color, (name, verts) in zip(self._palette() * 10, USDA_POLYGONS.items()):
                pts = np.array([(b / 100 + c / 200, c / 100 * h) for _, b, c in verts])
                self.ax.add_patch(plt.Polygon(
                    pts, closed=True, edgecolor=ink, linewidth=0.9, zorder=1,
                    facecolor=mcolors.to_rgba(color, 0.10) if fill else 'none'))
                cx, cy = pts.mean(axis=0)
                self.ax.text(cx, cy, name.replace(' ', '\n', 1), ha='center', va='center',
                             fontsize=6.5, color=ink, zorder=2, linespacing=1.0)
        self.texture_classes = pd.Series(
            texture_class(self.data[sand], self.data[silt], self.data[clay]),
            index=self.data.index, name='texture')
        return self

    def soil_profile(self, top: str, bottom: str, horizon: str, profile: Optional[str] = None,
                     color: Optional[str] = None, width: float = 0.6,
                     show_labels: bool = True) -> 'Chart':
        """
        EN: Soil profile diagram: horizons stacked by depth (cm, increasing downward), one
            column per profile. `color` is an optional column of colors (e.g. from Munsell
            notations converted to hex); otherwise each horizon name gets a theme color.
        FR: Profil de sol : horizons empilés selon la profondeur (cm, vers le bas), une colonne
            par profil. `color` : colonne de couleurs optionnelle (ex. notations Munsell
            converties en hex) ; sinon chaque horizon reçoit une couleur du thème.

        Example / Exemple:
            chart.soil_profile('haut', 'bas', 'horizon', profile='fosse')
        """
        self.chart_type = 'soil_profile'
        groups = list(self.data.groupby(profile, sort=False)) if profile else [('', self.data)]
        palette = self._palette()
        names = list(pd.unique(self.data[horizon]))
        default = {h: palette[k % len(palette)] for k, h in enumerate(names)}
        ink = plt.rcParams['axes.labelcolor']
        for k, (_, sub) in enumerate(groups):
            for _, row in sub.iterrows():
                face = row[color] if color else default[row[horizon]]
                self.ax.add_patch(plt.Rectangle((k - width / 2, row[top]), width,
                                                row[bottom] - row[top], facecolor=face,
                                                edgecolor=ink, linewidth=0.8))
                if show_labels and row[bottom] - row[top] > 0:
                    self.ax.text(k, (row[top] + row[bottom]) / 2, str(row[horizon]),
                                 ha='center', va='center', fontsize=9, color=self._ink_on(face))
        depth = self.data[bottom].max()
        self.ax.set_ylim(depth * 1.03, 0)
        self.ax.set_xlim(-0.6, len(groups) - 0.4)
        self.ax.set_xticks(range(len(groups)), [str(n) for n, _ in groups])
        self.ax.set_ylabel('Profondeur (cm)')
        self.ax.grid(False, axis='x')
        return self

    def depth_profile(self, depth: str, value: str, group: Optional[str] = None,
                      marker: str = 'o') -> 'Chart':
        """
        EN: A variable along depth (soil moisture, organic matter, temperature…): depth on
            a downward vertical axis, the variable read on top. One curve per group.
        FR: Une variable selon la profondeur (humidité, matière organique, température…) :
            profondeur sur un axe vertical vers le bas, variable lue en haut. Une courbe par groupe.

        Example / Exemple:
            chart.depth_profile('profondeur', 'humidite', group='date')
        """
        self.chart_type = 'depth_profile'
        groups = self.data.groupby(group, sort=False) if group else [(None, self.data)]
        for (name, sub), c in zip(groups, self._palette() * 10):
            sub = sub.sort_values(depth)
            self.ax.plot(sub[value], sub[depth], marker=marker, color=c, label=name)
        self.ax.invert_yaxis()
        self.ax.xaxis.set_label_position('top')
        self.ax.xaxis.tick_top()
        self.ax.set_xlabel(value)
        self.ax.set_ylabel(depth)
        if group:
            self.ax.legend(title=group)
        return self

    @staticmethod
    def _van_genuchten(h, theta_r, theta_s, alpha, n):
        """Teneur en eau θ(h) de van Genuchten (h : succion en cm, m = 1 - 1/n)."""
        return theta_r + (theta_s - theta_r) / (1 + (alpha * h) ** n) ** (1 - 1 / n)

    def retention_curve(self, suction: str, water: str, group: Optional[str] = None,
                        unit: str = 'pF', fit: bool = True, field_capacity: float = 2.5,
                        wilting_point: float = 4.2) -> 'Chart':
        """
        EN: Soil water retention curve (pF curve): water content against suction (pF), with
            field capacity, wilting point and available water between them. Optional van
            Genuchten fit (scipy). `unit`: 'pF', 'kPa' or 'cm' (suction head).
            Results in `chart.retention` (one row per group).
        FR: Courbe de rétention d'eau (courbe pF) : teneur en eau selon la succion (pF), avec
            capacité au champ, point de flétrissement et réserve utile entre les deux.
            Ajustement de van Genuchten optionnel (scipy). `unit` : 'pF', 'kPa' ou 'cm'.
            Résultats dans `chart.retention` (une ligne par groupe).

        Example / Exemple:
            chart.retention_curve('pF', 'theta', group='horizon')
        """
        from scipy.optimize import curve_fit
        if unit not in ('pF', 'kPa', 'cm'):
            raise ValueError("unit doit valoir 'pF', 'kPa' ou 'cm'")
        self.chart_type = 'retention_curve'
        groups = list(self.data.groupby(group, sort=False)) if group else [(None, self.data)]
        rows = []
        for (name, sub), c in zip(groups, self._palette() * 10):
            s = sub[suction].to_numpy(float)
            pf = s if unit == 'pF' else np.log10(s * (10.197 if unit == 'kPa' else 1.0))
            theta = sub[water].to_numpy(float)
            order = np.argsort(pf)
            pf, theta = pf[order], theta[order]
            self.ax.plot(theta, pf, 'o', color=c, label=None if fit else name)
            row = {'groupe': name}
            params = None
            if fit and len(pf) >= 4:
                try:
                    params, _ = curve_fit(self._van_genuchten, 10 ** pf, theta,
                                          p0=[theta.min() * 0.5, theta.max(), 0.02, 1.5],
                                          bounds=([0, 0, 1e-5, 1.01], [theta.min(), 1.5 * theta.max() + 1e-9, 10, 10]),
                                          maxfev=20000)
                except RuntimeError:
                    warnings.warn(f"Ajustement de van Genuchten impossible ({name}) : interpolation utilisée")
            if params is not None:
                grid = np.linspace(min(pf.min(), 0), max(pf.max(), wilting_point), 200)
                self.ax.plot(self._van_genuchten(10 ** grid, *params), grid, color=c, label=name)
                fc, wp = (self._van_genuchten(10 ** p, *params) for p in (field_capacity, wilting_point))
                row.update(theta_r=params[0], theta_s=params[1], alpha=params[2], n=params[3])
            else:
                if fit and len(pf) < 4:
                    warnings.warn(f"Moins de 4 points ({name}) : pas d'ajustement, interpolation utilisée")
                self.ax.plot(theta, pf, color=c, alpha=0.6)
                fc, wp = (np.interp(p, pf, theta) for p in (field_capacity, wilting_point))
            row.update(capacite_champ=fc, point_fletrissement=wp, reserve_utile=fc - wp)
            rows.append(row)
        self.retention = pd.DataFrame(rows)
        if not group:
            self.retention = self.retention.drop(columns='groupe')
        ink = plt.rcParams['axes.labelcolor']
        for p, txt in ((field_capacity, f'Capacité au champ (pF {field_capacity:g})'),
                       (wilting_point, f'Point de flétrissement (pF {wilting_point:g})')):
            self.ax.axhline(p, color=ink, ls='--', lw=0.8, alpha=0.7)
            self.ax.annotate(txt, (1, p), xycoords=('axes fraction', 'data'), ha='right',
                             va='bottom', fontsize=8, color=ink)
        if not group:  # une seule courbe : la réserve utile est un intervalle lisible
            r = self.retention.iloc[0]
            self.ax.axvspan(r['point_fletrissement'], r['capacite_champ'],
                            color=self._palette()[0], alpha=0.12, label='Réserve utile')
            self.ax.legend()
        else:
            self.ax.legend(title=group)
        self.ax.set_xlabel(water)
        self.ax.set_ylabel('Succion (pF)')
        return self

    def grain_size_curve(self, diameter: str, passing: str, group: Optional[str] = None,
                         limits: Tuple[float, ...] = (0.002, 0.05, 2.0),
                         names: Tuple[str, ...] = ('Argile', 'Limon', 'Sable', 'Graviers')) -> 'Chart':
        """
        EN: Cumulative grain-size distribution: % passing (finer than) against particle
            diameter (mm, log scale), with clay / silt / sand / gravel limits. D10, D30, D60,
            uniformity Cu = D60/D10 and curvature Cc = D30²/(D10·D60) in `chart.grain_size`.
        FR: Courbe granulométrique cumulative : % de passants (plus fins) selon le diamètre
            (mm, échelle log), avec les limites argile / limon / sable / graviers. D10, D30, D60,
            uniformité Cu = D60/D10 et courbure Cc = D30²/(D10·D60) dans `chart.grain_size`.

        Example / Exemple:
            chart.grain_size_curve('diametre', 'passant', group='echantillon')
        """
        self.chart_type = 'grain_size_curve'
        groups = list(self.data.groupby(group, sort=False)) if group else [(None, self.data)]
        rows = []
        for (name, sub), c in zip(groups, self._palette() * 10):
            sub = sub.sort_values(diameter)
            d, p = sub[diameter].to_numpy(float), sub[passing].to_numpy(float)
            self.ax.plot(d, p, marker='o', ms=4, color=c, label=name)
            # Dxx : interpolation en log(diamètre) ; hors des mesures → NaN
            dx = {k: (10 ** np.interp(k, p, np.log10(d)) if p.min() <= k <= p.max() else np.nan)
                  for k in (10, 30, 60)}
            rows.append({'groupe': name, 'D10': dx[10], 'D30': dx[30], 'D60': dx[60],
                         'Cu': dx[60] / dx[10], 'Cc': dx[30] ** 2 / (dx[10] * dx[60])})
        self.grain_size = pd.DataFrame(rows)
        if not group:
            self.grain_size = self.grain_size.drop(columns='groupe')
        self.ax.set_xscale('log')
        self.ax.set_ylim(0, 100)
        ink = plt.rcParams['axes.labelcolor']
        lo, hi = self.ax.get_xlim()
        bounds = [lo, *limits, hi]
        for b in limits:
            self.ax.axvline(b, color=ink, lw=0.8, ls='--', alpha=0.6)
        for a, b, txt in zip(bounds, bounds[1:], names):
            if b > lo and a < hi:
                mid = np.sqrt(max(a, lo) * min(b, hi))
                self.ax.text(mid, 1.01, txt, transform=self.ax.get_xaxis_transform(),
                             ha='center', va='bottom', fontsize=9, color=ink)
        self.ax.set_xlim(lo, hi)
        self.ax.set_xlabel('Diamètre des particules (mm)')
        self.ax.set_ylabel('Passants cumulés (%)')
        if group:  # en bas à droite : zone vide d'une courbe cumulative
            self.ax.legend(title=group, loc='lower right')
        return self

    def exchange_complex(self, horizon: str, cations: List[str], acidity: Optional[str] = None,
                         cec: Optional[str] = None, show_saturation: bool = True) -> 'Chart':
        """
        EN: Exchange complex per horizon: exchangeable base cations (Ca, Mg, K, Na… in
            cmol+/kg) stacked as horizontal bars, optional exchangeable acidity (hatched) and
            CEC marker. Base saturation V = S/T (S = sum of bases, T = CEC, or S + acidity)
            is written at the end of each bar and stored in `chart.base_saturation`.
        FR: Complexe d'échange par horizon : cations basiques échangeables (Ca, Mg, K, Na… en
            cmol+/kg) en barres horizontales empilées, acidité échangeable (hachurée) et CEC
            optionnelles. Le taux de saturation V = S/T (S = somme des bases, T = CEC, ou
            S + acidité) est écrit au bout de chaque barre et stocké dans `chart.base_saturation`.

        Example / Exemple:
            chart.exchange_complex('horizon', ['Ca', 'Mg', 'K', 'Na'], acidity='H_Al', cec='CEC')
        """
        self.chart_type = 'exchange_complex'
        d = self.data
        y = np.arange(len(d))
        left = np.zeros(len(d))
        for col, c in zip(cations, self._palette() * 10):
            self.ax.barh(y, d[col], left=left, color=c, label=col)
            left += d[col].to_numpy(float)
        s = left.copy()
        if acidity:
            self.ax.barh(y, d[acidity], left=left, facecolor='none', hatch='///',
                         edgecolor=plt.rcParams['axes.labelcolor'], lw=0.6, label=acidity)
            left += d[acidity].to_numpy(float)
        t = d[cec].to_numpy(float) if cec else (left if acidity else None)
        if cec:
            self.ax.scatter(t, y, marker='|', s=500, lw=2.5, zorder=3,
                            color=plt.rcParams['axes.labelcolor'], label=f'{cec} (T)')
        if t is not None:
            self.base_saturation = pd.Series(100 * s / t, index=d[horizon].to_numpy(), name='V (%)')
            if show_saturation:
                for yi, xi, v in zip(y, np.maximum(left, t), self.base_saturation):
                    self.ax.text(xi, yi, f'  V = {v:.0f} %', va='center', fontsize=9,
                                 color=plt.rcParams['axes.labelcolor'])
                self.ax.set_xlim(0, np.nanmax(np.maximum(left, t)) * 1.18)
        self.ax.set_yticks(y, d[horizon].astype(str).tolist())
        self.ax.invert_yaxis()  # horizon de surface en haut
        self.ax.set_xlabel('cmol+/kg')
        self.ax.grid(False, axis='y')
        handles, labels = self.ax.get_legend_handles_labels()
        if cec:  # la CEC (premier artiste ajouté en scatter) en fin de légende
            k = labels.index(f'{cec} (T)')
            handles.append(handles.pop(k))
            labels.append(labels.pop(k))
        self.ax.legend(handles, labels, ncol=min(len(labels), 6), frameon=False,
                       **self._legend_below())
        return self

    def infiltration_curve(self, time: str, cumulative: str, model: str = 'philip',
                           show_rate: bool = True) -> 'Chart':
        """
        EN: Infiltration test: cumulative infiltration against time with a fitted model —
            'philip' I = S·√t + A·t, or 'horton' I = fc·t + (f0 − fc)(1 − e^(−kt))/k — and the
            infiltration rate on a right-hand axis. Parameters and final rate (A or fc, in
            units of `cumulative` per unit of `time`) in `chart.infiltration`.
        FR: Essai d'infiltration : infiltration cumulée selon le temps avec un modèle ajusté —
            'philip' I = S·√t + A·t, ou 'horton' I = fc·t + (f0 − fc)(1 − e^(−kt))/k — et la
            vitesse d'infiltration sur un axe de droite. Paramètres et vitesse finale (A ou fc,
            en unités de `cumulative` par unité de `time`) dans `chart.infiltration`.

        Example / Exemple:
            chart.infiltration_curve('minutes', 'infiltration_mm', model='horton')
        """
        if model not in ('philip', 'horton'):
            raise ValueError("model doit valoir 'philip' ou 'horton'")
        self.chart_type = 'infiltration_curve'
        d = self.data.sort_values(time)
        t, cum = d[time].to_numpy(float), d[cumulative].to_numpy(float)
        grid = np.linspace(0, t.max(), 300)
        p = self._palette()
        if model == 'philip':  # linéaire en (√t, t) : moindres carrés directs
            (S, A), *_ = np.linalg.lstsq(np.column_stack([np.sqrt(t), t]), cum, rcond=None)
            fit_cum = S * np.sqrt(grid) + A * grid
            with np.errstate(divide='ignore'):
                fit_rate = S / (2 * np.sqrt(grid)) + A
            self.infiltration = {'model': 'philip', 'S': float(S), 'A': float(A), 'final_rate': float(A)}
        else:
            from scipy.optimize import curve_fit

            def horton(tt, f0, fc, k):
                return fc * tt + (f0 - fc) * (1 - np.exp(-k * tt)) / k
            slope = np.gradient(cum, t)
            (f0, fc, k), _ = curve_fit(horton, t, cum, p0=[slope[0], slope[-1], 1 / t.mean()],
                                       bounds=([0, 0, 1e-6], [np.inf, np.inf, np.inf]), maxfev=20000)
            fit_cum = horton(grid, f0, fc, k)
            fit_rate = fc + (f0 - fc) * np.exp(-k * grid)
            self.infiltration = {'model': 'horton', 'f0': float(f0), 'fc': float(fc), 'k': float(k), 'final_rate': float(fc)}
        self.ax.plot(t, cum, 'o', color=p[0], label='Cumul mesuré')
        self.ax.plot(grid, fit_cum, color=p[0], label=f'Modèle de {model.capitalize()}')
        self.ax.set_xlabel(time)
        self.ax.set_ylabel(cumulative)
        self.ax.set_xlim(0, t.max() * 1.02)
        self.ax.set_ylim(0, None)
        handles, labels = self.ax.get_legend_handles_labels()
        if show_rate:
            c2 = p[1 % len(p)]
            self.ax2 = self.ax.twinx()
            self.ax2.grid(False)
            mid = (t[1:] + t[:-1]) / 2
            self.ax2.plot(mid, np.diff(cum) / np.diff(t), 's', ms=4, color=c2, alpha=0.7,
                          label='Vitesse mesurée')
            self.ax2.plot(grid[1:], fit_rate[1:], color=c2, ls='--', label='Vitesse modélisée')
            self.ax2.axhline(self.infiltration['final_rate'], color=c2, lw=0.8, ls=':')
            self.ax2.set_ylim(0, np.diff(cum)[0] / np.diff(t)[0] * 1.3)
            self.ax2.set_ylabel(f'Vitesse ({cumulative} / {time})')
            h2, l2 = self.ax2.get_legend_handles_labels()
            handles, labels = handles + h2, labels + l2
        self.ax.legend(handles, labels, loc='center right')
        return self

    def isopleth(self, time: str, depth: str, value: str, levels: int = 10,
                 cmap: Optional[str] = None, contour_labels: bool = True) -> 'Chart':
        """
        EN: Isopleth diagram: a soil variable (moisture, temperature…) in the depth × time
            plane, filled contours with depth increasing downward. Long-format data (one row
            per date and depth); dates are allowed on the time axis.
        FR: Diagramme des isoplèthes : une variable du sol (humidité, température…) dans le
            plan profondeur × temps, en courbes de niveau remplies, profondeur vers le bas.
            Données en format long (une ligne par date et profondeur) ; dates acceptées.

        Example / Exemple:
            chart.isopleth('date', 'profondeur', 'humidite')
        """
        import matplotlib.dates as mdates
        self.chart_type = 'isopleth'
        grid = self.data.pivot_table(index=depth, columns=time, values=value).sort_index()
        x = grid.columns
        is_date = pd.api.types.is_datetime64_any_dtype(x)
        xs = mdates.date2num(x.to_pydatetime()) if is_date else x.to_numpy(float)
        z = grid.to_numpy(float)
        cs = self.ax.contourf(xs, grid.index.to_numpy(float), z, levels=levels, cmap=cmap)
        if contour_labels:
            lines = self.ax.contour(xs, grid.index.to_numpy(float), z, levels=cs.levels,
                                    colors=plt.rcParams['axes.labelcolor'], linewidths=0.5, alpha=0.6)
            self.ax.clabel(lines, fontsize=7, fmt='%g')
        if is_date:
            self.ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7))
            self.ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(self.ax.xaxis.get_major_locator()))
        self.ax.invert_yaxis()
        self.ax.grid(False)
        self.fig.colorbar(cs, ax=self.ax, label=value)
        self.ax.set_xlabel(time)
        self.ax.set_ylabel(depth)
        return self

    def soil_properties(self, depth: str, columns: List[str], bottom: Optional[str] = None,
                        group: Optional[str] = None, marker: str = 'o') -> 'Chart':
        """
        EN: Several soil properties side by side (pH, organic matter, clay, CEC…), one panel
            per property, sharing a downward depth axis. With `bottom`, `depth` is the top of
            each horizon and values are drawn as steps over the horizon thickness.
            Panels in `chart.axes`.
        FR: Plusieurs propriétés du sol côte à côte (pH, matière organique, argile, CEC…), un
            panneau par propriété, sur un axe de profondeur commun orienté vers le bas. Avec
            `bottom`, `depth` est le haut de chaque horizon et les valeurs sont tracées en
            paliers sur l'épaisseur de l'horizon. Panneaux dans `chart.axes`.

        Example / Exemple:
            chart.soil_properties('haut', ['pH', 'MO', 'argile'], bottom='bas', group='fosse')
        """
        self.chart_type = 'soil_properties'
        spec = self.ax.get_subplotspec()
        self.ax.remove()
        sub = spec.subgridspec(1, len(columns), wspace=0.08)
        first = self.fig.add_subplot(sub[0, 0])
        self.axes = [first] + [self.fig.add_subplot(sub[0, k], sharey=first)
                               for k in range(1, len(columns))]
        self.ax = first
        self._panels = True
        groups = list(self.data.groupby(group, sort=False)) if group else [(None, self.data)]
        for ax, col in zip(self.axes, columns):
            for (name, g), c in zip(groups, self._palette() * 10):
                g = g.sort_values(depth)
                if bottom:  # paliers : (v, haut) → (v, bas) pour chaque horizon
                    ys = g[[depth, bottom]].to_numpy(float).ravel()
                    xs = np.repeat(g[col].to_numpy(float), 2)
                    ax.plot(xs, ys, color=c, label=name)
                else:
                    ax.plot(g[col], g[depth], marker=marker, color=c, label=name)
            ax.xaxis.set_label_position('top')
            ax.xaxis.tick_top()
            ax.set_xlabel(col)
            if ax is not first:
                ax.tick_params(labelleft=False)
        first.set_ylim(self.data[bottom or depth].max() * 1.03, 0)
        first.set_ylabel('Profondeur (cm)')
        if group:
            self.axes[-1].legend(title=group)
        return self
