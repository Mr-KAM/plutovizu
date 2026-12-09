"""Graphes et réseaux : méthodes de Chart réunies dans GraphsMixin.

EN: Graphs & networks — GraphsMixin, mixed into Chart.
"""
from typing import TYPE_CHECKING, Dict, List, Optional, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if TYPE_CHECKING:
    from ..chart import Chart


class GraphsMixin:
    """Graphes et réseaux / Graphs & networks."""

    def _graph_frame(self, source: str, target: str, weight: Optional[str], layout):
        """Nœuds, indices des arêtes et positions (layout) du réseau de self.data."""
        from .. import graph as g
        nodes, i, j = g._index(self.data, source, target)
        return nodes, i, j, g.layout(nodes, i, j, layout)

    def _draw_graph(self, nodes, pos, i, j, directed=False, node_size='degree', labels=True,
                    widths=None, colors=None, styles=None, edge_text=None, node_colors=None):
        """Dessine un réseau : arêtes (flèches si orienté), nœuds dimensionnés, étiquettes."""
        ink = plt.rcParams['axes.labelcolor']
        p = self._palette()
        deg = np.bincount(np.concatenate([i, j]), minlength=len(nodes))
        if node_size == 'degree':
            sizes = 120 + 420 * deg / max(deg.max(), 1)
        else:
            sizes = np.full(len(nodes), float(node_size))
        radius = np.sqrt(sizes) / 2                     # rayon des nœuds en points
        pairs = set(zip(i, j))
        n_e = len(i)
        widths = np.full(n_e, 1.4) if widths is None else widths
        colors = [ink] * n_e if colors is None else colors
        styles = ['-'] * n_e if styles is None else styles
        for k, (a, b) in enumerate(zip(i, j)):
            curved = directed and (b, a) in pairs       # deux sens : arcs séparés
            self.ax.annotate('', xy=pos[nodes[b]], xytext=pos[nodes[a]], zorder=1,
                             arrowprops=dict(arrowstyle='-|>' if directed else '-',
                                             color=colors[k], lw=widths[k], ls=styles[k],
                                             shrinkA=radius[a], shrinkB=radius[b] + 1,
                                             mutation_scale=10 + 2 * widths[k],
                                             connectionstyle=f"arc3,rad={0.15 if curved else 0}"))
            if edge_text is not None and edge_text[k] != '':
                (xa, ya), (xb, yb) = pos[nodes[a]], pos[nodes[b]]
                off = 0.08 if curved else 0.0
                self.ax.text((xa + xb) / 2 + off * (yb - ya), (ya + yb) / 2 - off * (xb - xa),
                             edge_text[k], ha='center', va='center', fontsize=8, color=ink,
                             path_effects=self._halo(), zorder=2)
        xy = np.array([pos[n] for n in nodes])
        faces = node_colors or [p[0]] * len(nodes)
        self.ax.scatter(xy[:, 0], xy[:, 1], s=sizes, c=faces, zorder=3,
                        edgecolors=plt.rcParams['axes.facecolor'], linewidths=1.5)
        if labels:  # sous le nœud, avec un halo : lisible quelle que soit la longueur du nom
            for (x, y), n, r in zip(xy, nodes, radius):
                self.ax.annotate(str(n), (x, y), xytext=(0, -r - 2), textcoords='offset points',
                                 ha='center', va='top', fontsize=8, zorder=4,
                                 path_effects=self._halo())
        self.ax.margins(0.15)
        self.ax.set_aspect('equal', adjustable='datalim')
        self.ax.set_axis_off()
        self.graph = {'nodes': nodes, 'positions': pos,
                      'degree': pd.Series(deg, index=nodes, name='degre')}

    @staticmethod
    def _fmt(v) -> str:
        return f'{v:g}' if isinstance(v, (int, float, np.number)) else str(v)

    def network(self, source: str, target: str, weight: Optional[str] = None,
                directed: bool = False, layout: Union[str, Dict] = 'spring',
                node_size: Union[str, float] = 'degree', labels: bool = True,
                edge_labels: bool = False, max_width: float = 6.0) -> 'Chart':
        """
        EN: Network graph from an edge list (one row per link): nodes sized by degree, edge
            width proportional to `weight`, arrows if `directed`. `layout`: 'spring',
            'circular' or {node: (x, y)} (e.g. real coordinates). Degrees in `chart.graph`.
        FR: Graphe de réseau à partir d'une liste d'arêtes (une ligne par lien) : nœuds
            dimensionnés selon leur degré, épaisseur des liens proportionnelle à `weight`,
            flèches si `directed`. `layout` : 'spring', 'circular' ou {nœud: (x, y)}
            (ex. coordonnées réelles). Degrés dans `chart.graph`.

        Example / Exemple:
            chart.network('de', 'vers', weight='echanges', directed=True)
        """
        self.chart_type = 'network'
        nodes, i, j, pos = self._graph_frame(source, target, weight, layout)
        w = self.data[weight].to_numpy(float) if weight else None
        widths = 0.8 + (max_width - 0.8) * w / w.max() if weight else None
        text = [self._fmt(v) for v in self.data[weight]] if (weight and edge_labels) else None
        self._draw_graph(nodes, pos, i, j, directed, node_size, labels, widths=widths,
                         edge_text=text)
        return self

    def shortest_path(self, source: str, target: str, start, end, weight: Optional[str] = None,
                      directed: bool = False, layout: Union[str, Dict] = 'spring',
                      edge_labels: bool = True, color: Optional[str] = None) -> 'Chart':
        """
        EN: Shortest path (Dijkstra) between two nodes, highlighted on the network; the other
            links are faded. Path in `chart.path`, length in `chart.path_length`.
        FR: Plus court chemin (Dijkstra) entre deux nœuds, mis en évidence sur le réseau ; les
            autres liens sont estompés. Chemin dans `chart.path`, longueur dans `chart.path_length`.

        Example / Exemple:
            chart.shortest_path('de', 'vers', 'Dakar', 'Kédougou', weight='km')
        """
        from .. import graph as g
        self.chart_type = 'shortest_path'
        self.path, self.path_length = g.shortest_path(self.data, source, target, start, end,
                                                      weight, directed)
        nodes, i, j, pos = self._graph_frame(source, target, weight, layout)
        p = self._palette()
        hi = color or p[1 % len(p)]
        steps = set(zip(self.path, self.path[1:]))
        on = [(nodes[a], nodes[b]) in steps or (not directed and (nodes[b], nodes[a]) in steps)
              for a, b in zip(i, j)]
        ink = plt.rcParams['axes.labelcolor']
        faded = mcolors.to_hex(mcolors.to_rgba(ink, 0.35), keep_alpha=True)
        text = [self._fmt(v) for v in self.data[weight]] if (weight and edge_labels) else None
        node_colors = [hi if n in self.path else p[0] for n in nodes]
        self._draw_graph(nodes, pos, i, j, directed, 'degree', True,
                         widths=np.where(on, 4.0, 1.0), colors=[hi if o else faded for o in on],
                         edge_text=text, node_colors=node_colors)
        self.ax.plot([], [], color=hi, lw=4, label=f'Plus court chemin : {self.path_length:g}')
        self.ax.legend(loc='best')
        return self

    def spanning_tree(self, source: str, target: str, weight: Optional[str] = None,
                      layout: Union[str, Dict] = 'spring', edge_labels: bool = True,
                      color: Optional[str] = None) -> 'Chart':
        """
        EN: Minimum spanning tree: the cheapest set of links connecting all nodes (network
            design: pipes, cables, tracks). Tree links bold, others dashed. Tree in
            `chart.tree`, total weight in `chart.tree_weight`.
        FR: Arbre couvrant minimal : l'ensemble de liens le moins coûteux qui relie tous les
            nœuds (conception de réseaux : canalisations, câbles, pistes). Liens de l'arbre en
            gras, autres en pointillés. Arbre dans `chart.tree`, poids total dans `chart.tree_weight`.

        Example / Exemple:
            chart.spanning_tree('de', 'vers', weight='cout')
        """
        from .. import graph as g
        self.chart_type = 'spanning_tree'
        self.tree, self.tree_weight = g.spanning_tree(self.data, source, target, weight)
        nodes, i, j, pos = self._graph_frame(source, target, weight, layout)
        hi = color or self._palette()[1 % len(self._palette())]
        links = set(zip(self.tree[source], self.tree[target]))
        on = [(nodes[a], nodes[b]) in links or (nodes[b], nodes[a]) in links for a, b in zip(i, j)]
        ink = plt.rcParams['axes.labelcolor']
        text = [self._fmt(v) for v in self.data[weight]] if (weight and edge_labels) else None
        self._draw_graph(nodes, pos, i, j, False, 'degree', True,
                         widths=np.where(on, 3.5, 1.0), colors=[hi if o else ink for o in on],
                         styles=['-' if o else ':' for o in on], edge_text=text)
        self.ax.plot([], [], color=hi, lw=3.5, label=f'Arbre couvrant : {self.tree_weight:g}')
        self.ax.plot([], [], color=ink, lw=1, ls=':', label='Liens non retenus')
        self.ax.legend(loc='best')
        return self

    def max_flow(self, source: str, target: str, capacity: str, start, end,
                 layout: Union[str, Dict] = 'spring', max_width: float = 7.0,
                 color: Optional[str] = None) -> 'Chart':
        """
        EN: Maximum flow from `start` to `end` in a directed network with capacities (water,
            traffic, supply). Arrow width ∝ flow, label flow/capacity; saturated links (flow =
            capacity, the bottlenecks) in the accent color. Value in `chart.flow_value`,
            flows per link in `chart.flow`.
        FR: Flot maximal de `start` vers `end` dans un réseau orienté à capacités (eau, trafic,
            approvisionnement). Épaisseur ∝ flux, étiquette flux/capacité ; liens saturés
            (flux = capacité, les goulots d'étranglement) en couleur d'accent. Valeur dans
            `chart.flow_value`, flux par lien dans `chart.flow`.

        Example / Exemple:
            chart.max_flow('de', 'vers', 'capacite', 'Forage', 'Village')
        """
        from .. import graph as g
        self.chart_type = 'max_flow'
        self.flow_value, self.flow = g.max_flow(self.data, source, target, capacity, start, end)
        nodes, i, j, pos = self._graph_frame(source, target, capacity, layout)
        p = self._palette()
        hi = color or p[1 % len(p)]
        f, c = self.flow['flux'].to_numpy(float), self.data[capacity].to_numpy(float)
        ink = plt.rcParams['axes.labelcolor']
        full = np.isclose(f, c) & (f > 0)
        colors = [hi if s else (p[0] if v > 0 else mcolors.to_hex(mcolors.to_rgba(ink, .35), keep_alpha=True))
                  for s, v in zip(full, f)]
        self._draw_graph(nodes, pos, i, j, True, 'degree', True,
                         widths=0.8 + (max_width - 0.8) * f / max(f.max(), 1e-12), colors=colors,
                         edge_text=[f'{self._fmt(a)}/{self._fmt(b)}' for a, b in zip(np.round(f, 3), c)],
                         node_colors=[hi if n in (start, end) else p[0] for n in nodes])
        self.ax.plot([], [], color=p[0], lw=3, label='Flux (flux/capacité)')
        self.ax.plot([], [], color=hi, lw=3, label='Lien saturé')
        self.ax.set_title(f'Flot maximal : {self.flow_value:g}', loc='right', fontsize=9)
        self.ax.legend(loc='best')
        return self

    def critical_path(self, task: str, duration: str, predecessors: str,
                      show_float: bool = True, color: Optional[str] = None) -> 'Chart':
        """
        EN: Critical path (CPM / PERT) as a Gantt chart: each task from its earliest start,
            total float hatched up to its latest finish, critical tasks (zero float) in the
            accent color, dependency arrows. Schedule in `chart.schedule`, duration in
            `chart.project_duration`.
        FR: Chemin critique (CPM / PERT) en diagramme de Gantt : chaque tâche à sa date de
            début au plus tôt, marge totale hachurée jusqu'à sa fin au plus tard, tâches
            critiques (marge nulle) en couleur d'accent, flèches de dépendance. Planning dans
            `chart.schedule`, durée dans `chart.project_duration`.

        Example / Exemple:
            chart.critical_path('tache', 'duree', 'avant')
        """
        from .. import graph as g
        self.chart_type = 'critical_path'
        self.schedule, self.project_duration = g.critical_path(self.data, task, duration, predecessors)
        s = self.schedule
        p = self._palette()
        hi = color or p[1 % len(p)]
        ink = plt.rcParams['axes.labelcolor']
        y = {n: k for k, n in enumerate(s.index)}
        self.ax.barh(list(y.values()), s['duree'], left=s['debut_tot'], height=0.55,
                     color=[hi if c else p[0] for c in s['critique']], zorder=2)
        if show_float:
            m = s[s['marge'] > 1e-9]
            self.ax.barh([y[n] for n in m.index], m['marge'], left=m['fin_tot'], height=0.55,
                         facecolor='none', edgecolor=ink, hatch='///', lw=0.6, zorder=2)
        for n, row in s.iterrows():  # dépendance : flèche verticale depuis la fin du prédécesseur
            for q in row['predecesseurs']:
                xq, sign = s.at[q, 'fin_tot'], np.sign(y[n] - y[q])
                self.ax.annotate('', xy=(xq, y[n] - 0.3 * sign), xytext=(xq, y[q] + 0.3 * sign),
                                 zorder=1, arrowprops=dict(arrowstyle='-|>', color=ink, lw=0.7,
                                                           alpha=0.6, shrinkA=0, shrinkB=0))
                if row['debut_tot'] > xq + 1e-9:     # attente avant le début de la tâche
                    self.ax.plot([xq, row['debut_tot']], [y[n] - 0.3 * sign] * 2, color=ink,
                                 lw=0.7, ls=':', alpha=0.6, zorder=1)
        self.ax.set_yticks(list(y.values()), list(y))
        self.ax.invert_yaxis()
        self.ax.axvline(self.project_duration, color=ink, ls='--', lw=0.8)
        self.ax.set_xlabel(f'Temps ({duration})')
        self.ax.grid(False, axis='y')
        handles = [plt.Rectangle((0, 0), 1, 1, color=hi, label='Tâche critique'),
                   plt.Rectangle((0, 0), 1, 1, color=p[0], label='Tâche non critique')]
        if show_float:
            handles.append(plt.Rectangle((0, 0), 1, 1, facecolor='none', edgecolor=ink,
                                         hatch='///', label='Marge totale'))
        self.ax.legend(handles=handles, ncol=3, frameon=False, **self._legend_below())
        self.ax.set_xlim(0, self.project_duration * 1.04)
        return self

    def tsp_route(self, x: str, y: str, labels: Optional[str] = None, start=None,
                  closed: bool = True, color: Optional[str] = None) -> 'Chart':
        """
        EN: Traveling salesman tour: shortest round trip visiting every point once (nearest
            neighbour + 2-opt heuristic, Euclidean distance). Visit numbers on the points.
            Order in `chart.tour` (labels or row indices), length in `chart.tour_length`;
            column `ordre` added to `chart.tour_table` (usable with route_map).
        FR: Tournée du voyageur de commerce : le plus court circuit passant une fois par
            chaque point (heuristique plus proche voisin + 2-opt, distance euclidienne).
            Numéros de passage sur les points. Ordre dans `chart.tour` (étiquettes ou indices),
            longueur dans `chart.tour_length` ; colonne `ordre` dans `chart.tour_table`
            (réutilisable avec route_map).

        Example / Exemple:
            chart.tsp_route('x', 'y', labels='client', start='Dépôt')
        """
        from .. import graph as g
        self.chart_type = 'tsp_route'
        d = self.data.reset_index(drop=True)
        names = d[labels].tolist() if labels else list(d.index)
        s0 = names.index(start) if start is not None else 0
        order, self.tour_length = g.tsp(d[[x, y]].to_numpy(float), s0, closed)
        self.tour = [names[k] for k in order]
        self.tour_table = d.iloc[order].assign(ordre=range(1, len(order) + 1))
        p = self._palette()
        c = color or p[0]
        pts = d[[x, y]].to_numpy(float)[order + ([order[0]] if closed else [])]
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            self.ax.annotate('', xy=(xb, yb), xytext=(xa, ya), zorder=1,
                             arrowprops=dict(arrowstyle='-|>', color=c, lw=1.8,
                                             shrinkA=7, shrinkB=7, mutation_scale=12))
        self.ax.scatter(d[x], d[y], s=60, color=c, zorder=2,
                        edgecolors=plt.rcParams['axes.facecolor'])
        self.ax.scatter(*pts[0], s=160, marker='s', color=p[1 % len(p)], zorder=3, label='Départ')
        for rank, k in enumerate(order, 1):
            txt = f'{rank}. {names[k]}' if labels else str(rank)
            self.ax.annotate(txt, (d.at[k, x], d.at[k, y]), xytext=(6, 6), textcoords='offset points',
                             fontsize=8, path_effects=self._halo(), zorder=4)
        self.ax.plot([], [], color=c, lw=1.8, label=f'Tournée : {self.tour_length:.4g}')
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        self.ax.legend(loc='best')
        return self

    def arc_diagram(self, source: str, target: str, weight: Optional[str] = None,
                    order: Optional[List] = None, max_width: float = 8.0,
                    labels: bool = True) -> 'Chart':
        """
        EN: Arc diagram: nodes aligned on a line, one arc per link, width ∝ `weight`. Links
            going right are drawn above, links going left below — the direction of movements
            (migrations, transfers between sites) reads at a glance. `order`: node order.
        FR: Diagramme en arcs : nœuds alignés sur une ligne, un arc par lien, épaisseur ∝
            `weight`. Les liens vers la droite passent au-dessus, ceux vers la gauche en
            dessous — le sens des mouvements (migrations, transferts entre sites) se lit d'un
            coup d'œil. `order` : ordre des nœuds.

        Example / Exemple:
            chart.arc_diagram('depart', 'arrivee', weight='effectif')
        """
        from matplotlib.patches import Arc
        from .. import graph as g
        self.chart_type = 'arc_diagram'
        nodes, i, j = g._index(self.data, source, target)
        if order is not None:
            missing = set(nodes) - set(order)
            if missing:
                raise ValueError(f'order ne contient pas : {sorted(map(str, missing))}')
            nodes = [n for n in order if n in set(nodes)]
            idx = {n: k for k, n in enumerate(nodes)}
            i = self.data[source].map(idx).to_numpy()
            j = self.data[target].map(idx).to_numpy()
        w = self.data[weight].to_numpy(float) if weight else np.ones(len(i))
        widths = 0.8 + (max_width - 0.8) * w / w.max()
        p = self._palette()
        top = 0.0
        for a, b, lw in zip(i, j, widths):
            span = abs(b - a)
            up = b > a
            self.ax.add_patch(Arc(((a + b) / 2, 0), span, span, theta1=0 if up else 180,
                                  theta2=180 if up else 360, lw=lw, alpha=0.7,
                                  color=p[0] if up else p[1 % len(p)]))
            top = max(top, span / 2)
        deg = np.bincount(np.concatenate([i, j]), minlength=len(nodes))
        self.ax.scatter(range(len(nodes)), np.zeros(len(nodes)), s=40 + 160 * deg / deg.max(),
                        color=plt.rcParams['axes.labelcolor'], zorder=3)
        if labels:
            for k, n in enumerate(nodes):
                self.ax.annotate(str(n), (k, 0), xytext=(0, -9), textcoords='offset points',
                                 ha='center', va='top', fontsize=8, path_effects=self._halo(),
                                 zorder=4)
        self.ax.set_xlim(-0.7, len(nodes) - 0.3)
        self.ax.set_ylim(-top * 1.1 - 0.5, top * 1.1 + 0.5)
        self.ax.set_aspect('equal')
        self.ax.set_axis_off()
        self.ax.plot([], [], color=p[0], lw=3, label='Vers la droite (au-dessus)')
        self.ax.plot([], [], color=p[1 % len(p)], lw=3, label='Vers la gauche (en dessous)')
        self.ax.legend(loc='upper left', frameon=False)
        return self
