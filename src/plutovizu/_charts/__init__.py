"""Méthodes de Chart réparties par domaine (usage interne).

Chart hérite de tous ces mixins : `from plutovizu import Chart` reste la seule
entrée publique, et chaque méthode s'appelle comme avant.
"""
from .base import BasicChartsMixin
from .stats import StatsMixin
from .plots import MatplotlibChartsMixin
from .climate import ClimateMixin
from .soil import SoilMixin
from .graphs import GraphsMixin
from .maps import MapsMixin
from .ecology import EcologyMixin
from .text import TextMixin
from .complex import ComplexChartsMixin
from .seaborn import SeabornMixin
from .narrative import NarrativeMixin
from .animation import AnimationMixin

__all__ = [
    'BasicChartsMixin',
    'StatsMixin',
    'MatplotlibChartsMixin',
    'ClimateMixin',
    'SoilMixin',
    'GraphsMixin',
    'MapsMixin',
    'EcologyMixin',
    'TextMixin',
    'ComplexChartsMixin',
    'SeabornMixin',
    'NarrativeMixin',
    'AnimationMixin',
]
