"""Gini index computation package."""

from .pipeline import (GiniPipeline, InterpolationMethod, QuadratureMethod,
                       GiniResult, compare_all_methods, print_comparison_table)
from .uncertainty import (BootstrapResult, bootstrap_gini, parametric_bootstrap_gini,
                          sensitivity_analysis, error_propagation_analysis)

__all__ = [
    'GiniPipeline',
    'InterpolationMethod',
    'QuadratureMethod',
    'GiniResult',
    'compare_all_methods',
    'print_comparison_table',
    'BootstrapResult',
    'bootstrap_gini',
    'parametric_bootstrap_gini',
    'sensitivity_analysis',
    'error_propagation_analysis',
]