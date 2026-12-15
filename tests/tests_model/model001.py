
"""
Módulo model
Autor: Franco Mendes de Souza
Data: 14/12/2026
Versão: 0.0.1.
"""

import sub_model_ss001 as ss

def solve_steady_state(
    residual_func, 
    y0,
    theta, 
    tol: float = 1e-10, 
    max_iter: int = 100, 
    use_log: bool = False, 
):
    return ss.solve_steady_state(residual_func, y0, theta, tol, max_iter, use_log)

