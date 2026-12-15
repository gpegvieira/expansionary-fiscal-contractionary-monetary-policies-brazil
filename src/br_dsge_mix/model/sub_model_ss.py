
"""
Submódulo model_ss
Descrição: Este módulo implementa os algoritmos de resolução do estado estacionário. Referente ao FR-04.
Autor: Franco Mendes de Souza
Data: 14/12/2026
Versão: 0.0.1.
"""

import numpy as np


def compute_jacobian(
    residual_func, y: np.ndarray, theta, eps: float = 1e-8
) -> np.ndarray:
  
  """
  
      Calcula a matriz Jacobiana numericamente via diferenças finitas.
  
  """
  n = len(y)
  J = np.zeros((n, n), dtype=float)
  f0 = residual_func(y, theta)

  for j in range(n):
    # Passo adaptativo proporcional à magnitude de y[j] para evitar perda de precisão
    h = eps * max(abs(y[j]), 1.0)
    y_perturbed = y.copy()
    y_perturbed[j] += h

    f_perturbed = residual_func(y_perturbed, theta)
    J[:, j] = (f_perturbed - f0) / h

  return J




def solve_steady_state(
    residual_func, # função F(y, theta) -> np.ndarray de resíduos (tamanho n)
    y0: np.ndarray, # chute inicial (np.ndarray de tamanho n)
    theta, # parâmetros estruturais do modelo (dict, array ou objeto)
    tol: float = 1e-10, # tolerância para a norma infinito
    max_iter: int = 100, # Número máximo de iterações
    use_log: bool = False, # Se True, resolve em x = ln(y) para garantir y > 0.
) -> np.ndarray:
  """

    Solver de Estado Estacionário Determinístico via Newton-Raphson.
  
  """
  # 1. Se use_log=True, transforma o domínio para evitar valores negativos em C, K, Y, etc.
  if use_log:
    if np.any(y0 <= 0):
      raise ValueError(
          "Chute inicial y0 deve ser estritamente positivo quando use_log=True."
      )
    x = np.log(y0.astype(float))
    target_func = lambda x_val, th: residual_func(np.exp(x_val), th)
  else:
    x = y0.astype(float).copy()
    target_func = residual_func

  # 2. Execução iterada do método de Newton_Raphson e do teste de parada.
    
  for iteration in range(max_iter):

    # 2.1. Prepração das variáveis  
      
    f_val = target_func(x, theta)
    inf_norm = np.max(np.abs(f_val))

    # 2.2. Execução do teste do critério de parada: ||F(y_ss, theta)||_inf < 10^-10
    
    if inf_norm < tol:
      y_ss = np.exp(x) if use_log else x
      return y_ss

    # 2.3. Computação da matriz Jacobiana utilizando a função compute_jacobian().
      
    J = compute_jacobian(target_func, x, theta)

    # 2.4. Resolve o sistema linear J * dx = -F
      
    try:
      dx = np.linalg.solve(J, -f_val)
    except np.linalg.LinAlgError:
      raise RuntimeError(
          f"Jacobiana singular na iteração {iteration}. Verifique equações redundantes."
      )

    # 2.5. Executa o Line Search (Damping), para reduzir o passo se o erro não diminuir
    alpha = 1.0
    while alpha > 1e-6:
      x_next = x + alpha * dx
      f_next = target_func(x_next, theta)

      # Verifica se não gerou NaN/Inf e se a norma infinito realmente caiu
      if np.all(np.isfinite(f_next)) and np.max(np.abs(f_next)) < inf_norm:
        break
      alpha *= 0.5
    else:
      raise RuntimeError(
          "Line search falhou: o solver não encontrou direção de descida."
      )

    # 2.6. Redefine o x com o incremento, para que o novo valor seja utilizado na próxima iteração.
      
    x = x_next

  # 3. Caso o loop esgote o limite de iterações máximas sem conseguir atingir o critério de parada.  
    
  raise RuntimeError(
      f"Limite de iterações atingido. O solver não convergiu após {max_iter} iterações."
  )
