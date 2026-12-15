

import model001
import numpy as np

# Exemplo de contrato que qualquer modelo do grupo deve seguir:
def rbc_steady_state_residuals(y, theta):
  C, K, L, R, W = y
  alpha = theta["alpha"]
  beta = theta["beta"]
  delta = theta["delta"]
  psi = theta["psi"]

  # Equações no estado estacionário (A_ss = 1):
  eq1 = beta * R - 1.0  # Equação de Euler
  eq2 = R - (alpha * (K ** (alpha - 1)) * (L ** (1 - alpha)) + 1 - delta)  # PMgK
  eq3 = W - ((1 - alpha) * (K**alpha) * (L ** (-alpha)))  # PMgL
  eq4 = psi * C - W * (1 - L)  # Oferta de trabalho (log-utilidade)
  eq5 = (K**alpha) * (L ** (1 - alpha)) - C - delta * K  # Restrição de recursos

  return np.array([eq1, eq2, eq3, eq4, eq5])


# Execução do teste:
theta_teste = {"alpha": 0.33, "beta": 0.99, "delta": 0.025, "psi": 1.75}
chute_inicial = np.array([1.0, 10.0, 0.3, 1.01, 2.0])

y_ss = model001.solve_steady_state(
    rbc_steady_state_residuals, chute_inicial, theta_teste, use_log=True
)
print("Estado Estacionário encontrado:", y_ss)
print(
    "Resíduo máximo (Norma Infinito):",
    np.max(np.abs(rbc_steady_state_residuals(y_ss, theta_teste))),
)
