class BlanchardKahnException(Exception):
    """Excecao para modelos sem solucao unica ou determinada.

O DSGE-solver deve lancar esta excecao quando o modelo falhar nas
condicoes econometricas esperadas, como:
- ausencia de uma solucao de Blanchard-Kahn;
- numero incorreto de raizes estaveis;
- falta de determinacao;
- instabilidade incompatível com o espaco de estados solicitado.

Essa excecao nao representa um erro de programacao ou uma matriz invalida.
Ela indica que um vetor theta especifico produce um modelo inviavel.

Os modulos que avaliam o vetor devem transformar a excecao em rejeicao:
- `make_log_posterior` retorna -inf;
- `prior_predictive_check` contabiliza a simulacao como rejeitada.

FUNCOES E SIMBOLOS REFERENCIADOS:
- Define `BlanchardKahnException`, consumida por `prior_predictive_check` (em
  `diagnostics`) e `make_log_posterior` (em `posterior`).
- Deve constar em outro módulo:a implementação de `solve_state_space` (em outro RF/módulo)
  que lança `BlanchardKahnException` quando o modelo DSGE nao tiver solucao unica
  ou estavel.

"""