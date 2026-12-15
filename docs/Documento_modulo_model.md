
# Documento de desenvolvimento de software para o módulo Model

## Arquitetura e funções

O módulo possuirá um arquivo principal (o módulo em si) e três submodulos, pois os códigos de cada parte do módulo tendem a serem bem extensos.

O módulo será dividido nos três seguintes submódulos:

1. Steady State: contém as funções compute_jacobian() e 
2. Rational Expectations Solution;
3. Kalman Filter;

Fará uso da biblioteca NumPy.

## Descrição dos algoritmos

### Submódulo Steady State

#### Função compute_jacobian():

Essa função recebe como argumento uma função de resíduos do módelo a ser estimado, um vetor de entrada e um vetor de parâmetros estruturais theta. Devolve como saída a matriz jacobiana calculada no ponto dado como vetor de entrada. O método utilizado no algoritmo para calcular as derivadas é o método da diferença finita:

derivada ~= (f(x + dx) - f(x) ) / dx

onde dx é uma perturbação minúscula

Um detalhe relevante no algoritmo está na primeira linha dentro do loop, que define o valor da perturbação. Esse valor é definido proporcionalmente ao valor dos dados de entrada. Isso ocorre pois caso se obtenha um incremento muito pequeno (o que pode acontecer se estivermos trabalhando com números menores que 1) o limite de casas decimais do Python pode ser esgotado e ele armazenar o incremento como 0, gerando divisões por zero, indeterminações e outras quebras de código.

#### Função solve_steady_state():

Essa é a função principal do submódulo, que implementa o algoritmo de Newton-Raphson (utilizando a função compute_jacobian()) até atingir o critério de parada ou esgotar um limite máximo de iterações.

Essa função recebe como argumento uma função de resíduos do módelo a ser estimado, um vetor de entrada e um vetor de parâmetros estruturais theta, ou seja, os mesmos argumentos que a função anterior, compute_jacobian(). Possui ainda três argumento opcionais:

1. tol: tolerência máxima permitida para a norma infinito, ou seja, o critério de parada. Valor padrão = 1e-10
2. max_iter: número máximo de iterações do algoritmo Newton_Raphson que o código irá executar antes de parar e exibir um erro. Valor padrão = 100
3. use_log: variável booleana que, se for verdadeira, implementará uma transformação logaritmica descrita a seguir. Valor padrão = False

A função retorna como saída um np.ndarray contendo o vetor com o estado estacionário do modelo.

A estrutura do algoritmo é dividida em 3 partes:

1. A primeira faz uma preparação das variáveis, fazendo uma transformação logaritmica caso use_log = True. Essa transformação consiste, simplesmente, em transformar o y do módelo em x = ln(y), e redefinir a função de resíduos para receber como entrada exp(x). Isso é importante para casos em que não podemos tolerar saídas nulas ou negativas no vetor de saída (como estoque de capital K ou consumo C negativos). Colocando um exponencial de "porteiro" na entrada da função de resíduos garante que todos os valores de entrada serão positivos (pois exponenciais são sempre positivos). Devido a isso, o palpite inicial do modelo tem de ser estritamente positivo, e devido a isso uma das primeiras coisas feitas pelo algoritmo é um teste dessa condição.
2. Executa de forma iterada o método de Newton_Raphson, bem como o teste de parada.
3. Caso o passo anterior não passe no teste do critério de parada e o número de iterações atinja o valor max_iter, essa última parte aciona uma parada e uma mensagem informado o problema.

A parte 2 no algoritmo é a mais complexa, pois implementa praticamente todo o algoritmo. É dividia nas seguintes subpartes:

1. Calcula o valor da função resíduo em uma entrada e sua norma infinito. Se for a primeira iteração, a entrada em questão é o palpite inicial (ou seu log), e se não for a primeira iteração, a entrada em questão é o resultado da iteração anterior (ou seu logaritmo).
2. Executa o teste do critério de parada, comparando a norma infinito com a variável tol. Caso passe no teste, o algoritmo é encerrado e a entrada atual do loop é retornada como saída da função. Caso não passe no teste, nenhum código é executado nesta parte.
3. Invoca a função compute_jacobian() para obter a matriz jacobiana, necessária nos cálculos do método Newton_Raphson.
4. Resolve a equação linear J*dx = -F, ou seja, implementa a iteração do método de Newton_Raphson propriamente dita. Para isso, utiliza o submódulo do NumPy np.linalg, que consiste no submódulo de algebra linear.
5. Executa o Line Search, um procedimento que visa corrigir situações em que o método Newton-Raphson pode divergir. Para isso, ele multiplica o incremento dx (obtido no passo anterior) por um valor alpha entre 0 e 1. Em seguida, calcula o valor da função de residuos na próxima iteração (com o incremento reduzido pelo alpha) e verifica se esse incremento reduziu a norma infinito em relação à iteração passada, ou seja, ele verifica se o incremento não acabou sendo grande demais, levando a norma a aumentar (deivergência). Também testa se não ocorreu algum erro gerando valores infinitos. Caso a iteração de Newton-Raphson leve a valores infinitos ou a divergência, o alpha é diminuido pela metade e o loop deste passo 5 se repete. Caso o valor de alpha diminua demais e mesmo assim as condições anteriores permaneceram iguais, o loop para e dispara uma mensagem de erro de divergência. Caso contrário (a iteração de Newton-Raphson realmente diminuiu a norma), o processo de line search é encerrado.
6. Finaliza o loop da iteração, redefinindo o valor da variável x (que é usada como entrada das funções no início do loop, e que consiste no palpite inicial na primeira iteração) como igual ao resultado final do loop, ou seja, substitui o Xn pelo Xn+1 antes de reiniciar o loop.
