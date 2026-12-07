# Ponderada abM · Transformer em PyTorch

**Amanda Cristina · Matrícula A2025.1A.0133**

O abM pede para identificar a letra que aparece `gap` posições antes do marcador `M`. Minha matrícula gera a variante com `gap = 5`, `k = 3` letras (`a`, `b`, `c`) e semente `509527`. Por exemplo, em `b a c a b M c a`, o `M` está no índice 5 e a resposta é `b`, que está no índice `5 - 5 = 0`.

## Devlog da atividade

1. **Comecei pelos dados da minha variante.** Usei o gerador do starter para criar as sequências, obter os rótulos a partir da posição do `M` e treinar os modelos. As divisões do notebook têm 8.000 exemplos por conjunto de treino e 2.000 por conjunto de teste. [`abm.py`](abm.py)
2. **Montei a codificação posicional e a atenção.** A codificação intercala seno e cosseno em frequências diferentes e entra somada ao embedding de cada token, multiplicada pela escala posicional. Na autoatenção, projetei os vetores de consulta (`Q`), chave (`K`) e valor (`V`) e os dividi em cabeças. Cada cabeça calcula `QKᵀ / √d_cabeça`, aplica softmax sobre as chaves e usa os pesos para combinar os valores. As saídas das cabeças são reunidas e projetadas de volta para a dimensão do modelo. [`modelo.py`](modelo.py)
3. **Completei o bloco do encoder.** Cada bloco normaliza os vetores antes da atenção e soma a saída da atenção aos vetores originais. Em seguida, normaliza o resultado antes da rede feed-forward e faz uma segunda soma residual. A estrutura do Transformer fornecida pelo starter reúne dois desses blocos, aplica a normalização final e classifica a letra a partir do vetor na posição do `M`.
4. **Implementei as duas análises.** A regra da maioria conta as letras de cada sequência, desconsiderando o marcador. Em caso de empate, escolhe o menor ID. No teste de troca, faço duas cópias da sequência e substituo o símbolo na posição escolhida por `(s + 1) % k`. Em uma cópia, troco a letra-alvo. Na outra, troco a vizinha anterior ao alvo, ou a seguinte se o alvo estiver no índice zero. Comparo a previsão após a troca do alvo com a nova letra e a previsão após a troca da vizinha com a previsão original. [`analise.py`](analise.py)
5. **Validei o código e rodei os experimentos.** Os 20 testes passaram. Em seguida, executei as 14 células de código com minha matrícula. O notebook reúne o modelo sem posição, a variação de escala, o teste de posições inéditas do `M`, os mapas de atenção, o teste de troca e a comparação com a RNN simples e a LSTM em 16 e 40 tokens. O notebook guarda as saídas e o JSON reúne as métricas. [`testes/`](testes/) · [`ponderada.ipynb`](ponderada.ipynb) · [`resultados.json`](resultados.json)

Na configuração do starter, os embeddings têm dimensão 32 e o encoder tem dois blocos, cada um com duas cabeças e uma rede feed-forward de dimensão interna 64. O treino usou Adam, entropia cruzada, taxa de aprendizagem `0,003`, lote de 128 e 30 épocas por modelo.

## Instalação e execução

### Ambiente e testes

Na raiz do repositório, crie um ambiente virtual e instale PyTorch, NumPy, Matplotlib, pytest e Jupyter a partir do arquivo de dependências. O comando da suíte é `python -m pytest testes -q`, usando o Python do ambiente virtual. [`requirements.txt`](requirements.txt)

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest testes -q
```

**Linux ou macOS**

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pytest testes -q
```

### Notebook

Abra `ponderada.ipynb` no Jupyter com o kernel do ambiente virtual. A primeira célula já contém minha matrícula. Use **Run All** para executar as células em ordem e salve o notebook ao final. Para fazer o mesmo pelo terminal, a partir da raiz do projeto, rode um dos comandos abaixo. As variáveis de ambiente configuram as quatro threads de CPU usadas na execução registrada.

**Windows (PowerShell)**

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 ponderada.ipynb
```

**Linux ou macOS**

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ./.venv/bin/python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 ponderada.ipynb
```

Uma nova execução salva as novas saídas no notebook e sobrescreve `resultados.json`. A execução registrada levou 5,3 minutos em CPU, com Python 3.12.10 e PyTorch 2.15.0+cpu.

### Caderno

O caderno HTML distribuído com a atividade abre diretamente no navegador. Os quadros com dados do experimento usam os números da última célula do notebook. O `gap` e o `k` aparecem na seção 0. Após o preenchimento individual, o botão **Baixar PDF** abre a impressão do navegador com o registro de preenchimento. O PDF da entrega é salvo na raiz do repositório como `caderno.pdf`.

## Respostas da atividade

### 1. Um Transformer resolve o abM melhor que uma RNN?

Na minha execução, os três modelos empataram em 16 tokens. Em 40 tokens, o Transformer ficou 66,35 pontos percentuais acima da RNN simples e 0,35 ponto percentual acima da LSTM, uma diferença de sete acertos no teste de 2.000 exemplos. Os três modelos foram treinados do zero em cada comprimento. [Resultados da execução](resultados.json)

| Modelo | Parâmetros | Acurácia em 16 tokens | Acurácia em 40 tokens |
| --- | ---: | ---: | ---: |
| Transformer | 17.379 | 100% | 100% |
| RNN simples | 12.899 | 100% | 33,65% |
| LSTM | 16.019 | 100% | 99,65% |
| Regra da maioria | — | 46,15% | 41,15% |

Com 40 tokens, a RNN simples ficou perto do acaso (33,33%). Da menor para a maior faixa de distância entre o alvo e o fim da sequência, as acurácias foram 34,46%, 32,61%, 32,91% e 35,06%. O desempenho ficou baixo nas quatro faixas, com oscilações conforme a distância.

### 2. O que os meus números sustentam, e o que não sustentam?

**A posição fez diferença nesta execução.** Sem codificação posicional, a acurácia foi de 45,60%, próxima dos 46,15% da regra da maioria. As duas previsões coincidiram em 87,05% dos exemplos. Esse resultado é compatível com o uso da frequência das letras quando a ordem está indisponível. Com escala `0,1`, a acurácia foi de 50,35%. Com `0,3`, `1` e `3`, chegou a 100%. Cada escala foi rodada com uma semente fixa distinta, então os números descrevem os treinos realizados.

**A generalização dependeu das posições de treino.** No teste padrão, o Transformer completo acertou 100%, com 0% de sequências idênticas entre treino e teste. Isso sustenta que ele acertou em combinações novas da mesma distribuição. Quando o treino ficou restrito ao `M` antes do índice 11, a acurácia foi de 100% nas posições vistas e 33,00% nos índices inéditos de 11 a 15, perto do acaso. Essas posições também deslocam o alvo para índices absolutos inéditos. O resultado limita a conclusão sobre aprender uma regra que funciona em qualquer posição.

**Os mapas e as trocas mostram dependência do alvo nas condições testadas.** As cabeças da camada 0 deram ao alvo pesos médios de 11,87% e 16,11%. Na camada 1, os pesos foram de 99,14% e 95,41%, frente aos 6,25% da atenção uniforme. Ao trocar a letra-alvo, o modelo completo respondeu com a nova letra em 100% dos exemplos. Ao trocar só a vizinha de controle, as previsões mudaram em 0%. Sem posição, esses valores foram 45,05% e 21,50%, respectivamente. A troca testa a sensibilidade da saída a essas duas intervenções específicas. Identificar o papel causal de cada cabeça exigiria mexer no modelo internamente.

**A comparação entre arquiteturas tem alcance limitado.** Em cada comprimento, os modelos usaram os mesmos dados e número de épocas. A contagem de parâmetros e o ponto de leitura variaram. O Transformer classificou no `M` e as RNNs no último passo. Os resultados descrevem uma execução por configuração, com a minha variante. Uma conclusão geral sobre superioridade entre arquiteturas ou sobre a estabilidade da diferença para a LSTM exigiria repetir a comparação com outras sementes e variantes. Para medir se um modelo treinado em 16 tokens se adapta a 40, seria preciso avaliá-lo nesse comprimento sem novo treino.
