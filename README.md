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
