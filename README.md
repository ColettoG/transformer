# Análise do notebook: Neural machine translation with a Transformer and Keras

Este README resume os pontos positivos e negativos do código presente em `transformer.ipynb`, que implementa um Transformer para tradução PT→EN usando TensorFlow/Keras.

## Pontos positivos
- Arquitetura modular e didática: classes bem separadas (`PositionalEmbedding`, `GlobalSelfAttention`, `CausalSelfAttention`, `FeedForward`, `EncoderLayer`, `DecoderLayer`, `Encoder`, `Decoder`, `Transformer`).
- Boas práticas no núcleo do modelo: residuals (Add & Norm), `LayerNormalization`, `Dropout`, escalonamento de embeddings com `sqrt(d_model)`.
- Uso de `tf.keras.layers.MultiHeadAttention` com atenção causal no decodificador e self-attention global no codificador.
- Pipeline de dados com `tf.data` (`batch`, `map` com AUTOTUNE e `prefetch`) que facilita treinamento eficiente.
- Tokenização subword pronta via `SavedModel` (Português e Inglês), com utilitários de `tokenize`, `detokenize` e `lookup`.
- Rotina de inferência completa (`Translator`) e exportação do modelo (`ExportTranslator`) para `SavedModel`.
- Visualização de pesos de atenção (facilita interpretabilidade e depuração).


## Pontos negativos e limitações
- Dependência de downloads em tempo de execução (TFDS e tokenizers do GCS) dificulta execução offline e controle de versões dos dados/tokenizadores.
- Reprodutibilidade incompleta: ausência de definição de semente aleatória; resultados podem variar entre execuções.
- Avaliação limitada: usa apenas `masked_accuracy`; não há métricas padrão de tradução (por exemplo, BLEU/chrF) nem avaliação no conjunto de teste.
- Treinamento potencialmente longo sem callbacks (sem `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`) e sem salvamento de histórico/curvas.
- Inferência ineficiente e simplificada: decoding guloso (`argmax`) sem beam search; não há cache de chaves/valores entre passos; laço não otimizado para apenas o último passo.
- Inconsistência leve entre texto e código: a seção de dados menciona `cache()`, mas a função `make_batches` não inclui `.cache()`.
- Máscaras implícitas: dependem da propagação de máscaras do Keras; não há passagem explícita de `attention_mask` no cross-attention, o que pode dificultar ajustes finos.
- Hiperparâmetros rígidos em pontos: `MAX_TOKENS=128` e `positional_encoding` com comprimento fixo (2048) — pode desperdiçar memória para sequências curtas e limitar comprimentos longos.
- Boas práticas de engenharia ausentes: tudo está num notebook (sem pacote/script), não há testes automatizados, nem integração contínua; difícil reutilização em produção.
- Otimizações faltantes: sem mixed precision, clipping de gradiente, label smoothing, ou estratégias distribuídas (Mirrored/TPU) para acelerar/estabilizar o treinamento.
