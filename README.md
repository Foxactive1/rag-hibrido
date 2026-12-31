# Motor de busca híbrida para RAG — pacote corrigido

Recuperação híbrida (vetorial + SQL) com roteamento por intenção,
preservando a arquitetura original:

```
pergunta ─> NLParser (Groq: intent + filtros) ─> QueryPlanner (estratégia)
        ─> VectorEngine (cosseno NumPy) + SQLEngine (SQLite, metadados JSON)
        ─> Ranker (fusão weighted_sum / RRF / Borda / CombSUM)
        ─> AnswerBuilder (template + fontes) ─> QueryResult
```

`vetor_hibrido.py` (`TermuxSafeVectorDB`, JSON + NumPy) continua como
peça separada, pensada para Termux/Android. `embedder.py` é novo: um
embedder lexical determinístico para a demo rodar offline — troque por
um modelo de embeddings real em produção, mantendo a interface.

## Como rodar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py          # demo offline, sem chave
pip install pytest
python -m pytest -q     # suíte completa de testes
```

Sem `GROQ_API_KEY`, o parser usa o fallback determinístico (intent
`general`, sem filtros, estratégia vetorial). Com a chave no ambiente
ou num `.env` (veja `.env.example`), o parsing usa a LLM e queries
factuais com filtro passam a rodar em modo híbrido.

Modelos Groq padrão: `openai/gpt-oss-20b` (parser) e
`openai/gpt-oss-120b` (principal). Os antigos `llama3-*-8192` foram
desligados em 30/08/2025 e seus substitutos em 16/08/2026
(console.groq.com/docs/deprecations). Ambos são configuráveis por
`GROQ_PARSER_MODEL` / `GROQ_MODEL`.

## Correções aplicadas (todas com teste de regressão)

Bloqueios que impediam rodar:
- `vector_engine.py` não importava (`Dict`/`Any` sem import).
- `Ranker` não instanciava (`_borda_count_fusion`/`_comb_sum_fusion`
  referenciados e inexistentes) — implementados, com score em [0, 1]
  em todos os métodos de fusão.
- `planner.py` quebrava no primeiro `plan()` (`Intent` sem import) e o
  intent `procedural` não tinha regra, peso nem threshold.
- `fetch_hybrid` esperava dict mas recebia `VectorResult`, usava
  sintaxe inválida no SQLite e descartava o id 0.
- Caminho assíncrono híbrido (o padrão) passava argumento a mais para
  `fetch_hybrid`: TypeError em toda query híbrida.
- Tratador de erro montava `execution_plan={}` inválido.
- Busca vetorial só varria os primeiros `top_k` vetores e o
  `lru_cache` quebrava com embedding em lista.
- `SQLEngine` com `:memory:` criava a tabela numa conexão e consultava
  em outra vazia.

Segurança:
- **Injeção SQL via chave de filtro fechada.** A chave vem do JSON da
  LLM e era interpolada na query; agora só passa na allowlist
  `[A-Za-z0-9_]` com valor escalar parametrizado, validado no parser e
  de novo no engine. LIKE escapa `%`, `_` e `\`.

Qualidade:
- `distance_threshold` do plano agora é aplicado (e recalibrado: os
  valores estavam invertidos para distância = 1 − cosseno).
- Confiança do `AnswerBuilder` em [0, 1] e comparável entre fusões;
  contexto preserva pontuação; `templates_path` carrega JSON de
  verdade; métricas contam híbrido separadamente.
- Recência do Ranker sem divisão por zero/score negativo.
- Caches limitados e sem contaminação por mutação de `doc.score`.
- Pydantic v2 (`field_validator`, `SettingsConfigDict`), sem warnings
  de depreciação.
- Ingestão de verdade (`add_document(s)`, `add_embeddings`) e demo
  ponta a ponta com documentos semeados e pergunta embeddada — nada
  de embedding aleatório.
- `TermuxSafeVectorDB`: cosseno vetorizado seguro para vetor zero,
  validação de dimensão, salvamento atômico, base corrompida não
  derruba a construção.

## Limites honestos

- Sem `GROQ_API_KEY`, a resposta é extrato por template. Com a chave,
  a síntese é feita pela LLM citando as fontes [1], [2]...
- O `HashingEmbedder` é lexical (bag-of-words), não semântico. Para
  busca semântica local: `ollama pull nomic-embed-text` e
  `EMBEDDER=ollama` no `.env` (módulo `ollama_embedder.py`, compartilhado
  com o innova-mentor-local). Índice salvo em outra dimensão é
  reconstruído automaticamente na carga.
- O índice vetorial é NumPy em memória (busca exata); para escala,
  troque o `VectorEngine` por FAISS/pgvector mantendo a interface.
- `entities` do parser continua vazio; a confiança é heurística.

## Camada web (Flask)

```bash
python app.py   # http://127.0.0.1:5000  (chat)  e  /admin  (upload)
```

- `POST /api/chat` `{mensagem}` → `{resposta, estrategia_adotada,
  fontes_usadas, tempo_execucao_ms, confianca, fontes}`.
- `POST /admin/upload` (multipart `arquivo_pdf`, `categoria`, `autor`)
  → `{mensagem, chunks_total}`. O PDF é fatiado com sobreposição,
  embeddado e indexado no SQLite + índice vetorial persistido
  (`documents.db` + `vector_index.npy`, recarregados na subida).
  Upload repetido do mesmo arquivo não duplica (hash SHA-256).
- Segurança: defina `ADMIN_TOKEN` e informe o token no painel; sem
  ele, upload só é aceito de localhost. PDF validado por magic bytes,
  limite de 10 MB, templates sem `innerHTML` com dado do servidor.
- Na primeira subida com base vazia, semeia os 4 documentos de
  exemplo (`RAG_SEED_DEMO=0` desliga).

## Síntese LLM com citações

Com `GROQ_API_KEY` definida e documentos recuperados, o
`AnswerBuilder` sintetiza a resposta com o modelo principal
(`GROQ_MODEL`, padrão `openai/gpt-oss-120b`), citando cada afirmação
como `[1]`, `[2]`... A API devolve `modo_resposta` (`llm` ou
`template`), `citacoes` e a lista `fontes`; o chat exibe as fontes
numeradas abaixo da resposta.

Garantias:
- Fonte é conteúdo não confiável (upload): vai delimitada no prompt
  com instrução de ignorar comandos dentro dela.
- Citação para fonte inexistente é removida; síntese sem nenhuma
  citação válida é descartada e vale o extrato por template.
- Erro da API, ausência de chave ou de documentos também caem no
  template, sem quebrar a resposta.
- `ENABLE_LLM_SYNTHESIS=false` desliga a síntese; `SYNTHESIS_MAX_TOKENS`
  limita o tamanho da resposta.

## Hardening operacional

Esta branch adiciona limites de requisição para API/chat/upload (Flask-Limiter),
proteção da extração de PDF (200 páginas e 2.000.000 caracteres), bloqueio de
PDFs criptografados e sincronização thread-safe das operações de leitura/escrita
do índice NumPy dentro do mesmo processo.

Consulte [docs/OPERACAO_PRODUCAO.md](docs/OPERACAO_PRODUCAO.md) antes do deploy.
Em produção com Neon, desative a base demonstrativa (`RAG_SEED_DEMO=0`) e use
Redis compartilhado para rate limiting distribuído.

**Limitação ainda existente:** o índice NumPy não é compartilhado entre workers
ou instâncias. Até a migração e validação do pgvector, mantenha uma única
instância/worker. O PostgreSQL continua sendo a fonte persistente dos textos;
o arquivo vetorial é apenas cache reconstruível.


## Pesquisa web opcional (AgentAPIGate)

A branch `feature/agentapigate-web-retrieval` adiciona pesquisa Google externa opcional ao `POST /api/chat`. Configure `AAG_API_KEY` e `WEB_SEARCH_ENABLED=true` no ambiente de staging para ativar. Os resultados HTTP(S) são normalizados, limitados, deduplicados por hash e indexados automaticamente na persistência já configurada (Neon quando `DATABASE_URL` estiver presente). A API mantém os campos existentes; `fontes` recebe campos adicionais `url`, `titulo` e `origem`. Se a chave estiver ausente, a flag estiver desligada ou a pesquisa falhar, o RAG interno continua operando.

Veja [docs/AGENTAPIGATE_WEB_RETRIEVAL.md](docs/AGENTAPIGATE_WEB_RETRIEVAL.md) para configuração, segurança e testes.


## Consistência de ingestão e pesquisa externa

A ingestão de chunks é executada em lote transacional no SQLite/Neon,
incluindo os embeddings e a identidade do modelo. Em caso de falha SQL,
o índice vetorial do processo é restaurado para o estado anterior.
A pesquisa AgentAPIGate limita consultas e resultados, rejeita URLs com
credenciais embutidas e destinos locais/reservados e mantém hash de
conteúdo para deduplicação.

**Limitação operacional:** o índice NumPy permanece local ao processo.
Até pgvector ser implementado e validado, use um único worker e uma única
instância para evitar divergência entre índices. Neon garante persistência
dos documentos, não sincronização do índice vetorial entre processos.
