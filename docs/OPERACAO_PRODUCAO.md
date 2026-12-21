# Operação e deploy em produção

## Configuração mínima

- Configure `DATABASE_URL` para PostgreSQL/Neon com TLS.
- Configure `ADMIN_TOKEN` com segredo aleatório forte; nunca use o valor de exemplo.
- Configure `GROQ_API_KEY` e `JINA_API_KEY` apenas se habilitar os respectivos provedores.
- Configure `EMBEDDER=api` para embeddings semânticos em hospedagem sem Ollama.
- Por padrão, `EMBEDDER_FALLBACK=hashing` permite que o Flask inicie com busca lexical caso a API de embeddings esteja temporariamente indisponível durante a reconstrução do índice. Para exigir estritamente o provedor configurado, use `EMBEDDER_FALLBACK=none`.
- Configure `RAG_SEED_DEMO=0` em produção para não inserir documentos demonstrativos.
- Configure `RATELIMIT_STORAGE_URI` com Redis compartilhado em produção com mais de um worker ou instância.
- Mantenha segredos exclusivamente nas variáveis do provedor de hospedagem.

## Limitação operacional importante do índice atual

O PostgreSQL armazena os documentos, mas o índice vetorial NumPy continua sendo um cache carregado no processo Flask. O lock adicionado protege leituras e escritas concorrentes dentro de um único processo; ele não sincroniza workers ou instâncias diferentes.

Até a migração para um índice vetorial compartilhado (recomendação: pgvector), execute uma única instância/worker de aplicação. Não aumente workers para escalar consultas: workers independentes podem servir snapshots diferentes do índice e não enxergar uploads feitos por outro processo.

O arquivo `.npy` é reconstruível a partir dos documentos, mas não é uma fonte de verdade nem um mecanismo de sincronização distribuída.

## Limites de ingestão

- Upload HTTP: 10 MiB (incluindo multipart).
- PDF: até 200 páginas.
- Texto extraído: até 2.000.000 caracteres.
- Chat: até 2.000 caracteres por pergunta.
- Rate limits padrão: API 120/min, chat 30/min e upload 5/h por IP.

Os limites de requisição são configuráveis por `API_DEFAULT_LIMIT`, `CHAT_RATE_LIMIT` e `UPLOAD_RATE_LIMIT`. O backend de rate limit padrão é memória local; em produção distribuída use Redis via `RATELIMIT_STORAGE_URI=redis://...`.

## Próxima etapa de arquitetura

A migração para pgvector deve ser feita como uma etapa própria, com:
1. extensão e coluna vetorial com dimensão validada;
2. gravação dos chunks e embeddings na mesma transação;
3. índice HNSW/IVFFlat escolhido após benchmark;
4. busca vetorial no banco, removendo a dependência do snapshot NumPy entre workers;
5. estratégia de migração/reindexação com rollback e verificação de contagem;
6. testes de integração executados contra PostgreSQL real.

Não habilite múltiplos workers antes dessa etapa estar concluída e validada.
