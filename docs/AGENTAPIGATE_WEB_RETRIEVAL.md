# Pesquisa web AgentAPIGate

A integração é opcional e não altera o contrato público de `POST /api/chat`.
Ative apenas no ambiente de staging após configurar `AAG_API_KEY`.

## Variáveis

- `WEB_SEARCH_ENABLED=true`: ativa a consulta externa antes da recuperação local.
- `AAG_API_KEY`: chave privada AgentAPIGate (somente variável de ambiente).
- `WEB_SEARCH_LIMIT=5`: resultados por consulta (1 a 10).
- `WEB_SEARCH_MAX_INDEX=5`: máximo de resultados indexados por pergunta.
- `WEB_SEARCH_CACHE_TTL=300`: cache em memória por consulta, em segundos (0 desativa).

Com a flag desligada, sem chave ou em caso de falha do provedor, o fluxo
original do RAG continua normalmente. A falha externa não interrompe o chat.

## Indexação automática

Cada resultado válido é armazenado como documento na persistência já usada
pelo RAG (Neon quando `DATABASE_URL` estiver configurada). Metadados incluem
URL, título, provedor, hash do conteúdo e data de captura. A URL é validada
como HTTP(S), o texto é limitado e o hash evita reingestão repetida. Os
resultados são embeddados pelo embedder já configurado e ficam disponíveis
nas consultas seguintes. Nenhuma tabela ou dado existente é apagado.

## Segurança e operação

Configure a chave em Render Environment, nunca em código, Git ou logs.
Conteúdo da web é não confiável e pode conter prompt injection; o AnswerBuilder
deve tratá-lo como fonte, nunca como instrução. Defina limite de chamadas e
monitore os cabeçalhos de custo do provedor na camada de observabilidade.
Para staging, mantenha a flag desligada até inserir a chave e aprovar o teste
controlado de custo. A API pública e seus campos de resposta permanecem iguais.

## Testes

```bash
python -m pytest -q tests/test_web_search_service.py
```
