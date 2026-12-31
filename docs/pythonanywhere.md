# rag-hibrido no PythonAnywhere, ligado ao GitHub

Fluxo: push na `main` do GitHub → webhook chama
`POST /github-webhook` → o app roda `git pull` no checkout local →
você recarrega o web app na aba Web. O reload continua manual: o
PythonAnywhere não reinicia a aplicação sozinho a cada pull.

## 1. Clonar no console Bash

No PythonAnywhere, abra um console **Bash**:

```bash
git clone https://github.com/Foxactive1/rag-hibrido.git
cd rag-hibrido
```

O repositório é público, então não precisa de token para clonar nem
para o `git pull` do webhook. Nunca cole token no chat nem commite
token no repositório.

## 2. Virtualenv e dependências

```bash
mkvirtualenv --python=/usr/bin/python3.10 rag-hibrido
pip install -r requirements.txt
```

(Use a versão de Python mais nova disponível na sua conta.) Na aba
**Web**, aponte o campo *Virtualenv* para esse ambiente
(`/home/SEU-USUARIO/.virtualenvs/rag-hibrido`).

## 3. Arquivo WSGI e variáveis de ambiente

Na aba **Web**, abra o arquivo WSGI da aplicação e substitua o
conteúdo pelo de `wsgi_pythonanywhere.py` (na raiz do repo), trocando
`SEU-USUARIO` pelo seu usuário. É nesse arquivo — só no servidor —
que entram os valores das variáveis, descomentando as linhas
`os.environ[...]`:

| Variável | Para quê |
|---|---|
| `DATABASE_URL` | Neon/Postgres externo (recomendado: documentos e embeddings persistem) |
| `ADMIN_TOKEN` | Protege `POST /admin/upload`; sem ele, upload remoto é recusado |
| `GITHUB_WEBHOOK_SECRET` | Segredo do webhook; sem ele, a rota recusa tudo |
| `EMBEDDER=api` + `JINA_API_KEY` | Embeddings semânticos via API da Jina |
| `GROQ_API_KEY` | Síntese da resposta com citações |
| `RAG_PROJECT_DIR` | Pasta do checkout (o exemplo já define) |
| `RAG_DB_PATH` / `RAG_INDEX_PATH` | SQLite e cache de vetores locais (o exemplo já define) |

Alternativa: um arquivo `.env` na pasta do projeto (o `config.py` lê).
Ele está no `.gitignore` — não commite.

## 4. Webhook no GitHub

No repositório: **Settings → Webhooks → Add webhook**.

- **Payload URL:** `https://SEU-USUARIO.pythonanywhere.com/github-webhook`
- **Content type:** `application/json`
- **Secret:** o mesmo valor de `GITHUB_WEBHOOK_SECRET` (gere um longo
  e aleatório; ele não vai para o chat nem para o repo)
- **Eventos:** somente *push*

Ao salvar, o GitHub manda um `ping`; a rota responde `pong` se a
assinatura conferir. Push em outra branch é ignorado; push na `main`
roda `git pull --ff-only origin main` e responde JSON com o resultado.
Depois do pull, clique em **Reload** na aba Web para o código novo
entrar no ar.

## 5. Limites honestos neste projeto

- **Sem processo longo/background:** o web app roda sob demanda; a
  subida carrega a base e, se faltar embedding persistido, embedda o
  que falta — com base grande isso pode estourar o tempo da primeira
  requisição. Com embeddings já persistidos no Neon, a subida é leve.
- **Plano gratuito:** CPU e disco limitados, e acesso externo restrito
  a uma lista de domínios permitidos — APIs como Jina, Groq e Neon
  podem ficar fora da lista no plano gratuito. Se a chamada externa
  falhar, o app cai para o embedder lexical local (qualidade menor).
- **Índice em disco:** o vetor em memória é reconstruído dos textos do
  banco; `vector_index.npy` é só cache. Sem `DATABASE_URL`, o SQLite
  local no disco do PythonAnywhere persiste (diferente do Render),
  mas conta no limite de arquivos da conta.
- **Upload de PDF** continua limitado a 10 MB e ao `ADMIN_TOKEN`.
