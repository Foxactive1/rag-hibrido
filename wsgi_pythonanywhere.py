"""Exemplo de arquivo WSGI para o PythonAnywhere.

Na aba Web do PythonAnywhere, abra o arquivo WSGI da sua aplicação e
substitua o conteúdo por este, ajustando USUARIO e a pasta do projeto.
As variáveis de ambiente entram aqui (os.environ) ou num arquivo .env
na pasta do projeto — nunca commite valores reais. Guia completo em
docs/pythonanywhere.md.
"""
import os
import sys

USUARIO = "SEU-USUARIO"  # seu usuário do PythonAnywhere
PASTA_PROJETO = f"/home/{USUARIO}/rag-hibrido"

if PASTA_PROJETO not in sys.path:
    sys.path.insert(0, PASTA_PROJETO)
os.chdir(PASTA_PROJETO)

# Variáveis de ambiente (preencha os valores só aqui, no servidor):
# os.environ["DATABASE_URL"] = "..."          # Neon (recomendado)
# os.environ["ADMIN_TOKEN"] = "..."           # protege /admin/upload
# os.environ["GITHUB_WEBHOOK_SECRET"] = "..." # segredo do webhook
# os.environ["EMBEDDER"] = "api"              # embeddings via Jina
# os.environ["JINA_API_KEY"] = "..."
# os.environ["GROQ_API_KEY"] = "..."          # síntese com citações
os.environ.setdefault("RAG_PROJECT_DIR", PASTA_PROJETO)
os.environ.setdefault("RAG_DB_PATH", os.path.join(PASTA_PROJETO, "documents.db"))
os.environ.setdefault(
    "RAG_INDEX_PATH", os.path.join(PASTA_PROJETO, "vector_index.npy")
)

from app import create_app  # noqa: E402

application = create_app()
