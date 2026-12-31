"""Aplicação web Flask: chat + painel admin de upload de PDF.

Implementa exatamente o contrato que os templates esperam:
- ``GET  /``              -> templates/index.html
- ``GET  /admin``         -> templates/admin.html
- ``POST /api/chat``      {mensagem} -> {resposta, estrategia_adotada,
                           fontes_usadas, tempo_execucao_ms, confianca}
- ``POST /admin/upload``  multipart (arquivo_pdf, categoria, autor)
                           -> {mensagem, chunks_total}
- ``GET  /health``        -> {status, documentos}

Segurança:
- Upload exige ``X-Admin-Token`` quando ``ADMIN_TOKEN`` está definido;
  sem token configurado, só aceita requisição de localhost. Painel
  admin aberto na internet é porta para envenenar a base.
- PDF validado por magic bytes, tamanho máximo de 10 MB, nome do
  arquivo nunca usado como caminho.
- Mensagem do chat com limite de tamanho; erros sempre em JSON
  ``{erro: ...}``, que é o que o frontend sabe exibir.

Persistência: com ``DATABASE_URL`` definida, documentos vão para o
Postgres/Neon (recomendado no Render, cujo disco é efêmero); sem ela,
SQLite local (``RAG_DB_PATH``, padrão ``documents.db``). Vetores em
``RAG_INDEX_PATH`` (padrão ``vector_index.npy``) são cache local: se o
índice sumir ou estiver incompatível, é reconstruído dos textos na
subida. O ``annoy_id`` liga o chunk nas duas fontes.
"""
import hashlib
import hmac
import json
import logging
import os
import subprocess
import threading
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from answer_builder import AnswerBuilder
from config import settings
from embedder import HashingEmbedder, build_embedder
from api_embedder import EmbedderUnavailable
from ingestao import extrair_texto_pdf, fatiar_texto
from main import DIMENSION, DOCUMENTOS_EXEMPLO
from nl_parser import NLParser
from planner import QueryPlanner
from query_engine import QueryEngine
from ranker import Ranker
from sql_engine import SQLEngine
from vector_engine import VectorEngine
from web_search_service import AgentAPIGateClient, AgentAPIGateError

logger = logging.getLogger(__name__)

limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[settings.api_default_limit],
    storage_uri=settings.rate_limit_storage_uri,
    headers_enabled=True,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_MENSAGEM = 2000
_LOCALHOST = {"127.0.0.1", "::1", "localhost"}


def identidade_embedder(embedder) -> str:
    """Nome estável do modelo, para casar vetor persistido com embedder.

    Trocar de provedor/modelo/dimensão muda a identidade e força
    re-embedding uma única vez; depois disso a subida lê do banco.
    """
    modelo = getattr(embedder, "model", None) or type(embedder).__name__
    return f"{type(embedder).__name__}:{modelo}:{embedder.dimension}"


class BaseConhecimento:
    """Documentos + embeddings persistidos no banco, índice em memória."""

    def __init__(self, db_path: str, index_path: str, embedder,
                 database_url: Optional[str] = None):
        if database_url:
            from pg_engine import NeonSQLEngine

            self.sql = NeonSQLEngine(database_url)
        else:
            self.sql = SQLEngine(db_path=db_path)
        self.vector = VectorEngine(dimension=embedder.dimension)
        self.embedder = embedder
        self.index_path = index_path
        self._lock = threading.Lock()
        self._hashes_indexados = set()
        self._carregar()

    def _carregar(self) -> None:
        documentos = self.sql.fetch_all()
        self._hashes_indexados = {
            doc.metadata.get("arquivo_hash")
            for doc in documentos
            if doc.metadata.get("arquivo_hash")
        }
        if not documentos:
            return
        identidade = identidade_embedder(self.embedder)
        persistidos = {}
        try:
            persistidos = self.sql.fetch_embeddings(identidade)
        except Exception:
            logger.exception("Falha ao ler embeddings persistidos")
        persistidos = {
            annoy_id: vetor
            for annoy_id, vetor in persistidos.items()
            if len(vetor) == self.embedder.dimension
        }
        faltantes = [d for d in documentos if d.annoy_id not in persistidos]
        if faltantes:
            # Só embedda o que falta: base nova, troca de modelo ou
            # documentos ingeridos durante fallback de outro embedder.
            # Com tudo persistido, a subida não chama a API (era esse
            # re-embedding integral a cada restart que estourava a cota
            # da Jina com 429 e derrubava a qualidade para o lexical).
            logger.info(
                "Embeddando %d de %d documentos (%s); resto veio do banco",
                len(faltantes), len(documentos), identidade,
            )
            # Em grupos, persistindo cada grupo: se a API cair no meio
            # (429 de cota), o progresso fica gravado e o próximo boot
            # continua de onde parou, em vez de recomeçar do zero.
            for inicio in range(0, len(faltantes), 64):
                grupo = faltantes[inicio:inicio + 64]
                novos = self.embedder.embed_many([d.text for d in grupo])
                lote = {}
                for doc, vetor in zip(grupo, novos):
                    persistidos[doc.annoy_id] = [float(v) for v in vetor]
                    lote[doc.annoy_id] = persistidos[doc.annoy_id]
                try:
                    self.sql.save_embeddings(lote, identidade)
                except Exception:
                    logger.exception("Falha ao persistir embeddings novos")
        ordenados = sorted(documentos, key=lambda d: d.annoy_id)
        matriz = np.array(
            [persistidos[d.annoy_id] for d in ordenados], dtype=float
        )
        self.vector.index = self.vector._normalizar(matriz)
        self.vector.metadata_store = {
            doc.annoy_id: {**doc.metadata, "text": doc.text}
            for doc in ordenados
        }
        self._salvar_indice()

    def _salvar_indice(self) -> None:
        # O índice é cache reconstruível dos textos do banco: se o caminho
        # não for gravável (ex.: RAG_INDEX_PATH=/var/data/... sem disco
        # montado no Render), registra e segue. Cache não pode derrubar
        # o deploy nem a ingestão.
        if self.vector.index is None:
            return
        try:
            diretorio = os.path.dirname(os.path.abspath(self.index_path))
            os.makedirs(diretorio, exist_ok=True)
            temporario = self.index_path + ".tmp.npy"
            np.save(temporario, self.vector.index)
            os.replace(temporario, self.index_path)
        except OSError as exc:
            logger.warning(
                "Não foi possível salvar o índice em %s (%s); "
                "seguindo sem cache de vetores",
                self.index_path, exc,
            )

    def ingerir_chunks(self, chunks, metadados_base) -> int:
        with self._lock:
            vetores = self.embedder.embed_many(chunks)
            # Valida antes de alterar o índice ou persistir qualquer documento.
            matriz = self.vector._validar_matriz(vetores)
            indice_anterior = (
                None if self.vector.index is None else self.vector.index.copy()
            )
            metadados_anteriores = dict(self.vector.metadata_store)
            ids = self.vector.add_embeddings(
                matriz,
                metadatas=[{**metadados_base, "text": c} for c in chunks],
            )
            identidade = identidade_embedder(self.embedder)
            documentos = [
                {
                    "text": chunk,
                    "metadata": {**metadados_base, "chunk_indice": posicao},
                    "annoy_id": annoy_id,
                    "document_id": annoy_id + 1,
                    "embedding": vetor,
                    "embedding_model": identidade,
                }
                for posicao, (annoy_id, chunk, vetor) in enumerate(
                    zip(ids, chunks, vetores)
                )
            ]
            try:
                # SQLite e Neon implementam esta operação em uma transação única.
                self.sql.add_documents(documentos)
            except Exception:
                # Mantém o índice em memória coerente se o commit SQL falhar.
                self.vector.index = indice_anterior
                self.vector.metadata_store = metadados_anteriores
                self.vector.clear_cache()
                raise
            self._salvar_indice()
            hash_arquivo = (metadados_base or {}).get("arquivo_hash")
            if hash_arquivo:
                self._hashes_indexados.add(hash_arquivo)
            return len(chunks)

    def ja_ingerido(self, hash_arquivo: str) -> bool:
        return hash_arquivo in self._hashes_indexados

    def ingerir_resultados_web(self, resultados) -> int:
        """Indexa resultados externos válidos sem duplicar conteúdo já salvo."""
        total = 0
        for item in resultados:
            digest = item.get("content_hash")
            if not digest or self.ja_ingerido(digest):
                continue
            metadados = {
                "categoria": "web",
                "author": item.get("source", "agentapigate_google"),
                "fonte_tipo": "web",
                "fonte_url": item["url"],
                "fonte_titulo": item["title"],
                "arquivo_hash": digest,
                "capturado_em": datetime.now(timezone.utc).isoformat(),
            }
            total += self.ingerir_chunks([item["text"]], metadados)
        return total


def _assinatura_github_valida(corpo: bytes, assinatura: str, segredo: str) -> bool:
    """Confere o HMAC SHA-256 que o GitHub manda em X-Hub-Signature-256."""
    if not assinatura.startswith("sha256="):
        return False
    esperada = hmac.new(
        segredo.encode("utf-8"), corpo, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(assinatura[len("sha256="):], esperada)


def _git_pull(pasta: str) -> subprocess.CompletedProcess:
    """Atualiza o checkout local. Lista de argumentos, sem shell: nada do
    payload do webhook entra no comando, então não há injeção possível."""
    return subprocess.run(
        ["git", "-C", pasta, "pull", "--ff-only", "origin", "main"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def create_app(
    db_path: Optional[str] = None,
    index_path: Optional[str] = None,
    database_url: Optional[str] = None,
    admin_token: Optional[str] = None,
    seed_demo: Optional[bool] = None,
) -> Flask:
    app = Flask(__name__)
    limiter.init_app(app)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    if settings.flask_secret_key:
        app.secret_key = settings.flask_secret_key

    caminho_db = db_path or os.getenv("RAG_DB_PATH", "documents.db")
    caminho_indice = index_path or os.getenv("RAG_INDEX_PATH", "vector_index.npy")
    url_banco = database_url or os.getenv("DATABASE_URL")
    embedder = build_embedder(dimension=DIMENSION)

    try:
        base = BaseConhecimento(
            db_path=caminho_db,
            index_path=caminho_indice,
            embedder=embedder,
            database_url=url_banco,
        )
    except EmbedderUnavailable as exc:
        # A indisponibilidade temporária da API não deve impedir o Flask
        # de iniciar. O fallback reconstrói o índice a partir dos textos
        # persistidos, mantendo os documentos e seus metadados no SQL.
        fallback = os.getenv("EMBEDDER_FALLBACK", "hashing").strip().lower()
        provedor_api = os.getenv("EMBEDDER", "hashing").strip().lower() in ("api", "jina")
        if not provedor_api or fallback != "hashing":
            raise
        logger.warning(
            "Provedor de embeddings indisponível (%s). "
            "Ativando fallback lexical HashingEmbedder e reconstruindo o índice.",
            exc,
        )
        embedder = HashingEmbedder(dimension=DIMENSION)
        base = BaseConhecimento(
            db_path=caminho_db,
            index_path=caminho_indice,
            embedder=embedder,
            database_url=url_banco,
        )

    # O embedder efetivo pode ser o fallback; consultas e uploads precisam
    # usar exatamente o mesmo modelo/dimensão empregado na reconstrução.
    embedder = base.embedder
    token_configurado = (
        admin_token if admin_token is not None
        else (settings.admin_token or os.getenv("ADMIN_TOKEN"))
    )
    semear = (
        seed_demo if seed_demo is not None
        else os.getenv("RAG_SEED_DEMO", "0" if (database_url or os.getenv("DATABASE_URL")) else "1") == "1"
    )
    if semear and base.sql.count() == 0:
        for doc in DOCUMENTOS_EXEMPLO:
            base.ingerir_chunks([doc["text"]], dict(doc["metadata"]))

    engine = QueryEngine(
        parser=NLParser(),
        planner=QueryPlanner(),
        vector_engine=base.vector,
        sql_engine=base.sql,
        ranker=Ranker(),
        answer_builder=AnswerBuilder(),
        enable_async=True,
    )
    web_client = AgentAPIGateClient(
        limit=os.getenv("WEB_SEARCH_LIMIT", "5"),
    )
    app.extensions["rag_base"] = base
    app.extensions["rag_engine"] = engine
    app.extensions["web_search_client"] = web_client

    # ------------------------------------------------------------------
    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/admin")
    def admin():
        return render_template("admin.html")

    @app.get("/health")
    def health():
        return jsonify(status="ok", documentos=base.sql.count())

    @app.post("/api/chat")
    @limiter.limit(settings.chat_rate_limit)
    def chat():
        dados = request.get_json(silent=True) or {}
        mensagem = str(dados.get("mensagem", "")).strip()
        if not mensagem:
            return jsonify(erro="Mensagem vazia"), 400
        if len(mensagem) > MAX_MENSAGEM:
            return jsonify(erro=f"Mensagem acima de {MAX_MENSAGEM} caracteres"), 400
        # Pesquisa externa opcional. Falhas do provedor nunca interrompem
        # o caminho local; resultados válidos são indexados para consultas
        # atuais (após ingestão) e futuras, com deduplicação por hash.
        try:
            resultados_web = web_client.search(mensagem)
            max_index = max(0, min(int(os.getenv("WEB_SEARCH_MAX_INDEX", "5")), 10))
            if max_index:
                base.ingerir_resultados_web(resultados_web[:max_index])
        except (AgentAPIGateError, ValueError, OSError):
            logger.warning("Pesquisa/indexação web indisponível; usando RAG interno", exc_info=True)
        except Exception:
            logger.exception("Falha inesperada na camada web; usando RAG interno")

        resultado = engine.query(mensagem, embedder.embed(mensagem))
        if resultado.errors:
            return jsonify(erro="Erro ao processar a pergunta"), 500
        return jsonify(
            resposta=resultado.answer["text"],
            estrategia_adotada=resultado.execution_plan.strategy.value,
            fontes_usadas=len(resultado.documents),
            tempo_execucao_ms=resultado.execution_time_ms,
            confianca=resultado.answer.get("confidence", 0.0),
            modo_resposta=resultado.answer.get("mode", "template"),
            citacoes=resultado.answer.get("citations", []),
            fontes=[
                {
                    "id": d.document_id,
                    "trecho": d.text[:200],
                    "score": d.score,
                    "url": d.metadata.get("fonte_url"),
                    "titulo": d.metadata.get("fonte_titulo"),
                    "origem": d.metadata.get("fonte_tipo", "documento"),
                }
                for d in resultado.documents
            ],
        )

    @app.post("/admin/upload")
    @limiter.limit(settings.upload_rate_limit)
    def upload():
        if token_configurado:
            enviado = request.headers.get("X-Admin-Token", "")
            if not hmac.compare_digest(enviado, token_configurado):
                return jsonify(erro="Token de admin inválido ou ausente"), 401
        elif request.remote_addr not in _LOCALHOST:
            return jsonify(
                erro="Upload desabilitado remotamente: defina ADMIN_TOKEN"
            ), 403

        arquivo = request.files.get("arquivo_pdf")
        if arquivo is None or not arquivo.filename:
            return jsonify(erro="Nenhum arquivo enviado"), 400
        nome = secure_filename(arquivo.filename)
        if not nome.lower().endswith(".pdf"):
            return jsonify(erro="Envie um arquivo .pdf"), 400

        conteudo = arquivo.read()
        if not conteudo:
            return jsonify(erro="Arquivo vazio"), 400
        hash_arquivo = hashlib.sha256(conteudo).hexdigest()
        if base.ja_ingerido(hash_arquivo):
            return jsonify(
                mensagem="Este PDF já estava indexado; nada duplicado.",
                chunks_total=0,
            )

        try:
            texto = extrair_texto_pdf(conteudo)
            chunks = fatiar_texto(texto)
        except ValueError as exc:
            return jsonify(erro=str(exc)), 422
        if not chunks:
            return jsonify(erro="Nenhum texto aproveitável no PDF"), 422

        metadados = {
            "categoria": (request.form.get("categoria") or "").strip() or "geral",
            "author": (request.form.get("autor") or "").strip() or "desconhecido",
            "arquivo": nome,
            "arquivo_hash": hash_arquivo,
        }
        total = base.ingerir_chunks(chunks, metadados)
        return jsonify(
            mensagem=f"Documento '{nome}' processado e indexado.",
            chunks_total=total,
        )

    @app.post("/github-webhook")
    def github_webhook():
        # Deploy automático (ex.: PythonAnywhere): push na main do GitHub
        # dispara git pull no checkout local. Sem GITHUB_WEBHOOK_SECRET a
        # rota recusa — webhook sem segredo é porta aberta para qualquer um
        # forçar pull. O reload do web app continua manual (aba Web).
        segredo = os.getenv("GITHUB_WEBHOOK_SECRET", "").strip()
        if not segredo:
            return jsonify(erro="Webhook desabilitado: defina GITHUB_WEBHOOK_SECRET"), 503
        corpo = request.get_data(cache=True) or b""
        assinatura = request.headers.get("X-Hub-Signature-256", "")
        if not _assinatura_github_valida(corpo, assinatura, segredo):
            return jsonify(erro="Assinatura inválida"), 401
        evento = request.headers.get("X-GitHub-Event", "")
        if evento == "ping":
            return jsonify(status="ok", mensagem="pong")
        if evento != "push":
            return jsonify(status="ignorado", motivo=f"evento {evento or 'ausente'}")
        try:
            dados = json.loads(corpo.decode("utf-8")) if corpo else {}
        except (ValueError, UnicodeDecodeError):
            return jsonify(erro="Payload inválido"), 400
        if dados.get("ref") != "refs/heads/main":
            return jsonify(status="ignorado", motivo="push fora da main")
        pasta = os.getenv("RAG_PROJECT_DIR") or os.path.dirname(
            os.path.abspath(__file__)
        )
        try:
            resultado = _git_pull(pasta)
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("git pull do webhook falhou: %s", exc)
            return jsonify(erro="git pull falhou"), 500
        if resultado.returncode != 0:
            logger.warning(
                "git pull do webhook retornou %s: %s",
                resultado.returncode, (resultado.stderr or "")[-500:],
            )
            return jsonify(erro="git pull falhou"), 500
        logger.info("Webhook GitHub: git pull concluído em %s", pasta)
        return jsonify(
            status="ok",
            mensagem="Código atualizado. Recarregue o web app para aplicar.",
            saida=(resultado.stdout or "").strip()[-500:],
        )

    @app.errorhandler(EmbedderUnavailable)
    def embeddings_indisponiveis(erro):
        logger.error("Provedor de embeddings indisponível durante uma requisição: %s", erro)
        return jsonify(
            erro="O serviço de embeddings está temporariamente indisponível. Tente novamente em instantes."
        ), 503

    @app.errorhandler(429)
    def limite_excedido(_erro):
        return jsonify(erro="Limite de requisições excedido. Tente novamente mais tarde."), 429

    @app.errorhandler(RequestEntityTooLarge)
    def arquivo_grande(_erro):
        return jsonify(erro="Arquivo acima do limite de 10 MB"), 413

    @app.errorhandler(404)
    def nao_encontrado(_erro):
        if request.path.startswith(("/api/", "/admin/")):
            return jsonify(erro="Rota não encontrada"), 404
        return _erro

    return app


if __name__ == "__main__":
    porta = int(os.getenv("PORT", "5000"))
    create_app().run(host="127.0.0.1", port=porta)
