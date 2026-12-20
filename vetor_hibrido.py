"""Banco vetorial leve em JSON + NumPy, pensado para Termux/Android.

Correções:
- Cosseno vetorizado e seguro para vetor zero (antes gerava NaN e a
  ordenação ficava arbitrária).
- Validação de dimensão na inserção e na busca.
- Salvamento atômico (arquivo temporário + rename): queda no meio da
  escrita não corrompe a base.
- Arquivo corrompido não derruba a construção: começa vazio e avisa.
- ``buscar_com_scores`` expõe score e índice; ``buscar_similar``
  mantém a assinatura original (só os textos).
"""
import json
import logging
import os
from typing import List, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class TermuxSafeVectorDB:
    def __init__(self, arquivo_db: str = "base_conhecimento.json"):
        self.arquivo_db = arquivo_db
        self.documentos: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.carregar_banco()

    def carregar_banco(self) -> None:
        if not os.path.exists(self.arquivo_db):
            return
        try:
            with open(self.arquivo_db, encoding="utf-8") as fh:
                dados = json.load(fh)
            self.documentos = list(dados.get("documentos", []))
            self.embeddings = [
                np.asarray(e, dtype=float) for e in dados.get("embeddings", [])
            ]
            if len(self.documentos) != len(self.embeddings):
                raise ValueError("documentos e embeddings com tamanhos diferentes")
        except Exception as exc:
            logger.warning("Base %s ilegível (%s); começando vazia", self.arquivo_db, exc)
            self.documentos = []
            self.embeddings = []

    def salvar_banco(self) -> None:
        temporario = self.arquivo_db + ".tmp"
        with open(temporario, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "documentos": self.documentos,
                    "embeddings": [e.tolist() for e in self.embeddings],
                },
                fh,
                ensure_ascii=False,
            )
        os.replace(temporario, self.arquivo_db)  # atômico no mesmo filesystem

    def adicionar_documentos(
        self, chunks: Sequence[str], chunks_embeddings: Sequence[Sequence[float]]
    ) -> None:
        if len(chunks) != len(chunks_embeddings):
            raise ValueError("chunks e chunks_embeddings com tamanhos diferentes")
        novos = [np.asarray(e, dtype=float) for e in chunks_embeddings]
        dimensao = self._dimensao()
        for vetor in novos:
            if vetor.ndim != 1:
                raise ValueError("Cada embedding deve ser um vetor 1D")
            if dimensao is not None and len(vetor) != dimensao:
                raise ValueError(
                    f"Embedding com dimensão {len(vetor)}, esperado {dimensao}"
                )
            dimensao = len(vetor)
        self.documentos.extend(chunks)
        self.embeddings.extend(novos)
        self.salvar_banco()

    def buscar_com_scores(
        self, query_embedding: Sequence[float], top_k: int = 3
    ) -> List[Tuple[float, int, str]]:
        """Devolve (score_cosseno, índice, texto) dos mais similares."""
        if not self.embeddings:
            return []
        consulta = np.asarray(query_embedding, dtype=float)
        dimensao = self._dimensao()
        if consulta.ndim != 1 or len(consulta) != dimensao:
            raise ValueError(
                f"Consulta com dimensão {consulta.shape}, esperado ({dimensao},)"
            )
        matriz = np.vstack(self.embeddings)
        normas = np.linalg.norm(matriz, axis=1)
        norma_consulta = np.linalg.norm(consulta)
        if norma_consulta == 0:
            return [(0.0, i, self.documentos[i]) for i in range(min(top_k, len(self.documentos)))]
        denominador = normas * norma_consulta
        denominador[denominador == 0] = 1.0  # vetor zero -> score 0, sem NaN
        similaridades = (matriz @ consulta) / denominador
        ordem = np.argsort(-similaridades)[: max(1, top_k)]
        return [
            (float(similaridades[i]), int(i), self.documentos[i]) for i in ordem
        ]

    def buscar_similar(
        self, query_embedding: Sequence[float], top_k: int = 3
    ) -> List[str]:
        return [texto for _, _, texto in self.buscar_com_scores(query_embedding, top_k)]

    def _dimensao(self):
        return len(self.embeddings[0]) if self.embeddings else None
