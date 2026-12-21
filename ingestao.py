"""Ingestão de PDF: extração de texto e fatiamento em chunks.

Separado do app Flask para ser testável sem HTTP. PDF escaneado (só
imagem) não tem texto extraível: isso vira erro claro para o admin,
não chunks vazios silenciosos.
"""
import io
import re
from typing import List

from pypdf import PdfReader

MAX_PDF_PAGES = 200
MAX_EXTRACTED_CHARS = 2_000_000


def extrair_texto_pdf(conteudo: bytes) -> str:
    if not conteudo.startswith(b"%PDF"):
        raise ValueError("Arquivo não é um PDF válido")
    try:
        leitor = PdfReader(io.BytesIO(conteudo), strict=False)
        if leitor.is_encrypted:
            raise ValueError("PDF protegido por senha não pode ser indexado")
        if len(leitor.pages) > MAX_PDF_PAGES:
            raise ValueError(
                f"PDF excede o limite de {MAX_PDF_PAGES} páginas"
            )
        paginas = []
        total_caracteres = 0
        for pagina in leitor.pages:
            trecho = pagina.extract_text() or ""
            total_caracteres += len(trecho)
            if total_caracteres > MAX_EXTRACTED_CHARS:
                raise ValueError(
                    f"PDF excede o limite de {MAX_EXTRACTED_CHARS} caracteres extraídos"
                )
            paginas.append(trecho)
    except Exception as exc:
        raise ValueError(f"Não foi possível ler o PDF: {exc}") from exc
    texto = "\n".join(paginas).strip()
    if not texto:
        raise ValueError(
            "PDF sem texto extraível (provavelmente escaneado); "
            "rode OCR antes de indexar"
        )
    return texto


def fatiar_texto(texto: str, tamanho: int = 800, sobreposicao: int = 120) -> List[str]:
    """Chunks por parágrafos/frases, com sobreposição entre vizinhos."""
    if tamanho <= 0 or not 0 <= sobreposicao < tamanho:
        raise ValueError("tamanho/sobreposição inválidos")
    limpo = re.sub(r"[ \t]+", " ", texto).strip()
    if not limpo:
        return []
    if len(limpo) <= tamanho:
        return [limpo]

    chunks: List[str] = []
    inicio = 0
    while inicio < len(limpo):
        fim = min(inicio + tamanho, len(limpo))
        if fim < len(limpo):
            # Prefere cortar numa fronteira de frase/parágrafo perto do fim.
            corte = max(
                limpo.rfind(". ", inicio, fim),
                limpo.rfind("\n", inicio, fim),
                limpo.rfind(" ", inicio, fim),
            )
            if corte > inicio + tamanho // 2:
                fim = corte + 1
        trecho = limpo[inicio:fim].strip()
        if trecho:
            chunks.append(trecho)
        if fim >= len(limpo):
            break
        inicio = max(fim - sobreposicao, inicio + 1)
    return chunks
