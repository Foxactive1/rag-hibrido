"""Webhook do GitHub: assinatura, branch, segredo ausente. Pull mockado."""
import hashlib
import hmac
import json
import subprocess

import pytest

import app as app_module
from app import create_app

SEGREDO = "segredo-de-teste"


@pytest.fixture()
def cliente(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", SEGREDO)
    chamadas = []

    def pull_falso(pasta):
        chamadas.append(pasta)
        return subprocess.CompletedProcess(
            args=["git"], returncode=0, stdout="Already up to date.\n", stderr=""
        )

    monkeypatch.setattr(app_module, "_git_pull", pull_falso)
    app = create_app(
        db_path=str(tmp_path / "docs.db"),
        index_path=str(tmp_path / "index.npy"),
        seed_demo=False,
    )
    app.config["TESTING"] = True
    cliente = app.test_client()
    cliente.chamadas_pull = chamadas
    return cliente


def _post(cliente, payload, evento="push", segredo=SEGREDO):
    corpo = json.dumps(payload).encode()
    assinatura = "sha256=" + hmac.new(
        segredo.encode(), corpo, hashlib.sha256
    ).hexdigest()
    return cliente.post(
        "/github-webhook",
        data=corpo,
        content_type="application/json",
        headers={
            "X-GitHub-Event": evento,
            "X-Hub-Signature-256": assinatura,
        },
    )


def test_push_main_assinatura_valida_roda_pull(cliente):
    resp = _post(cliente, {"ref": "refs/heads/main"})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"
    assert len(cliente.chamadas_pull) == 1


def test_assinatura_invalida_recusa_sem_pull(cliente):
    resp = _post(cliente, {"ref": "refs/heads/main"}, segredo="errado")
    assert resp.status_code == 401
    assert cliente.chamadas_pull == []


def test_push_outra_branch_ignorado(cliente):
    resp = _post(cliente, {"ref": "refs/heads/feat/x"})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ignorado"
    assert cliente.chamadas_pull == []


def test_ping_responde_pong(cliente):
    resp = _post(cliente, {"zen": "oi"}, evento="ping")
    assert resp.status_code == 200
    assert resp.get_json()["mensagem"] == "pong"
    assert cliente.chamadas_pull == []


def test_sem_segredo_rota_recusa(cliente, monkeypatch):
    monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)
    resp = _post(cliente, {"ref": "refs/heads/main"})
    assert resp.status_code == 503
    assert cliente.chamadas_pull == []
