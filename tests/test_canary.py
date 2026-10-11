"""Runner de evals canarias con gateway mockeado (respx, sin red real)."""

import pytest
import respx
import yaml
from httpx import Response

from inferagate.evals.canary_runner import evaluate_criteria, main

GW = "http://canary-gw.test"


def _golden(tmp_path, nombre: str, data: dict):
    (tmp_path / f"{nombre}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def _respuesta(texto: str) -> dict:
    return {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": texto}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5},
    }


def test_canary_aprueba_y_genera_informe(tmp_path):
    _golden(tmp_path, "01_capital", {
        "id": "capital",
        "prompt": "¿Capital de España?",
        "criteria": [{"type": "contains", "value": "Madrid"}],
    })
    _golden(tmp_path, "02_json", {
        "id": "json",
        "prompt": "Dame un JSON",
        "criteria": [{"type": "json_valid", "value": True}],
    })
    informe = tmp_path / "informe.md"
    with respx.mock(assert_all_called=True) as mock:
        mock.post(f"{GW}/v1/chat/completions").mock(
            side_effect=[
                Response(200, json=_respuesta("La capital es Madrid.")),
                Response(200, json=_respuesta('{"pais": "Francia"}')),
            ]
        )
        codigo = main([
            "--base-url", GW, "--api-key", "ig-x", "--alias", "fast",
            "--golden-dir", str(tmp_path), "--report", str(informe),
            "--threshold", "1.0",
        ])
    assert codigo == 0
    contenido = informe.read_text(encoding="utf-8")
    assert "APROBADO" in contenido
    assert "`capital`" in contenido and "`json`" in contenido


def test_canary_falla_bajo_umbral_exit_code_1(tmp_path):
    _golden(tmp_path, "01_capital", {
        "id": "capital",
        "prompt": "¿Capital de España?",
        "criteria": [{"type": "contains", "value": "Madrid"}],
    })
    informe = tmp_path / "informe.md"
    with respx.mock(assert_all_called=True) as mock:
        mock.post(f"{GW}/v1/chat/completions").mock(
            return_value=Response(200, json=_respuesta("No lo sé."))
        )
        codigo = main([
            "--base-url", GW, "--api-key", "ig-x",
            "--golden-dir", str(tmp_path), "--report", str(informe),
            "--threshold", "0.8",
        ])
    assert codigo == 1
    assert "FALLIDO" in informe.read_text(encoding="utf-8")


def test_canary_error_http_cuenta_como_fallo(tmp_path):
    _golden(tmp_path, "01_x", {
        "id": "x",
        "prompt": "hola",
        "criteria": [{"type": "contains", "value": "hola"}],
    })
    with respx.mock(assert_all_called=True) as mock:
        mock.post(f"{GW}/v1/chat/completions").mock(return_value=Response(502, text="bad"))
        codigo = main([
            "--base-url", GW, "--api-key", "ig-x",
            "--golden-dir", str(tmp_path), "--report", str(tmp_path / "r.md"),
        ])
    assert codigo == 1


def test_evaluate_criteria_regex_latencia_y_json_con_fences():
    criterios = [
        {"type": "regex", "value": r"\b391\b"},
        {"type": "max_latency_ms", "value": 1000},
        {"type": "json_valid", "value": True},
    ]
    resultados = evaluate_criteria(criterios, '```json\n{"resultado": 391}\n```', 500.0)
    assert [c.ok for c in resultados] == [True, True, True]
    lentos = evaluate_criteria([{"type": "max_latency_ms", "value": 100}], "x", 500.0)
    assert lentos[0].ok is False


@pytest.mark.parametrize("bad_response", [
    Response(200, text="<html>upstream unavailable</html>"),
    Response(200, json={}),
    Response(200, json={"choices": []}),
    Response(200, json={"choices": [{"message": {"content": 123}}]}),
    Response(200, json={"choices": [{"message": {"content": ["unexpected"]}}]}),
])
def test_malformed_success_is_reported_and_next_canary_runs(tmp_path, bad_response):
    for name in ("01_bad", "02_good"):
        _golden(tmp_path, name, {
            "id": name, "prompt": "hola",
            "criteria": [{"type": "max_latency_ms", "value": 10000}],
        })
    report = tmp_path / "report.md"
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(f"{GW}/v1/chat/completions").mock(
            side_effect=[bad_response, Response(200, json=_respuesta("hola"))]
        )
        code = main([
            "--base-url", GW, "--api-key", "test-only",
            "--golden-dir", str(tmp_path), "--report", str(report), "--threshold", "1",
        ])
        assert route.call_count == 2
    assert code == 1
    text = report.read_text()
    assert "1/2" in text and "FALLIDO" in text
    assert "ERROR:" in text and "`02_good`" in text
