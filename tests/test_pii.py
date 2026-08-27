"""Enmascarado PII con casos reales españoles y modos por clave."""

import pytest

from inferagate.guardrails import GuardrailBlocked
from inferagate.guardrails.pii import apply_pii, mask_text
from tests.conftest import crear_clave


def test_masking_dni_valido():
    res = mask_text("Mi DNI es 12345678Z y quiero tramitar el paro.")
    assert "[DNI]" in res.text
    assert "12345678Z" not in res.text
    assert res.findings == {"dni": 1}


def test_dni_con_letra_invalida_no_se_enmascara():
    # 12345678A no supera el módulo 23 → probable falso positivo, se respeta.
    res = mask_text("Referencia interna 12345678A del expediente.")
    assert "[DNI]" not in res.text
    assert res.findings == {}


def test_masking_nie():
    res = mask_text("El NIE X1234567L caduca en 2027.")
    assert "[NIE]" in res.text
    assert res.findings == {"nie": 1}


def test_masking_iban_espanol():
    res = mask_text("Haz la transferencia al ES91 2100 0418 4502 0005 1332 hoy.")
    assert "[IBAN]" in res.text
    assert "2100" not in res.text
    assert res.findings == {"iban": 1}


def test_masking_email():
    res = mask_text("Escríbeme a jairo.sarabia+test@example.com cuando puedas.")
    assert res.text == "Escríbeme a [EMAIL] cuando puedas."
    assert res.findings == {"email": 1}


@pytest.mark.parametrize(
    "telefono",
    ["612345678", "612 34 56 78", "+34 612 345 678", "0034612345678", "912-345-678"],
)
def test_masking_telefonos_es(telefono):
    res = mask_text(f"Llámame al {telefono} por la tarde.")
    assert "[TELEFONO]" in res.text, telefono
    assert res.findings.get("telefono") == 1


def test_numero_no_telefonico_no_se_enmascara():
    res = mask_text("El expediente 123456789 tiene 42 páginas.")  # empieza por 1
    assert "[TELEFONO]" not in res.text


def test_texto_con_varias_categorias():
    texto = (
        "Soy Ana (ana@test.es), DNI 12345678Z, tel 612345678, "
        "IBAN ES9121000418450200051332."
    )
    res = mask_text(texto)
    assert res.findings == {"email": 1, "dni": 1, "telefono": 1, "iban": 1}
    for marca in ("[EMAIL]", "[DNI]", "[TELEFONO]", "[IBAN]"):
        assert marca in res.text


def test_apply_pii_modo_off_no_toca_nada():
    msgs = [{"role": "user", "content": "DNI 12345678Z"}]
    salida, hallazgos = apply_pii(msgs, "off")
    assert salida == msgs
    assert hallazgos == 0


def test_apply_pii_modo_mask_sustituye():
    msgs = [{"role": "user", "content": "Mi DNI es 12345678Z"}]
    salida, hallazgos = apply_pii(msgs, "mask")
    assert hallazgos == 1
    assert salida[0]["content"] == "Mi DNI es [DNI]"


def test_apply_pii_modo_block_lanza_excepcion():
    msgs = [{"role": "user", "content": "IBAN ES9121000418450200051332"}]
    with pytest.raises(GuardrailBlocked):
        apply_pii(msgs, "block")


async def test_clave_con_pii_block_recibe_400(app, client):
    clave = crear_clave(app, name="estricta", pii_mode="block")
    r = await client.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": [{"role": "user", "content": "Mi DNI es 12345678Z"}]},
        headers={"Authorization": f"Bearer {clave}"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "guardrail_pii"
