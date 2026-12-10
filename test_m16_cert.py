#!/usr/bin/env python3
"""Pytest suite for Mission #16: Exact Q(sqrt(5)) K_G(3) & Two-Qubit Werner Visibility Record."""
import ast
from fractions import Fraction
import hashlib
import os

from verify_m16_zero_float import (
    RECORD_DESIGNOLLE_2023,
    RECORD_PULLAGURLA_2026,
    SQRT5_DEN,
    SQRT5_HI_NUM,
    SQRT5_LO_NUM,
    verify_certificate,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
CERT_PATH = os.path.join(ROOT, "certificates", "cert_q5_f12_6918.json.gz")
EXPECTED_SHA256 = "0fb3c2679da70984661caf28b1f2928a27bdce668cd3eeb8f3ddb02dca9dd7a6"


def test_strict_zero_float_ast_audit():
    vpath = os.path.join(ROOT, "verify_m16_zero_float.py")
    tree = ast.parse(open(vpath, "r", encoding="utf-8").read())
    float_lits = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, float)]
    float_calls = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "float"
    ]
    forbidden = {"math", "numpy", "scipy", "cmath", "decimal", "mpmath"}
    bad_imports = [
        a.name
        for n in ast.walk(tree)
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in n.names
        if a.name.split(".")[0] in forbidden
    ]
    assert (len(float_lits), len(float_calls), bad_imports) == (0, 0, [])


def test_sqrt5_enclosure_exact():
    assert SQRT5_LO_NUM * SQRT5_LO_NUM < 5 * SQRT5_DEN * SQRT5_DEN
    assert SQRT5_HI_NUM * SQRT5_HI_NUM > 5 * SQRT5_DEN * SQRT5_DEN


def test_certificate_sha256_integrity():
    h = hashlib.sha256(open(CERT_PATH, "rb").read()).hexdigest()
    assert h == EXPECTED_SHA256


def test_full_zero_float_q5_f12_world_record():
    res = verify_certificate(CERT_PATH)
    assert res["r2_bound"] == Fraction(498278591, 500000000)
    assert res["eps_exact"] < Fraction(242734, 10**9)
    assert res["kg3_ub"] < Fraction(1450851, 10**6)
    assert res["kg3_ub"] < RECORD_PULLAGURLA_2026
    assert res["kg3_ub"] < RECORD_DESIGNOLLE_2023
    assert (RECORD_PULLAGURLA_2026 - res["kg3_ub"]) > Fraction(258, 10**5)
    assert res["vw2_lb"] > Fraction(689250, 10**6)
