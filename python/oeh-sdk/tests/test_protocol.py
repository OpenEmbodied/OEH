"""The Python method table against the Rust one, through the shared fixtures.

`crates/oeh-proto/fixtures/rpc/*.json` is the single description of this wire format
that both halves are checked against: the Rust tests assert its envelopes parse into
`oeh_proto::rpc::types`, and these assert the same bytes parse into
`oeh_sdk.protocol`. That is what makes a transcribed protocol safe — a method added on
one side without the other fails here, at the *list* level, before anyone reaches for
it by name.
"""

import dataclasses
import json
import pathlib
import types
import typing

import pytest

from oeh_sdk import protocol as P

FIX = pathlib.Path(__file__).resolve().parents[3] / "crates/oeh-proto/fixtures/rpc"


def _wire_keys(cls) -> set:
    return {cls._WIRE.get(f.name, f.name) for f in dataclasses.fields(cls)}


def _element(tp):
    """Unwrap `Optional[X]` / `list[X]` down to the type that describes one value."""
    while True:
        origin = typing.get_origin(tp)
        if origin is typing.Union or origin is types.UnionType:
            args = [a for a in typing.get_args(tp) if a is not type(None)]
            if not args:
                return None
            tp = args[0]
        elif origin is list:
            args = typing.get_args(tp)
            if not args:
                return None
            tp = args[0]
        else:
            return tp


def _assert_covered(cls, value, path):
    """Every key in the fixture has a field on the dataclass — recursively.

    This is the half of the fixture check that `from_dict`/`to_dict` cannot do:
    `from_dict` drops unknown keys, so a dataclass that is *missing* a field drops it
    coming in, omits it going out, and round-trips perfectly while silently throwing
    away part of the message. Comparing key sets is what actually fails when this
    module forgets a field the kernel sends.
    """
    if isinstance(value, list):
        for i, v in enumerate(value):
            _assert_covered(cls, v, f"{path}[{i}]")
        return
    if not isinstance(value, dict):
        return
    extra = set(value) - _wire_keys(cls)
    assert not extra, f"{path}: {cls.__name__} has no field for {sorted(extra)}"
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        key = cls._WIRE.get(f.name, f.name)
        if key not in value:
            continue
        inner = _element(hints[f.name])
        if isinstance(inner, type) and issubclass(inner, P.Wire):
            _assert_covered(inner, value[key], f"{path}.{key}")


def test_every_rust_method_is_known_to_python_and_has_a_fixture():
    files = {p.stem for p in FIX.glob("*.json")}
    assert files == {m.replace("/", ".") for m in P.METHODS}


def test_params_round_trip_through_dataclasses():
    for m in P.METHODS:
        f = json.loads((FIX / (m.replace("/", ".") + ".json")).read_text())
        msg = f.get("request") or f["notification"]
        cls = P.PARAMS[m]
        obj = cls.from_dict(msg["params"])
        assert cls.from_dict(obj.to_dict()) == obj
        if "response" in f and P.RESULTS.get(m) is not None:
            r = P.RESULTS[m].from_dict(f["response"]["result"])
            assert P.RESULTS[m].from_dict(r.to_dict()) == r


def test_no_fixture_field_is_missing_from_a_dataclass():
    """The round trip above is blind to a *forgotten* field; this is not."""
    for m in P.METHODS:
        f = json.loads((FIX / (m.replace("/", ".") + ".json")).read_text())
        msg = f.get("request") or f["notification"]
        _assert_covered(P.PARAMS[m], msg["params"], f"{m}.params")
        if "response" in f and P.RESULTS.get(m) is not None:
            _assert_covered(P.RESULTS[m], f["response"]["result"], f"{m}.result")


def test_the_coverage_check_actually_catches_a_forgotten_field():
    """Guard the guard: a dataclass missing `t_kernel` round-trips fine and must still
    be caught. Without this, `test_no_fixture_field_is_missing_from_a_dataclass` could
    silently stop checking anything and nobody would notice."""
    import typing as _t

    @dataclasses.dataclass
    class Forgetful(P.Wire):
        fsm: str
        state: _t.Any

    sample = {"fsm": "STANDING", "state": {}, "t_kernel": 1}
    # It round-trips, which is exactly why the round trip is not enough.
    assert Forgetful.from_dict(Forgetful.from_dict(sample).to_dict()) == Forgetful.from_dict(sample)
    with pytest.raises(AssertionError, match="t_kernel"):
        _assert_covered(Forgetful, sample, "robot/state.result")


def test_every_method_is_classified_and_notifications_have_no_result():
    """`PARAMS` / `RESULTS` cover the table exactly, and a notification's `RESULTS`
    entry is `None` — which is how `Client` callers know whether to `call` or `notify`."""
    assert set(P.PARAMS) == set(P.METHODS)
    assert set(P.RESULTS) == set(P.METHODS)
    for m in P.METHODS:
        f = json.loads((FIX / (m.replace("/", ".") + ".json")).read_text())
        is_notification = "notification" in f
        assert (P.RESULTS[m] is None) == is_notification, m


def test_the_two_keyword_fields_keep_their_wire_spelling():
    """`class` and `from` are Python keywords; the JSON must not notice."""
    d = P.CapabilityDecl(name="wave", class_="motion", risk_level="low").to_dict()
    assert d["class"] == "motion" and "class_" not in d
    assert P.CapabilityDecl.from_dict({"name": "w", "class": "speech", "risk_level": "none"}).class_ == "speech"
    assert P.LogTailResult(from_=7).to_dict() == {"from": 7}
    assert P.LogTailResult.from_dict({"from": 7}).from_ == 7


def test_an_unknown_field_is_dropped_rather_than_raising():
    """Forward compatibility: a kernel that grows a field must not break an older SDK."""
    r = P.RobotStateResult.from_dict(
        {"fsm": "STANDING", "state": {}, "t_kernel": 1, "invented_later": 5}
    )
    assert r.fsm == "STANDING" and not hasattr(r, "invented_later")


def test_error_codes_match_the_kernels():
    """These are the four a caller branches on; the rest are JSON-RPC's own."""
    assert (P.code.KERNEL_GONE, P.code.NOT_ATTACHED, P.code.REFUSED, P.code.TIMEOUT) == (
        -32000,
        -32001,
        -32002,
        -32003,
    )
