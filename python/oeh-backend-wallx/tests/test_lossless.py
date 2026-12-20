import hashlib
import numpy as np
import pytest
from oeh_backend_wallx.lossless import Decoder, Encoder, RefMiss, call


def frames(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, (48, 64, 3), dtype=np.uint8) for _ in range(n)]


def request(imgs, mem=()):
    return {"vision": {"cam_head": {"color": b"jpeg"}}, "state": {"x": 1},
            "kfmem_client_state_v1": {"version": 1, "ring": [{"sim_frame": i, "face_view": im} for i, im in enumerate(imgs)],
                                      "mem": [{"sim_frame": 100 + i, "face_view": im} for i, im in enumerate(mem)]},
            "kfmem_history": [{"sim_frame": i, "face_view": im} for i, im in enumerate(imgs)]}


def raw_digest(obs):
    out = []
    for key in ("ring", "mem"):
        out += [hashlib.sha256(e["face_view"].tobytes()).hexdigest() for e in obs["kfmem_client_state_v1"][key]]
    out += [hashlib.sha256(e["face_view"].tobytes()).hexdigest() for e in obs["kfmem_history"]]
    return out


def test_roundtrip_bit_identical_and_dedup():
    enc, dec = Encoder(), Decoder()
    a = frames(4)
    first = request(a)
    wire1 = enc.encode(first)
    assert raw_digest(dec.decode(wire1)) == raw_digest(first)
    second = request(a[2:] + frames(2, 1), mem=a[:1])
    wire2 = enc.encode(second)
    refs = [e["face_view"] for e in wire2["kfmem_client_state_v1"]["ring"] if "__wallx_ref__" in e["face_view"]]
    assert len(refs) == 2
    out = dec.decode(wire2)
    assert raw_digest(out) == raw_digest(second)
    assert out["vision"] == second["vision"] and out["state"] == second["state"]
    assert out["kfmem_history"][0]["face_view"].dtype == np.uint8


def test_uncompressed_passes_through():
    obs = request(frames(2))
    assert Decoder().decode(obs) is obs


def test_ref_miss_resends_without_refs():
    enc = Encoder()
    a = frames(3)
    enc.encode(request(a))  # client believes the server has these
    server = Decoder()  # but this server never saw them (restart)

    class Client:
        calls = 0
        def call(self, func_name, obs):
            Client.calls += 1
            return {"n": len(server.decode(obs)["kfmem_history"])}

    def flaky(func_name, obs):
        try:
            return Client().call(func_name, obs)
        except RefMiss as exc:
            raise RuntimeError(str(exc))

    client = type("C", (), {"call": staticmethod(flaky)})()
    assert call(client, enc, "infer", request(a)) == {"n": 3}
    assert Client.calls == 2  # the reference attempt missed, the full resend succeeded


def test_tampered_frame_rejected():
    enc, dec = Encoder(), Decoder()
    wire = enc.encode(request(frames(1)))
    wire["kfmem_client_state_v1"]["ring"][0]["face_view"]["sha256"] = "0" * 64  # history[0] is a reference to it
    with pytest.raises(ValueError):
        dec.decode(wire)
