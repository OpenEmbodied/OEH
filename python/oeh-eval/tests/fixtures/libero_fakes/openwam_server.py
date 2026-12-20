"""Test double of OpenWAM's `openwam/deploy/server.py` (XPolicyLab fa431ec).

Same CLI flags, `main` sequence, `build_server_from_config` signature, `PolicyServer`
methods and WebSocket message protocol as the pinned file; no model. Installed as
`openwam/deploy/server.py` in the tests' fake OpenWAM checkout. Actions are a
deterministic function of the request count since reset and the sent state, so the
direct and OEH conditions of one fixture episode must produce identical actions.
"""

import argparse
import asyncio
import base64
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

OBS, RESET, PING = "obs", "reset", "ping"
ACTION, RESET_ACK, PONG, ERROR = "action", "reset_ack", "pong", "error"
ERR_UNKNOWN_TYPE, ERR_OBS_VALIDATION, ERR_INTERNAL = "unknown_message_type", "obs_validation_error", "internal_error"
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


class ObsValidationError(ValueError):
    pass


class PolicyServer:
    def __init__(self, engine, cfg):
        self.engine = engine
        self.cfg = cfg
        self._policy = None
        self._request_count = 0

    def _init_policy(self):
        self._policy = "fixture-policy"

    def _ckpt_contract(self):
        return {"representation": "eef"}

    def predict(self, obs):
        self._init_policy()
        images = obs.get("images")
        if not isinstance(images, dict) or not images.get("head_camera"):
            raise ObsValidationError("head_camera is required")
        for key in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
            if images.get(key) is not None:
                base64.b64decode(images[key], validate=True)
        state = obs.get("state")
        if not isinstance(obs.get("prompt"), str) or not isinstance(state, list) or len(state) != 10:
            raise ObsValidationError("prompt and EEF10 state are required")
        k = self._request_count
        self._request_count += 1
        drift = round(float(state[0]), 3)
        action = [0.2 * ((k % 5) - 2) / 2 + 0.01 * drift, 0.05, -0.03 * (k % 3),
                  1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0 if k % 4 < 2 else -1.0]
        return {"action": action, "step": self._request_count, "latency_ms": 0.1}

    def reset(self):
        self._request_count = 0

    def shutdown(self):
        pass

    def run(self, host="0.0.0.0", port=8848):
        import websockets

        self._init_policy()

        async def ws_handler(websocket):
            try:
                async for message in websocket:
                    try:
                        data = json.loads(message)
                        msg_type = data.get("type", OBS)
                        if msg_type == RESET:
                            self.reset()
                            await websocket.send(json.dumps({"type": RESET_ACK}))
                        elif msg_type == OBS:
                            result = self.predict(data)
                            result["type"] = ACTION
                            await websocket.send(json.dumps(result))
                        elif msg_type == PING:
                            await websocket.send(json.dumps({"type": PONG, **self._ckpt_contract()}))
                        else:
                            await websocket.send(json.dumps({"type": ERROR, "code": ERR_UNKNOWN_TYPE,
                                                             "message": f"Unknown message type: {msg_type}"}))
                    except ObsValidationError as e:
                        await websocket.send(json.dumps({"type": ERROR, "code": ERR_OBS_VALIDATION,
                                                         "message": str(e)}))
                    except Exception as e:
                        await websocket.send(json.dumps({"type": ERROR, "code": ERR_INTERNAL, "message": str(e)}))
            except websockets.exceptions.ConnectionClosed:
                pass

        async def serve():
            async with websockets.serve(ws_handler, host, port, max_size=MAX_MESSAGE_BYTES, ping_interval=None):
                await asyncio.Future()

        asyncio.run(serve())


def _load_deploy_yaml(config_path=None):
    import yaml
    path = Path(config_path) if config_path else Path(__file__).resolve().parents[2] / "configs" / "deploy.yaml"
    cfg = yaml.safe_load(path.read_text()) or {}
    if "defaults" in cfg:
        cfg["defaults"] = []
    return cfg


def build_server_from_config(cfg, ckpt_dir, device="cuda", ckpt_name=None):
    directory = Path(ckpt_dir)
    for name in ("config.yaml", "normalization_stats.npy", ckpt_name):
        if not name or not (directory / name).is_file():
            raise FileNotFoundError(directory / str(name))
    return PolicyServer(engine={"device": device, "ckpt": str(directory / ckpt_name)}, cfg=cfg)


def _build_argparser():
    parser = argparse.ArgumentParser(description="Fixture OpenWAM policy server")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--ckpt-dir", type=str, default=None)
    parser.add_argument("--ckpt-name", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--denoise-steps", type=int, default=None, dest="denoise_steps")
    parser.add_argument("--denoise-mode", type=str, choices=["sync", "async"], default=None, dest="denoise_mode")
    parser.add_argument("--lead-modality", type=str, choices=["action", "video"], default=None, dest="lead_modality")
    parser.add_argument("--variance-shift-alpha", type=float, default=None, dest="variance_shift_alpha")
    parser.add_argument("--linear-offset", type=float, default=None, dest="linear_offset")
    parser.add_argument("--compile-enabled", type=str, default=None)
    parser.add_argument("--inference-mode", choices=("sync", "async"), default=None, dest="inference_mode")
    parser.add_argument("--inference-horizon", type=int, default=None, dest="inference_horizon")
    parser.add_argument("--inference-delay-steps", type=int, default=None, dest="inference_delay_steps")
    parser.add_argument("overrides", nargs="*")
    return parser


def main(argv=None):
    args = _build_argparser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    cfg = _load_deploy_yaml(args.config)
    if args.overrides:
        raise SystemExit("fixture server: dotlist overrides are not modelled")
    inference = dict(cfg.get("inference") or {})
    for key in ("denoise_steps", "denoise_mode", "lead_modality", "variance_shift_alpha", "linear_offset",
                "inference_mode", "inference_horizon", "inference_delay_steps"):
        if getattr(args, key) is not None:
            inference[key] = getattr(args, key)
    cfg["inference"] = inference
    ckpt_dir = args.ckpt_dir or cfg.get("checkpoint_path")
    device = args.device or str(cfg.get("device", "cuda"))
    server_cfg = cfg.get("server") or {}
    host = args.host or server_cfg.get("host", "0.0.0.0")
    port = args.port or server_cfg.get("port", 8848)
    server = build_server_from_config(cfg=cfg, ckpt_dir=ckpt_dir, device=device, ckpt_name=args.ckpt_name)
    server.run(host=host, port=port)


if __name__ == "__main__":
    main()
