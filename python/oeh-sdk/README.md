# oeh-sdk

The Python side of the OpenEmbodied-Harness boundary protocol: one line of JSON-RPC
2.0 per message over a Unix socket, no runtime dependencies, asyncio throughout.

The connection is **symmetric**. A client calls the kernel, and the kernel calls back:
`capability/execute` and `approval/request` are requests *it* sends and expects answers
to, and `brain/turn`, `brain/steer`, `event`, `plugin/state` and `shutdown` are
notifications it pushes. Everything in this package follows from that.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,frames]"
.venv/bin/pytest -q
```

`frames` is the extra for shared-memory frame transport (`iceoryx2`), and only
`oeh_sdk.frames` imports it: the RPC client has no dependencies and never will, because
frames do not travel over JSON. Without the extra everything but `tests/test_frames.py`
still runs, and that file skips.

## The four roles

```python
from oeh_sdk import Client, Plugin, Brain, Approver, StreamDecl
```

**`Client`** — the connection.

```python
client = await Client.connect_uds("./run/oeh.sock")
print((await client.call("robot/state"))["fsm"])   # "STANDING"
client.on_notification("event", lambda ev: print(ev["kind"]))
await client.call("log/tail", {"prefixes": ["obs", "act"]})
```

`call` raises `RpcError` with a `code`; the four worth branching on are `KERNEL_GONE`
(-32000, do not retry), `NOT_ATTACHED` (-32001, this connection holds no such
brain/turn/fiber), `REFUSED` (-32002, a policy refusal) and `TIMEOUT` (-32003).

**`Plugin`** — a cross-process fiber. `plugin/register` is the only method on this
boundary that changes the kernel tree: afterwards this process is a fiber like any
in-process one, and disposing it (unregister, disconnect, or a missed heartbeat) undoes
everything it registered.

```python
p = Plugin(name="py-arm", provide=["adapter.arm"],
           streams=[StreamDecl("arm_state", "oeh.ArmState", 50.0)],
           heartbeat_ms=1000)

@p.capability("wave", "motion", "low", {"type": "object"}, lease_ttl_s=2.0)
async def wave(params, ctx):
    ctx.heartbeat()                 # hold the lease while you work
    if ctx.cancelled.is_set():      # e-stop, interrupt, expired lease
        return {"stopped": True}
    return {"waved": params["times"]}

await p.register(client)
p.channels["arm_state"].channel     # where to publish frames — never compute this
```

The kernel's reply to `plugin/register` (and to `stream/subscribe`) carries the
`channel` and `schema_id` for every declared stream. They are per-run values; a client
that derives them itself publishes into a channel nobody reads.

Three things about a plugin's lifetime are easy to get wrong:

* **One plugin per `Client`.** `capability/execute` is a single reverse-request handler
  on the connection, so a second `Plugin` would take it over and answer "no body for X"
  to the first one's capabilities. `register` raises rather than letting that happen
  silently. The kernel itself allows several fibers per connection; this is the SDK's
  limit. The claim is released as soon as the plugin leaves the capability surface —
  `unregister`, or a kernel-side disposal — so the connection can be handed on.
* **`p.disposed`** is an `asyncio.Event`, set when the kernel disposes the fiber out
  from under you — a missed heartbeat, an operator dispose. Nothing else tells you: the
  only other symptom is that `capability/execute` stops arriving. `p.disposed_error`
  says why. A dispose *you* asked for (`unregister`) does not set it, so a supervisor
  that reacts to it by re-registering will not undo its own shutdown. The Event object
  survives a re-register, so it is safe to park on across one.
* **`await p.unregister()` raises** on anything but NOT_ATTACHED (which means the fiber
  is already gone, i.e. the state you asked for). It promises your capabilities are off
  the surface when it returns, so it must not return quietly when they are not.

**`Brain`** — woken by the kernel, never polling.

```python
class Fast(Brain):
    brain_id = "fast"
    wake_policy = {"default": "accumulate", "rules": {"obs/person": "wake"}}

    async def on_turn(self, turn):
        out = await turn.propose("walk", {"vx": 0.2, "duration_s": 1.0})
        if out["outcome"] == "refused":
            await turn.say(f"I cannot: {out['reason']}")
        await turn.done()

    async def on_steer(self, observation): ...
    async def on_interrupt(self): ...

await Fast().attach(client)
```

`propose` returns the `Outcome` — `{"outcome": "executed", "result": ...}`, or
`refused` / `failed` / `cancelled` / `preempted` with a `reason` — and waits for the
whole admission round trip. A refusal is an answer, not an error. `say` and
`ask_human` are proposals too, through the same rule chain.

A directed `turn/steer` from a console arrives as `brain/turn` if the brain was idle
(with `wake_reason.kind == "brain/steer"`) and as `brain/steer` if it was running.
Handle both.

**`Approver`** — the one connection per kernel that answers `Ask`.

```python
class Console(Approver):
    name = "operator-1"
    async def decide(self, request):
        return (True, "looks safe")     # (allow, reason)

await Console().attach(client)
```

`approval/attach` is preemptive: a later attach displaces the earlier one, which
receives `approval/detached {"reason": "replaced"}`. Everything is fail-closed — an
approver that is unreachable, slow or unparseable is read as a denial. And there is no
cancellation for an abandoned `Ask`: a UI must time its own prompts out.

## Frames

Frames do not go over the socket — not one, and certainly not `lowstate` at 500 Hz. The
protocol only ever **names** a channel, and the bytes go through iceoryx2 shared memory.
`oeh_sdk.frames` is that side, and it needs the `frames` extra.

```python
from oeh_sdk.frames import FramePublisher, FrameSubscriber

await p.register(client)                               # -> p.channels
pub = FramePublisher(p.channels["arm_state"].channel)
pub.publish_json({"q": [0.0] * 7})                     # or publish(b"...")

ch = await client.call("stream/subscribe", {"stream_id": "lowstate"})
sub = FrameSubscriber(ch["channel"])                   # this call started the egress
for frame in sub.poll_json():                          # [] when nothing is queued
    print(frame["gravity_proj_z"])
```

Four things to know:

* **Never compute a channel name.** It carries the run tag (`oeh/<run_tag>/<stream_id>`)
  because iceoryx2 service names are machine-global — two kernels on one host must not
  share a `lowstate`. `plugin/register` and `stream/subscribe` hand it back; a derived
  name publishes into a channel nobody reads, and says nothing about it.
* **No replay.** `history_size` is 0: a subscriber gets frames sent *after* it exists.
  Frame history lives in the kernel's `FrameStore`, not in the channel. Subscribe, then
  wait.
* **Poll, do not wait.** There is no `wait()` and there will not be one. An iceoryx2
  event `Listener` rewrites the whole **process** umask while it binds its socket, so a
  directory some other thread creates in that window loses its `x` bit — a failure that
  lands on an innocent victim with nothing pointing back at the frame layer. A publisher
  still notifies (a `Notifier` connects rather than binds), for anyone who does listen.
* **The queue depths are an agreement with the Rust side**, not a tuning knob: both
  halves call `open_or_create` on the same service, so whoever arrives first creates it
  and the other's numbers are checked against it. `SUB_BUFFER`, `HISTORY`,
  `MAX_PUBLISHERS`, `MAX_SUBSCRIBERS`, `MAX_LISTENERS` and `MAX_NOTIFIERS` in
  `oeh_sdk/frames.py` are the same constants as in `crates/oeh-rpc/src/frames.rs`, and
  changing one without the other breaks the channel rather than degrading it.

The two `iceoryx2` version pins are the same kind of agreement and are **not** checked
at runtime: this package's `frames` extra pins `iceoryx2==0.10.0`
(`python/oeh-sdk/pyproject.toml`), the Rust workspace pins `iceoryx2 = "0.10"`
(`Cargo.toml`). A real mismatch would most likely fail loudly at `open_or_create` (the
shared-memory layout iceoryx2 itself checks), but that is not guaranteed — keep the two
pins in step by hand when either one moves.

Loan failures (a payload too large for the segment to grow into) surface as
`oeh_sdk.frames.FrameError`, with the channel name and the offending byte count in the
message rather than just the binding's own terse exception (`LoanError:
ExceedsMaxLoanSize`); the original exception is still there as `__cause__`.

Nothing in this module blocks, so it is safe to call from inside an asyncio loop.

## Layout

| file | what |
|---|---|
| `oeh_sdk/protocol.py` | the method table and every params/result shape, transcribed from `crates/oeh-proto/src/rpc.rs` |
| `oeh_sdk/rpc.py` | the asyncio client: read task, write task, one task per reverse request |
| `oeh_sdk/plugin.py` | `Plugin`, `StreamDecl`, `CapabilityDecl`, `ExecCtx` |
| `oeh_sdk/brain.py` | `Brain`, `TurnCtx` |
| `oeh_sdk/approval.py` | `Approver` |
| `oeh_sdk/frames.py` | `FramePublisher`, `FrameSubscriber` — iceoryx2, the `frames` extra, the only file here with a dependency |

## Tests

`tests/test_protocol.py` walks `crates/oeh-proto/fixtures/rpc/*.json` — the same
fixtures the Rust side asserts against — and fails if either half knows a method the
other does not, if any shape stops round-tripping, or if a fixture carries a key no
dataclass has a field for. That last check is the one that catches a *forgotten*
field: `from_dict` drops unknown keys, so a dataclass missing a field round-trips
perfectly while silently throwing part of the message away.

Every other test boots a **real kernel** (`oeh run --profile
profiles/dev-mock-rpc.yaml`) in a temp directory and talks to it over a real socket.
A hand-written stub would be written from the same misunderstanding as the code it is
checking, so it would agree with any mistake worth catching.

`tests/test_frames.py` is that argument at its sharpest: a frame channel is agreed
*outside* the protocol, so there is no fixture to check it against, and two sides that
disagree about a service name or a queue depth both look healthy while the channel
stays empty. It publishes into a channel the kernel named and watches `robot/health`'s
`frames` climb, then reads the kernel's own 500 Hz `lowstate` back out.
