"""Bounded worker transport and review-only spatial context/tool projection."""
from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
import signal
import uuid

import numpy as np

from .memory.spatial_service import memory_operation


# Compatibility export: cross-layer parsing is owned by the application boundary.
from .configuration import validate_stmem


def tool(original, *, task_tree=False):
    """Compatibility entry; Context owns the combined interactive action schema."""
    from .context.action_contract import memory_tool
    return memory_tool(original, task_tree=task_tree)


class SpatialWorkerClient:
    def __init__(self, runtime):
        from .configuration import stmem_configuration
        self.runtime = runtime
        self.configuration = stmem_configuration(runtime)
        self.cfg = self.configuration.for_owner("perception")
        self.directory = runtime.output / "stmem"
        self.directory.mkdir()
        from .memory.stmem_frames import SceneFrames
        self.scene_frames=SceneFrames(self.directory/"scene_frames")
        self.latest_scene=None
        from .perception.public_geometry_query import enabled, GeometryStore
        self.geometry_store = (GeometryStore(self.directory / "perception", runtime.output / "public-geometry",
            self.cfg.get("multiview")) if enabled(runtime.cfg) else None)
        from .memory.spatial_service import SpatialMemoryService
        # Preserve artifact layout for existing exports; ownership is in this process.
        self.memory_service = SpatialMemoryService(self.directory / "perception" / "memory",
            self.configuration.for_owner("memory"))
        self.process = None
        self.lock = asyncio.Lock()
        self.observation_lock = asyncio.Lock()
        self.last_context = {"schema": "oeh.stmem.context.v1", "entities": [], "status": "not_observed"}
        self.failed = False
        self.stderr = None
        self.calibration = json.loads(Path(self.cfg["calibration_file"]).read_text(encoding="utf-8"))
        if self.cfg["camera"] not in self.calibration:
            raise ValueError("stmem camera missing from calibration file")
        camera = self.calibration[self.cfg["camera"]]
        if not camera.get("frame_id") or camera.get("convention") != "opencv" or camera.get("units") != "m":
            raise ValueError("stmem calibration requires frame_id, convention=opencv, units=m")
        from oeh_policy.perception.stmem_geometry import backproject
        if camera.get("source") != "observation":
            backproject(np.ones((4, 4)), np.ones((4, 4), bool), camera["K"], camera["world_from_camera"])

    async def start(self):
        cfg = self.configuration.worker_settings()
        config = self.directory / "worker.json"
        config.write_text(json.dumps(cfg), encoding="utf-8")
        self.stderr = (self.directory / "worker.stderr").open("wb")
        self.process = await asyncio.create_subprocess_exec(self.cfg["python"], "-m", "oeh_policy.stmem_perception", "--config", str(config), "--output", str(self.directory / "perception"),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=self.stderr, start_new_session=True, limit=8*1024*1024)
        try:
            line = await asyncio.wait_for(self.process.stdout.readline(), self.cfg["startup_seconds"])
            if json.loads(line) != {"ready": True}:
                raise RuntimeError("perception worker failed preflight")
        except BaseException:
            await self.close()
            raise
        self.runtime.emit("stmem_ready", {"camera": self.cfg["camera"], "perception_seconds": self.cfg["perception_seconds"]})

    async def request(self, payload, timeout):
        async with self.lock:
            if self.failed or self.process is None or self.process.returncode is not None:
                raise RuntimeError("perception worker unavailable")
            rid = uuid.uuid4().hex
            self.process.stdin.write((json.dumps({"id": rid, **payload})+"\n").encode())
            try:
                await self.process.stdin.drain()
                response = json.loads(await asyncio.wait_for(self.process.stdout.readline(), timeout))
                if response.get("id") != rid:
                    raise RuntimeError("worker response mismatch")
            except BaseException:
                self.failed = True
                await self.close()
                raise
            if "error" in response:
                raise ValueError(response["error"])
            return response["result"]

    async def observe(self, packet_time):
        # Serialize evidence acquisition through admission, not just the IPC write.
        async with self.observation_lock:
            return await self._observe(packet_time)

    async def _observe(self, packet_time):
        if self.geometry_store is not None:
            self.geometry_store.invalidate("new_observation_pending")
        capture_manifest = None
        # Archive every native observation before worker inference, including chunk-internal frames.
        calibrations={k:v for k,v in self.calibration.items() if k=='cam_head' and v.get('source')!='observation'}
        calibrations.update(getattr(self.runtime,'stmem_camera_metadata',{}))
        self.latest_scene=self.scene_frames.capture(self.runtime.observation['vision'],
            sim_time=packet_time,calibrations=calibrations,
            entity_ids=[e['entity_id'] for e in self.last_context.get('entities',[])])
        self.runtime.emit('scene_frame',{k:v for k,v in self.latest_scene.items() if k!='entity_ids'})
        camera = self.cfg["camera"]
        calibration = copy.deepcopy(self.calibration[camera])
        # Wrist transforms MUST be timestamped measurements supplied out-of-band by
        # the observation adapter. A static wrist extrinsic is never silently used.
        if camera != "cam_head" or calibration.get("source") == "observation":
            dynamic = getattr(self.runtime, "stmem_camera_metadata", {}).get(camera)
            if dynamic is None:
                raise RuntimeError("required same-observation camera calibration is missing")
            calibration.update(dynamic)
        path = self.directory / ("input-"+uuid.uuid4().hex+".npz")
        if self.cfg.get("multiview"):
            from .perception.multiview import make_capture, save_capture
            capture = make_capture(self.runtime.observation["vision"],
                getattr(self.runtime, "stmem_camera_metadata", {}), self.cfg["multiview"]["cameras"],
                capture_id=self.latest_scene["frame_id"], episode_id=str(self.runtime.output),
                sim_time_s=packet_time)
            stamp = capture["views"][0]["calibration"]
            previous = getattr(self, "_multiview_stamp", None)
            current = (stamp["capture_session"], stamp["capture_sequence"])
            if previous and (current[0] != previous[0] or current[1] <= previous[1]):
                raise ValueError("multiview native capture did not advance within this episode")
            self._multiview_stamp = current
            save_capture(path, capture)
            from .perception.multiview import manifest
            capture_manifest = manifest(capture)
        else:
            np.savez(path, rgb=self.runtime.observation["vision"][camera]["color"], K=calibration["K"], world_from_camera=calibration["world_from_camera"])
        try:
            result = await self.request({"operation": "observe", "input": str(path), "time": packet_time,
                                         "camera": camera, "frame_id": calibration["frame_id"],
                                         "scene_frame_id":self.latest_scene["frame_id"],"sim_time_s":packet_time,
                                         "entity_priors":await memory_operation(self.memory_service, "perception_priors")}, self.cfg["perception_seconds"])
            batch = result
            result = await memory_operation(self.memory_service, "observe", result, instruction=self.runtime.observation.get("instruction", self.runtime.observation.get("task_instruction", "")))
            self.last_context = result["context"]
            if self.geometry_store is not None:
                # Publication failure cannot undo committed Memory or fail an ordinary observation.
                from .planner import stamp
                publication = self.geometry_store.prepare(batch, result, capture_manifest, stamp(self.runtime))
                self.runtime.emit("public_geometry_publication", publication)
            if result['status'] != 'geometry_unavailable':
                self.scene_frames.link_entities(self.latest_scene["frame_id"],self.last_context)
            if "semantic_status" in result:
                self.last_context["semantic_status"] = result["semantic_status"]
            self.runtime.emit("stmem_observation", {"status": result["status"], "duration_s": result["duration_s"], "entities": len(self.last_context["entities"]), "semantic_status":result.get("semantic_status"), "semantic_calls":result.get("semantic_calls",[]),
                "description_states":self.last_context.get("description_states",{})})
            return self.last_context
        except (RuntimeError, ValueError, asyncio.TimeoutError, OSError) as exc:
            self.runtime.emit("stmem_unavailable", {"type": type(exc).__name__, "time": packet_time})
            self.last_context = {**self.last_context, "status": "stale_worker_unavailable", "requested_time": packet_time}
            return self.last_context
        finally:
            path.unlink(missing_ok=True)

    async def update(self,value,now,call_id):
        from .memory.stmem_updates import validate_update
        validate_update(value)
        result=await memory_operation(self.memory_service, "update", value, now, call_id)
        self.last_context=await memory_operation(self.memory_service, "context", now)
        return result

    async def set_working_set(self,value,now,observation_id):
        result=await memory_operation(self.memory_service, "set_working_set", value, now, observation_id)
        if result.get("status")!="stored":raise ValueError("STMem working-set persistence failed")
        self.last_context["working_set"]=result["working_set"]
        return result

    async def read_scene_frame(self, *, frame_id=None, now=None, metadata_only=False):
        """Read archived frame references only; image materialization belongs to Context."""
        return self.scene_frames.read_manifest(frame_id=frame_id, now=now, metadata_only=metadata_only)

    async def read_snapshot(self):
        result = await memory_operation(self.memory_service, "read_snapshot")
        # Perception availability is separate from the committed memory payload.
        process = getattr(self, "process", None)
        unavailable = self.failed or process is None or process.returncode is not None
        result["perception"] = "unavailable" if unavailable else "available"
        return result

    async def query(self, arguments, now):
        from .memory.stmem_queries import validate_query,QueryInputError
        query = {k:v for k,v in arguments.items() if k!='kind'}
        try:
            validate_query(arguments)
        except QueryInputError as exc:
            return {"status":"invalid_query","field":exc.field,"error":str(exc),"no_execution":True,
                "hint":"Use exact entity_id for current/at/trajectory; resolve accepts one exact STMem label and returns IDs only; snapshot lists IDs"}
        if query['operation']=='frame_calibration':
            return self.scene_frames.calibration(**{k:v for k,v in query.items() if k!='operation'},now=now)
        if query['operation']=='frames':
            from oeh_policy.context.context_views import frames_query_model_view
            return frames_query_model_view(self.scene_frames.query(**{k:v for k,v in query.items() if k!='operation'},now=now))
        try:
            result = await memory_operation(self.memory_service, "query", **query, now=now)
            self.last_context = await memory_operation(self.memory_service, "context", now)
            result["spatial_context"] = self.last_context
            if query['operation']=='snapshot' and query.get('include_images'):
                scenes=self.scene_frames.query(frame_ids=[self.latest_scene['frame_id']] if self.latest_scene and self.latest_scene['sim_time']==now else ['missing'],
                    k=4,limit=min(3,query.get('max_images',3)),now=now)
                result['_image_items']=scenes.pop('_image_items',[])
                from oeh_policy.context.context_views import frames_query_model_view
                result['scene_frames']=frames_query_model_view(scenes)
            return result
        except (RuntimeError,ValueError,asyncio.TimeoutError,OSError) as exc:
            status="invalid_query" if isinstance(exc,QueryInputError) or (isinstance(exc,ValueError) and str(exc).startswith('QueryInputError:')) else "memory_unavailable"
            return {"status":status,"error_type":type(exc).__name__,"error":str(exc)[:300],"query":query,
                "retryable":status=='memory_unavailable',"no_execution":True}

    async def close(self):
        if self.geometry_store is not None:
            self.geometry_store.invalidate("worker_closed")
        try:
            if self.process and self.process.returncode is None:
                try:
                    if not self.failed:
                        try:
                            self.process.stdin.write((json.dumps({"id":uuid.uuid4().hex,"operation":"close"})+"\n").encode())
                            await self.process.stdin.drain()
                            await asyncio.wait_for(self.process.stdout.readline(),2.)
                        except (OSError,RuntimeError,asyncio.TimeoutError):
                            pass
                finally:
                    # Runtime's bounded cleanup can cancel the graceful wait; still reap this worker.
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await self.process.wait()
        finally:
            if self.stderr:
                self.stderr.close()
