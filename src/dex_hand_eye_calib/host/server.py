"""FastAPI + MJPEG live-stream backend for the Dexterous Hand-Eye Calibration Host Workstation."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from dex_hand_eye_calib.host.state import CalibrationHostController, PKG_ROOT
from dex_hand_eye_calib.pipeline import CalibrationPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CameraConnectReq(BaseModel):
    camera_type: str
    camera_config: str | None = None
    dataset_path: str | None = None


class HandConnectReq(BaseModel):
    driver_type: str = "revo3_sdk"
    port: str | None = None
    serial: str | None = None


class HandSwitchReq(BaseModel):
    hand_name: str


class LoadPathReq(BaseModel):
    path: str


class PresetMoveReq(BaseModel):
    pose_name: str
    poses_lib: str | None = None
    duration_s: float = 1.2


class JointMoveReq(BaseModel):
    q_cad_deg: list[float]
    duration_s: float = 0.35


class JointZeroTweakReq(BaseModel):
    index: int
    value_deg: float


class SafetyCheckReq(BaseModel):
    poses_name: str
    min_clearance_mm: float = 5.0


class PoolSolveReq(BaseModel):
    mode: str = "extrinsics_only"
    use_depth: bool = False
    global_init: bool = False
    run_ablations: bool = False


class ActiveLoopReq(BaseModel):
    poses_name: str = "revo3_right_d405_8"
    mode: str = "extrinsics_only"
    move_s: float = 1.1
    settle_s: float = 0.55
    avg_frames: int = 3
    use_depth: bool = False
    global_init: bool = False
    run_ablations: bool = True
    min_clearance_mm: float = 5.0


class PipelineReq(BaseModel):
    config: str
    dry_run_export: bool = True
    active_authorized: bool = False


class ExportReq(BaseModel):
    exporter: str
    target: str
    options: dict[str, Any] = {}


class OfflineStepReq(BaseModel):
    index: int


def create_host_app(controller: CalibrationHostController | None = None) -> FastAPI:
    ctrl = controller or CalibrationHostController()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        ctrl.close()

    app = FastAPI(title="Dex Hand-Eye Calibration Host Workstation", lifespan=lifespan)
    app.state.controller = ctrl

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        return ctrl.get_state_snapshot()

    @app.get("/api/catalog")
    def api_catalog() -> dict[str, Any]:
        return ctrl.get_catalog()

    @app.get("/api/frame.jpg")
    def api_frame() -> Response:
        with ctrl._lock:
            jpg = ctrl.latest_jpeg
        if not jpg:
            raise HTTPException(status_code=404, detail="No camera frame available yet")
        return Response(content=jpg, media_type="image/jpeg")

    @app.get("/api/stream.mjpeg")
    def api_stream() -> StreamingResponse:
        def _gen():
            last_seq = -1
            while not ctrl._shutdown_ev.is_set():
                with ctrl._lock:
                    seq = ctrl.latest_frame_seq
                    jpg = ctrl.latest_jpeg
                if jpg is not None and seq != last_seq:
                    last_seq = seq
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n"
                        + jpg + b"\r\n"
                    )
                else:
                    time.sleep(0.03)
        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/file")
    def api_file(path: str = Query(...)) -> FileResponse:
        p = Path(path).expanduser().resolve()
        allowed_roots = [PKG_ROOT.resolve(), ctrl.out_root.resolve(), Path("/tmp").resolve()]
        if not any(p == root or root in p.parents for root in allowed_roots):
            raise HTTPException(status_code=403, detail="Access denied outside workspace/runs directories")
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"File not found: {p}")
        return FileResponse(str(p))

    # --- Camera ---
    @app.post("/api/camera/connect")
    def api_cam_connect(req: CameraConnectReq) -> dict[str, Any]:
        try:
            return {"ok": True, "info": ctrl.connect_camera(req.camera_type, camera_config=req.camera_config, dataset_path=req.dataset_path)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/camera/disconnect")
    def api_cam_disconnect() -> dict[str, Any]:
        ctrl.disconnect_camera()
        return {"ok": True}

    @app.post("/api/camera/offline_step")
    def api_cam_offline_step(req: OfflineStepReq) -> dict[str, Any]:
        try:
            return ctrl.select_offline_frame(req.index)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Hand ---
    @app.post("/api/hand/switch_spec")
    def api_hand_switch(req: HandSwitchReq) -> dict[str, Any]:
        try:
            return ctrl.switch_hand_spec(req.hand_name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hand/connect")
    def api_hand_connect(req: HandConnectReq) -> dict[str, Any]:
        try:
            return {"ok": True, "info": ctrl.connect_hand(driver_type=req.driver_type, port=req.port, serial=req.serial)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hand/disconnect")
    def api_hand_disconnect() -> dict[str, Any]:
        ctrl.disconnect_hand()
        return {"ok": True}

    @app.post("/api/hand/arm")
    def api_hand_arm() -> dict[str, Any]:
        try:
            return ctrl.arm_hand()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hand/disarm")
    def api_hand_disarm() -> dict[str, Any]:
        return ctrl.disarm_hand()

    @app.post("/api/hand/estop")
    def api_hand_estop() -> dict[str, Any]:
        return ctrl.estop()

    @app.post("/api/hand/open_pose")
    def api_hand_open_pose() -> dict[str, Any]:
        try:
            return ctrl.move_to_open_pose()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hand/move_preset")
    def api_hand_move_preset(req: PresetMoveReq) -> dict[str, Any]:
        try:
            return ctrl.move_to_preset(req.pose_name, poses_lib=req.poses_lib, duration_s=req.duration_s)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/hand/move_joints")
    def api_hand_move_joints(req: JointMoveReq) -> dict[str, Any]:
        try:
            return ctrl.move_joints_cad_deg(req.q_cad_deg, duration_s=req.duration_s)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Overlay & Extrinsics ---
    @app.post("/api/overlay/settings")
    def api_overlay_settings(patch: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "overlay": ctrl.set_overlay_cfg(patch)}

    @app.post("/api/extrinsics/delta")
    def api_ext_delta(patch: dict[str, float]) -> dict[str, Any]:
        return ctrl.set_manual_delta(patch)

    @app.post("/api/extrinsics/commit")
    def api_ext_commit() -> dict[str, Any]:
        return ctrl.commit_manual_delta()

    @app.post("/api/extrinsics/reset")
    def api_ext_reset() -> dict[str, Any]:
        return ctrl.reset_manual_delta()

    @app.post("/api/extrinsics/restore")
    def api_ext_restore() -> dict[str, Any]:
        return ctrl.restore_orig_extrinsics()

    @app.post("/api/extrinsics/load")
    def api_ext_load(req: LoadPathReq) -> dict[str, Any]:
        try:
            return ctrl.load_extrinsics_from_path(req.path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/zeros/load")
    def api_zeros_load(req: LoadPathReq) -> dict[str, Any]:
        try:
            return ctrl.load_zeros_from_path(req.path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/zeros/tweak")
    def api_zeros_tweak(req: JointZeroTweakReq) -> dict[str, Any]:
        try:
            return ctrl.tweak_joint_zero_deg(req.index, req.value_deg)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Pool & Solvers ---
    @app.post("/api/snapshot")
    def api_snapshot() -> dict[str, Any]:
        try:
            return {"ok": True, "path": ctrl.save_snapshot()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pool/add")
    def api_pool_add() -> dict[str, Any]:
        try:
            return {"ok": True, "pool_size": ctrl.add_current_to_pool()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pool/clear")
    def api_pool_clear() -> dict[str, Any]:
        return {"ok": True, "pool_size": ctrl.clear_pool()}

    @app.post("/api/safety/check")
    def api_safety_check(req: SafetyCheckReq) -> dict[str, Any]:
        try:
            return ctrl.check_safety(req.poses_name, min_clearance_mm=req.min_clearance_mm)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/solve/single")
    def api_solve_single() -> dict[str, Any]:
        try:
            ctrl.start_single_frame_irls()
            return {"ok": True}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/solve/pool")
    def api_solve_pool(req: PoolSolveReq) -> dict[str, Any]:
        try:
            ctrl.start_pool_solve(
                mode=req.mode,
                use_depth=req.use_depth,
                global_init=req.global_init,
                run_ablations=req.run_ablations,
            )
            return {"ok": True}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/auto/capture_and_solve")
    def api_auto_loop(req: ActiveLoopReq) -> dict[str, Any]:
        try:
            ctrl.start_active_capture_and_solve(
                poses_name=req.poses_name,
                mode=req.mode,
                move_s=req.move_s,
                settle_s=req.settle_s,
                avg_frames=req.avg_frames,
                use_depth=req.use_depth,
                global_init=req.global_init,
                run_ablations=req.run_ablations,
                min_clearance_mm=req.min_clearance_mm,
            )
            return {"ok": True}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pipeline/validate")
    def api_pipe_validate(req: PipelineReq) -> dict[str, Any]:
        try:
            pipe = CalibrationPipeline.from_yaml(req.config)
            errs = pipe.validate()
            return {
                "valid": len(errs) == 0,
                "name": pipe.spec.name,
                "stages": [{"id": s.id, "kind": s.kind, "enabled": s.enabled} for s in pipe.spec.stages],
                "errors": errs,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pipeline/run")
    def api_pipe_run(req: PipelineReq) -> dict[str, Any]:
        try:
            ctrl.start_pipeline_run(
                req.config,
                dry_run_export=req.dry_run_export,
                active_authorized=req.active_authorized,
            )
            return {"ok": True}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Export & Runs ---
    @app.post("/api/export")
    def api_export(req: ExportReq) -> dict[str, Any]:
        try:
            return ctrl.export_current(req.exporter, req.target, req.options)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/runs/load")
    def api_runs_load(req: LoadPathReq) -> dict[str, Any]:
        try:
            return ctrl.load_historical_run(req.path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def run_host_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    hand_name: str = "revo3_right",
    init_extrinsics: Path | None = None,
    init_zeros: Path | None = None,
    auto_camera: str | None = None,
    auto_camera_config: str | None = None,
    auto_dataset: str | None = None,
    auto_open_browser: bool = True,
) -> None:
    import uvicorn
    import webbrowser

    ctrl = CalibrationHostController(
        hand_name=hand_name,
        init_extrinsics=init_extrinsics,
        init_zeros=init_zeros,
    )
    if auto_camera:
        try:
            ctrl.connect_camera(auto_camera, camera_config=auto_camera_config, dataset_path=auto_dataset)
        except Exception as exc:
            ctrl.log("WARN", f"启动自动连接相机 [{auto_camera}] 失败: {exc}")

    app = create_host_app(ctrl)
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"
    print(f"[hand-eye-calib host] 上位机已启动 -> {url}  (按 Ctrl+C 退出，自动安全释放电机)", flush=True)
    if auto_open_browser:
        def _open() -> None:
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        import threading
        threading.Thread(target=_open, daemon=True).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
