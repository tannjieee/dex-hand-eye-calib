"""Automated tests for the FastAPI + MuJoCo Host Workstation (上位机)."""
from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient

from dex_hand_eye_calib.host import CalibrationHostController, create_host_app


def test_host_workstation_sim_and_apis(tmp_path: Path):
    ctrl = CalibrationHostController(hand_name="revo3_right", out_root=tmp_path / "host_out")
    app = create_host_app(ctrl)

    with TestClient(app) as client:
        # 1. Index HTML & catalog
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "手眼与关节零位标定上位机" in r_html.text

        r_cat = client.get("/api/catalog")
        assert r_cat.status_code == 200
        cat = r_cat.json()
        assert "revo3_right" in cat["hands"]
        assert "sim_end_to_end_demo" in cat["pipelines"]

        # 2. Connect live MuJoCo simulated camera & verify real-time overlay JPEG rendering
        r_cam = client.post("/api/camera/connect", json={"camera_type": "sim"})
        assert r_cam.status_code == 200

        # Wait briefly for first rendered frame
        jpg_bytes = b""
        for _ in range(30):
            rf = client.get("/api/frame.jpg")
            if rf.status_code == 200 and len(rf.content) > 2000:
                jpg_bytes = rf.content
                break
            time.sleep(0.1)
        assert jpg_bytes.startswith(b"\xff\xd8\xff"), "Expected valid JPEG from live MuJoCo overlay stream"

        # 3. 6-DoF manual delta + commit + restore + joint zero tweak + pool add
        r_d = client.post("/api/extrinsics/delta", json={"dx": 2.5, "rz": 1.0})
        assert r_d.status_code == 200
        assert client.post("/api/extrinsics/commit").status_code == 200
        assert client.post("/api/extrinsics/restore").status_code == 200
        assert client.post("/api/zeros/tweak", json={"index": 0, "value_deg": 1.25}).status_code == 200

        r_pool = client.post("/api/pool/add")
        assert r_pool.status_code == 200 and r_pool.json()["pool_size"] == 1

        # 4. Offline safety check & pipeline validation
        r_safe = client.post("/api/safety/check", json={"poses_name": "revo3_right_d405_8", "min_clearance_mm": 5.0})
        assert r_safe.status_code == 200 and r_safe.json()["passed"] is True

        r_val = client.post("/api/pipeline/validate", json={"config": "sim_end_to_end_demo"})
        assert r_val.status_code == 200 and r_val.json()["valid"] is True

        # 5. Atomic export to temp file
        exp_target = tmp_path / "exported_d405.json"
        r_exp = client.post(
            "/api/export",
            json={"exporter": "reorientation_extrinsics_json", "target": str(exp_target)},
        )
        assert r_exp.status_code == 200 and exp_target.is_file()

        # 6. State snapshot & E-STOP always respond cleanly
        r_st = client.get("/api/state")
        assert r_st.status_code == 200
        st = r_st.json()
        assert st["hand"]["dof"] == 21
        assert st["camera"]["has_frame"] is True
        assert len(st["joints"]) == 21

        assert client.post("/api/hand/estop").status_code == 200
        assert client.post("/api/camera/disconnect").status_code == 200
