"""Global 6-DoF coarse initialization (motion-based multi-pose & static palm fallback)."""
from __future__ import annotations

import math
import time

import cv2
import mujoco
import numpy as np

from dex_hand_eye_calib.core.pinhole import look_at_T_cb, perturb_T_cb_around_pivot
from dex_hand_eye_calib.core.renderer import MuJoCoContourEngine
from dex_hand_eye_calib.core.types import CameraIntrinsics, SE3Transform
from dex_hand_eye_calib.models.hand_spec import HandModelSpec


def nelder_mead(
    fn,
    x0: np.ndarray,
    steps: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> tuple[np.ndarray, float]:
    """Lightweight Nelder-Mead simplex optimizer for non-smooth Chamfer/IoU coarse losses."""
    n = len(x0)
    simplex = [np.array(x0, dtype=np.float64)]
    for i in range(n):
        pt = np.array(x0, dtype=np.float64)
        pt[i] += steps[i]
        simplex.append(pt)
    vals = [float(fn(p)) for p in simplex]

    for _ in range(max_iter):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if vals[-1] - vals[0] < tol and np.max(np.abs(np.asarray(simplex) - simplex[0])) < 1e-5:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        vr = float(fn(xr))
        if vals[0] <= vr < vals[-2]:
            simplex[-1], vals[-1] = xr, vr
        elif vr < vals[0]:
            xe = centroid + 2.0 * (xr - centroid)
            ve = float(fn(xe))
            if ve < vr:
                simplex[-1], vals[-1] = xe, ve
            else:
                simplex[-1], vals[-1] = xr, vr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            vc = float(fn(xc))
            if vc < vals[-1]:
                simplex[-1], vals[-1] = xc, vc
            else:
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = float(fn(simplex[i]))

    order = np.argsort(vals)
    return simplex[order[0]], float(vals[order[0]])


def coarse_global_init_from_motion(
    hand_spec: HandModelSpec,
    grays_ideal: list[np.ndarray],
    q_list: list[np.ndarray],
    intrinsics_ideal: CameraIntrinsics,
    *,
    depths_m: list[np.ndarray | None] | None = None,
    max_fg_depth_m: float = 0.48,
    top_k: int = 4,
    verbose: bool = True,
) -> SE3Transform:
    """Clutter-immune global 6-DoF initialization using cross-pose moving-finger silhouettes.

    When metric RGB-D depth maps `depths_m` are provided, automatically masks out background
    motion/clutter beyond `max_fg_depth_m` before extracting moving-finger union silhouettes.
    """
    t0 = time.perf_counter()
    n_poses = len(grays_ideal)
    if n_poses < 2:
        if n_poses == 1:
            return coarse_global_init_static_palm(
                hand_spec,
                grays_ideal[0],
                q_list[0],
                intrinsics_ideal,
                depth_m=depths_m[0] if depths_m else None,
                max_fg_depth_m=max_fg_depth_m,
                verbose=verbose,
            )
        raise ValueError("Global coarse initialization requires at least 1 pose.")

    h, w = grays_ideal[0].shape[:2]
    work_grays = [g.copy() for g in grays_ideal]
    metric_fg_depths: list[float] = []
    dep_half_list: list[np.ndarray | None] = [None] * n_poses
    dep_qtr_list: list[np.ndarray | None] = [None] * n_poses
    h2_tmp, w2_tmp = max(32, h // 2), max(32, w // 2)
    w4_tmp, h4_tmp = max(16, w // 4), max(16, h // 4)
    if depths_m is not None and any(d is not None for d in depths_m):
        fg_union = np.zeros((h, w), dtype=np.uint8)
        for idx_d, d in enumerate(depths_m):
            if d is not None:
                valid_d = np.isfinite(d) & (d > 0.06) & (d < float(max_fg_depth_m))
                fg_union |= valid_d.astype(np.uint8)
                if int(valid_d.sum()) > 400:
                    metric_fg_depths.append(float(np.median(d[valid_d])))
                dep_half_list[idx_d] = cv2.resize(d, (w2_tmp, h2_tmp), interpolation=cv2.INTER_NEAREST)
                dep_qtr_list[idx_d] = cv2.resize(d, (w4_tmp, h4_tmp), interpolation=cv2.INTER_NEAREST)
        if int(fg_union.sum()) > 800:
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            fg_mask = cv2.dilate(fg_union, k_dil) > 0
            if verbose:
                bg_pct = 100.0 * (1.0 - float(fg_mask.mean()))
                print(
                    f"[coarse-init] Metric depth foreground mask (<{max_fg_depth_m:.2f}m) removed {bg_pct:.1f}% background",
                    flush=True,
                )
            work_grays = [np.where(fg_mask, g, 0).astype(np.uint8) for g in work_grays]

    f_ideal = 0.5 * (intrinsics_ideal.fx + intrinsics_ideal.fy)
    fx, fy, cx, cy = intrinsics_ideal.fx, intrinsics_ideal.fy, intrinsics_ideal.cx, intrinsics_ideal.cy

    stack = np.stack(work_grays, axis=0).astype(np.float32)
    img_med = np.median(stack, axis=0)
    img_span = stack.max(axis=0) - stack.min(axis=0)

    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mov_union_raw = (img_span > 26.0).astype(np.uint8)
    mov_union_raw = cv2.morphologyEx(mov_union_raw, cv2.MORPH_OPEN, k7)
    mov_union_raw = cv2.morphologyEx(mov_union_raw, cv2.MORPH_CLOSE, k15)
    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(mov_union_raw)
    if num_lbl <= 1:
        raise RuntimeError("No finger motion detected across poses for global coarse initialization.")

    areas = stats[1:, cv2.CC_STAT_AREA]
    main_lbl = 1 + int(np.argmax(areas))
    main_cx, main_cy = centroids[main_lbl]
    mov_union = np.zeros_like(mov_union_raw)
    for lbl in range(1, num_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] >= max(200, 0.03 * areas.max()):
            cx_l, cy_l = centroids[lbl]
            if math.hypot(cx_l - main_cx, cy_l - main_cy) < 0.45 * max(w, h):
                mov_union[labels == lbl] = 1

    ys_u, xs_u = np.where(mov_union > 0)
    u_ctr, v_ctr = float(xs_u.mean()), float(ys_u.mean())
    span_diag = math.hypot(float(xs_u.max() - xs_u.min()), float(ys_u.max() - ys_u.min()))

    # Downsampled 1/4-res motion distance transforms & per-pose moving centroids
    w4, h4 = max(16, w // 4), max(16, h // 4)
    scale4 = w4 / float(w)
    mov_u4 = cv2.resize(mov_union, (w4, h4), interpolation=cv2.INTER_NEAREST)
    dt_union4 = cv2.distanceTransform(1 - mov_u4, cv2.DIST_L2, 5)
    dt_pose4: list[np.ndarray] = []
    fg_ctr_pose: list[tuple[float, float] | None] = []
    fg_pose_half: list[np.ndarray] = []
    h2, w2 = max(32, h // 2), max(32, w // 2)
    for k in range(n_poses):
        diff_k = np.abs(work_grays[k].astype(np.float32) - img_med)
        fg_k = ((diff_k > 16.0) & (mov_union > 0)).astype(np.uint8)
        fg_k = cv2.morphologyEx(fg_k, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg_k4 = cv2.resize(fg_k, (w4, h4), interpolation=cv2.INTER_NEAREST)
        fg_pose_half.append(cv2.resize(fg_k, (w2, h2), interpolation=cv2.INTER_NEAREST) > 0)
        if int(fg_k4.sum()) > 40:
            dt_pose4.append(cv2.distanceTransform(1 - fg_k4, cv2.DIST_L2, 5))
            ys_k, xs_k = np.where(fg_k > 0)
            fg_ctr_pose.append((float(xs_k.mean()), float(ys_k.mean())))
        else:
            dt_pose4.append(dt_union4)
            fg_ctr_pose.append(None)

    # Precompute 3D moving finger body points across all poses in MuJoCo
    m, d, qpos_adrs, _ = hand_spec.compile_mujoco()
    sem = hand_spec.classify_geoms(m)
    fing_body_ids = sorted({
        int(m.geom_bodyid[i])
        for i in range(m.ngeom)
        if sem["geom_label"][i] >= 10
    })

    pts_per_pose: list[np.ndarray] = []
    for k in range(n_poses):
        d.qpos[qpos_adrs] = q_list[k]
        mujoco.mj_forward(m, d)
        pts = []
        for bid in fing_body_ids:
            p_cur = d.xpos[bid].copy()
            p_par = d.xpos[int(m.body_parentid[bid])].copy()
            pts.append(p_cur)
            pts.append(0.5 * (p_cur + p_par))
        pts_per_pose.append(np.asarray(pts, dtype=np.float64))

    pts_stack = np.stack(pts_per_pose, axis=0)  # (K, M, 3)
    pts_med = np.median(pts_stack, axis=0)
    moved_mask = np.linalg.norm(pts_stack - pts_med[None, :, :], axis=-1) > 0.012
    fing_ctr_b = pts_stack[moved_mask].mean(axis=0) if moved_mask.any() else hand_spec.palm_pivot_base_m.copy()
    span_3d = float(np.linalg.norm(pts_stack[moved_mask].max(axis=0) - pts_stack[moved_mask].min(axis=0))) if moved_mask.any() else 0.18
    if metric_fg_depths:
        est_dist = float(np.clip(np.median(metric_fg_depths), 0.10, 0.90))
        dists = [est_dist * s for s in (0.86, 1.00, 1.15)]
    else:
        est_dist = float(np.clip(f_ideal * max(span_3d, 0.12) / max(span_diag, 80.0), 0.14, 0.90))
        dists = [est_dist * s for s in (0.78, 0.96, 1.16, 1.38)]

    ray_ctr = np.array([(u_ctr - cx) / fx, (v_ctr - cy) / fy, 1.0], dtype=np.float64)
    ray_ctr /= np.linalg.norm(ray_ctr)

    elevs_deg = [-18.0, 12.0, 38.0, 62.0, 84.0]
    azims_deg = list(range(0, 360, 30))
    rolls_deg = list(range(0, 360, 30))

    scored: list[tuple[float, SE3Transform]] = []
    for dist in dists:
        for elev_d in elevs_deg:
            el = math.radians(elev_d)
            for az_d in azims_deg:
                az = math.radians(az_d)
                cam_dir = np.array([math.sin(el), math.cos(el) * math.cos(az), math.cos(el) * math.sin(az)])
                eye = fing_ctr_b + dist * cam_dir
                up_b = np.array([0.0, 0.0, 1.0]) if abs(cam_dir[2]) < 0.92 else np.array([0.0, 1.0, 0.0])
                T_base = look_at_T_cb(eye, fing_ctr_b, up_b)
                for roll_d in rolls_deg:
                    rl = math.radians(roll_d)
                    cr, sr = math.cos(rl), math.sin(rl)
                    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    R_cb = Rz @ T_base.R
                    t_cb = ray_ctr * dist - R_cb @ fing_ctr_b

                    Pc = np.einsum("ij,kmj->kmi", R_cb, pts_stack) + t_cb[None, None, :]
                    z = Pc[:, :, 2]
                    if z.min() < 0.06:
                        continue
                    u = fx * (Pc[:, :, 0] / z) + cx
                    v = fy * (Pc[:, :, 1] / z) + cy
                    u4 = np.rint(u * scale4).astype(np.int32)
                    v4 = np.rint(v * scale4).astype(np.int32)
                    inb = (u4 >= 0) & (u4 < w4) & (v4 >= 0) & (v4 < h4)
                    if float(inb.mean()) < 0.80:
                        continue

                    cost = 0.0
                    ctr_err = 0.0
                    n_ctr = 0
                    dep_err_m = 0.0
                    n_dep = 0
                    for k in range(n_poses):
                        mk = moved_mask[k] & inb[k]
                        if mk.any():
                            cost += float(np.minimum(dt_pose4[k][v4[k, mk], u4[k, mk]], 25.0).mean())
                            if fg_ctr_pose[k] is not None:
                                du = float(u[k, mk].mean()) - fg_ctr_pose[k][0]
                                dv = float(v[k, mk].mean()) - fg_ctr_pose[k][1]
                                # Normalize by span_diag so left-right mirror flips are penalized identically at any resolution
                                ctr_err += math.hypot(du, dv) / max(span_diag, 20.0)
                                n_ctr += 1
                        else:
                            cost += 10.0
                        dq_k = dep_qtr_list[k]
                        if dq_k is not None and inb[k].any():
                            d_obs_k = dq_k[v4[k, inb[k]], u4[k, inb[k]]]
                            ok_zk = np.isfinite(d_obs_k) & (d_obs_k > 0.06) & (d_obs_k < float(max_fg_depth_m))
                            hit_ratio = float(ok_zk.mean())
                            if ok_zk.any():
                                dep_err_m += float(np.minimum(np.abs(z[k, inb[k]][ok_zk] - d_obs_k[ok_zk]), 0.12).mean()) + 0.08 * (1.0 - hit_ratio)
                            else:
                                dep_err_m += 0.12
                            n_dep += 1
                    cost_union = float(np.minimum(dt_union4[v4[inb], u4[inb]], 25.0).mean())
                    proj_span = math.hypot(
                        float(u[moved_mask].max() - u[moved_mask].min()),
                        float(v[moved_mask].max() - v[moved_mask].min()),
                    ) if moved_mask.any() else span_diag
                    size_pen = 14.0 * abs(proj_span - span_diag) / max(span_diag, 1.0)
                    ctr_pen = 18.0 * (ctr_err / max(n_ctr, 1))
                    dep_pen = 140.0 * (dep_err_m / max(n_dep, 1)) if n_dep > 0 else 0.0
                    scored.append(((cost / n_poses) + 0.6 * cost_union + size_pen + ctr_pen + dep_pen, SE3Transform(R_cb, t_cb)))

    if not scored:
        raise RuntimeError("Global coarse motion search failed to find any in-FOV camera hypothesis.")

    scored.sort(key=lambda item: item[0])
    seeds: list[SE3Transform] = []
    for _, T_cand in scored:
        if all(T_cand.delta_to(T_prev)[1] >= 18.0 for T_prev in seeds):
            seeds.append(T_cand)
            if len(seeds) >= max(top_k, 24):
                break

    # Refine top seeds at half-res with MuJoCo silhouette Chamfer + motion-IoU distance
    intr_half = CameraIntrinsics(
        width=w2, height=h2, fx=fx * 0.5, fy=fy * 0.5, cx=(w2 - 1) / 2.0, cy=(h2 - 1) / 2.0
    )
    mov_union_half = cv2.resize(mov_union, (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
    mov_union_area = max(1, int(mov_union_half.sum()))
    k3 = np.ones((3, 3), np.uint8)
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    dt_all_half, dt_mov_half = [], []
    for u_img in work_grays:
        blur = cv2.GaussianBlur(u_img, (3, 3), 0.8)
        edges = cv2.Canny(blur, 40, 110)
        dt_all = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
        fg = cv2.dilate((np.abs(u_img.astype(np.float32) - img_med) > 14.0).astype(np.uint8), k11) > 0
        edges_mov = np.where(fg, edges, 0).astype(np.uint8)
        dt_mov = cv2.distanceTransform(255 - edges_mov, cv2.DIST_L2, 5) if int((edges_mov > 0).sum()) > 300 else dt_all
        dt_all_half.append(cv2.resize(dt_all, (w2, h2), interpolation=cv2.INTER_AREA) * 0.5)
        dt_mov_half.append(cv2.resize(dt_mov, (w2, h2), interpolation=cv2.INTER_AREA) * 0.5)

    best_T_cb = seeds[0]
    best_loss = 1e9
    if n_poses <= 6:
        use_poses = list(range(n_poses))
    else:
        use_poses = np.unique(np.linspace(0, n_poses - 1, 6, dtype=int)).tolist()
    with MuJoCoContourEngine(hand_spec, intr_half) as eng:
        fing_mask_gids = np.where(eng.geom_label >= 10)[0].astype(np.int32)
        palm_matte_gids = np.where(eng.geom_label == 1)[0].astype(np.int32)

        def eval_half(R_c: np.ndarray, t_c: np.ndarray) -> float:
            eng.set_camera_from_T_cb(R_c, t_c)
            tot = 0.0
            rend_union = np.zeros((h2, w2), dtype=bool)
            for k in use_poses:
                seg, dep_cad = eng.render_seg_depth(q_list[k])
                mf = np.isin(seg, fing_mask_gids)
                if int(mf.sum()) < 120:
                    return 1e6
                rend_union |= mf
                mf_u8 = mf.astype(np.uint8)
                bdy_f = (mf_u8 - cv2.erode(mf_u8, k3)) > 0
                d_all = np.minimum(dt_all_half[k][bdy_f], 14.0)
                d_mov = np.minimum(dt_mov_half[k][bdy_f], 14.0)
                tot += float(0.45 * d_all.mean() + 0.55 * d_mov.mean())
                dh_k = dep_half_list[k]
                if dh_k is not None:
                    obs_fg_k = np.isfinite(dh_k) & (dh_k > 0.06) & (dh_k < float(max_fg_depth_m))
                    rend_fg_k = (seg >= 0) & (eng.geom_label[np.maximum(seg, 0)] > 0)
                    inter_k = int((rend_fg_k & obs_fg_k).sum())
                    union_k = max(1, int((rend_fg_k | obs_fg_k).sum()))
                    tot += 14.0 * (1.0 - inter_k / float(union_k))
                    ok_d = rend_fg_k & obs_fg_k
                    if int(ok_d.sum()) > 60:
                        tot += 160.0 * float(np.minimum(np.abs(dep_cad[ok_d] - dh_k[ok_d]), 0.10).mean())
                    else:
                        tot += 18.0
                if k == 0 and palm_matte_gids.size:
                    mr = np.isin(seg, palm_matte_gids).astype(np.uint8)
                    bdy_r = (mr - cv2.erode(mr, k3)) > 0
                    if bdy_r.any():
                        tot += 1.6 * float(np.minimum(dt_all_half[0][bdy_r], 12.0).mean())
            # Bidirectional motion-region IoU prevents shrinking the hand into a clutter patch
            inter = int((rend_union & mov_union_half).sum())
            union = int((rend_union | mov_union_half).sum())
            iou = inter / float(max(union, 1))
            recall = inter / float(mov_union_area)
            return (tot / len(use_poses)) + 6.0 * (1.0 - iou) + 4.0 * (1.0 - recall)

        # Screen top-10 diverse seeds with full silhouette + motion-IoU before simplex refinement
        seed_losses = [(eval_half(T_s.R, T_s.t), T_s) for T_s in seeds]
        seed_losses.sort(key=lambda item: item[0])

        for _, T_seed in seed_losses[:max(3, min(top_k, 4))]:
            Rc, tc = T_seed.R.copy(), T_seed.t.copy()
            for scale in (1.2, 0.45):
                steps = np.array([0.012, 0.012, 0.025, 0.10, 0.10, 0.10]) * scale
                x_opt, loss = nelder_mead(
                    lambda x: eval_half(*perturb_T_cb_around_pivot(Rc, tc, x, hand_spec.palm_pivot_base_m)),
                    np.zeros(6), steps, max_iter=150, tol=1e-4,
                )
                Rc, tc = perturb_T_cb_around_pivot(Rc, tc, x_opt, hand_spec.palm_pivot_base_m)
            if loss < best_loss:
                best_loss = loss
                best_T_cb = SE3Transform(Rc, tc)

    if verbose:
        print(
            f"[coarse-init] global motion init finished in {time.perf_counter() - t0:.2f}s "
            f"(half-res loss={best_loss:.3f})",
            flush=True,
        )
    return best_T_cb.inverse()


def coarse_global_init_static_palm(
    hand_spec: HandModelSpec,
    gray_ideal: np.ndarray,
    q_cad_rad: np.ndarray,
    intrinsics_ideal: CameraIntrinsics,
    *,
    depth_m: np.ndarray | None = None,
    max_fg_depth_m: float = 0.48,
    seed_xy: tuple[int, int] | None = None,
    verbose: bool = True,
) -> SE3Transform:
    """Single-frame passive global 6-DoF initialization from metric depth or foreground silhouette + Chamfer."""
    t0 = time.perf_counter()
    h, w = gray_ideal.shape[:2]
    fx, fy, cx, cy = intrinsics_ideal.fx, intrinsics_ideal.fy, intrinsics_ideal.cx, intrinsics_ideal.cy
    f_ideal = 0.5 * (fx + fy)

    fg_mask: np.ndarray | None = None
    est_dist: float | None = None
    if depth_m is not None:
        valid_d = np.isfinite(depth_m) & (depth_m > 0.06) & (depth_m < float(max_fg_depth_m))
        if int(valid_d.sum()) > 800:
            fg_mask = cv2.morphologyEx(
                valid_d.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            ) > 0
            if int(fg_mask.sum()) > 600:
                est_dist = float(np.median(depth_m[fg_mask]))

    if fg_mask is None or int(fg_mask.sum()) <= 600:
        blur = cv2.bilateralFilter(gray_ideal, 7, 25, 25)
        sx, sy = seed_xy if seed_xy is not None else (w // 2, h // 2)
        bg_med = float(np.median(np.concatenate([blur[0, :], blur[-1, :], blur[:, 0], blur[:, -1]])))
        fg_raw = (np.abs(blur.astype(np.float32) - bg_med) > 14.0).astype(np.uint8)
        fg_raw = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg_raw = cv2.morphologyEx(fg_raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(fg_raw)
        if n_lbl > 1:
            chosen = int(lbls[min(max(sy, 0), h - 1), min(max(sx, 0), w - 1)])
            if chosen == 0:
                chosen = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            fg_mask = lbls == chosen
        else:
            fg_mask = fg_raw > 0

    ys, xs = np.where(fg_mask)
    if ys.size < 100:
        raise RuntimeError("Single-frame static coarse init could not isolate foreground hand mask.")
    u_ctr, v_ctr = float(xs.mean()), float(ys.mean())
    span_diag = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
    if est_dist is None:
        est_dist = float(np.clip(f_ideal * 0.19 / max(span_diag, 60.0), 0.14, 0.85))

    ray_ctr = np.array([(u_ctr - cx) / fx, (v_ctr - cy) / fy, 1.0], dtype=np.float64)
    ray_ctr /= np.linalg.norm(ray_ctr)
    piv = hand_spec.palm_pivot_base_m.copy()

    w2, h2 = max(32, w // 2), max(32, h // 2)
    intr_half = CameraIntrinsics(width=w2, height=h2, fx=fx * 0.5, fy=fy * 0.5, cx=(w2 - 1) / 2.0, cy=(h2 - 1) / 2.0)
    fg_half = cv2.resize(fg_mask.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
    edges_full = cv2.Canny(cv2.GaussianBlur(gray_ideal, (3, 3), 0.8), 35, 105)
    dt_half = cv2.resize(cv2.distanceTransform(255 - edges_full, cv2.DIST_L2, 5), (w2, h2), interpolation=cv2.INTER_AREA) * 0.5
    dep_half = (
        cv2.resize(depth_m, (w2, h2), interpolation=cv2.INTER_NEAREST)
        if depth_m is not None
        else None
    )

    m, d, qpos_adrs, _ = hand_spec.compile_mujoco()
    d.qpos[qpos_adrs] = q_cad_rad
    mujoco.mj_forward(m, d)
    body_pts = np.asarray([d.xpos[b].copy() for b in range(1, m.nbody)], dtype=np.float64)
    dt_fg4 = cv2.distanceTransform(
        1 - cv2.resize(fg_mask.astype(np.uint8), (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_NEAREST),
        cv2.DIST_L2,
        5,
    )
    w4, h4 = dt_fg4.shape[1], dt_fg4.shape[0]
    scale4 = w4 / float(w)
    dep_qtr = cv2.resize(depth_m, (w4, h4), interpolation=cv2.INTER_NEAREST) if depth_m is not None else None

    scored: list[tuple[float, SE3Transform]] = []
    for dist in (est_dist * 0.88, est_dist, est_dist * 1.14):
        for elev_d in (-18.0, 12.0, 40.0, 64.0, 84.0):
            el = math.radians(elev_d)
            for az_d in range(0, 360, 30):
                az = math.radians(az_d)
                cam_dir = np.array([math.sin(el), math.cos(el) * math.cos(az), math.cos(el) * math.sin(az)])
                eye = piv + dist * cam_dir
                up_b = np.array([0.0, 0.0, 1.0]) if abs(cam_dir[2]) < 0.92 else np.array([0.0, 1.0, 0.0])
                T_base = look_at_T_cb(eye, piv, up_b)
                for roll_d in range(0, 360, 30):
                    rl = math.radians(roll_d)
                    cr, sr = math.cos(rl), math.sin(rl)
                    Rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    R_cb = Rz @ T_base.R
                    t_cb = ray_ctr * dist - R_cb @ piv
                    Pc = body_pts @ R_cb.T + t_cb[None, :]
                    if Pc[:, 2].min() < 0.05:
                        continue
                    u_p = fx * Pc[:, 0] / Pc[:, 2] + cx
                    v_p = fy * Pc[:, 1] / Pc[:, 2] + cy
                    u4 = np.rint(u_p * scale4).astype(np.int32)
                    v4 = np.rint(v_p * scale4).astype(np.int32)
                    inb = (u4 >= 0) & (u4 < w4) & (v4 >= 0) & (v4 < h4)
                    if float(inb.mean()) < 0.75:
                        continue
                    c_dt = float(np.minimum(dt_fg4[v4[inb], u4[inb]], 25.0).mean())
                    proj_diag = math.hypot(float(u_p.max() - u_p.min()), float(v_p.max() - v_p.min()))
                    sz_pen = 10.0 * abs(proj_diag - span_diag) / max(span_diag, 20.0)
                    d_pen = 0.0
                    if dep_qtr is not None:
                        d_obs = dep_qtr[v4[inb], u4[inb]]
                        ok_z = np.isfinite(d_obs) & (d_obs > 0.06) & (d_obs < float(max_fg_depth_m))
                        hit_r = float(ok_z.mean())
                        if ok_z.any():
                            d_pen = 180.0 * float(np.minimum(np.abs(Pc[inb, 2][ok_z] - d_obs[ok_z]), 0.12).mean()) + 12.0 * (1.0 - hit_r)
                        else:
                            d_pen = 25.0
                    scored.append((c_dt + sz_pen + d_pen, SE3Transform(R_cb, t_cb)))

    if not scored:
        raise RuntimeError("Single-frame static coarse search found no in-FOV hypothesis.")
    scored.sort(key=lambda it: it[0])
    seeds: list[SE3Transform] = []
    for _, T_c in scored:
        if all(T_c.delta_to(Tp)[1] >= 18.0 for Tp in seeds):
            seeds.append(T_c)
            if len(seeds) >= 24:
                break

    k3 = np.ones((3, 3), np.uint8)
    best_T_cb = seeds[0]
    best_loss = 1e9
    with MuJoCoContourEngine(hand_spec, intr_half) as eng:
        def eval_static(R_c: np.ndarray, t_c: np.ndarray) -> float:
            eng.set_camera_from_T_cb(R_c, t_c)
            seg, dep = eng.render_seg_depth(q_cad_rad)
            mh = (seg >= 0) & (seg < eng.m.ngeom)
            lbl = np.where(mh, eng.geom_label[np.maximum(seg, 0)], -1)
            fg_r = lbl > 0
            if int(fg_r.sum()) < 200:
                return 1e6
            bdy = (fg_r.astype(np.uint8) - cv2.erode(fg_r.astype(np.uint8), k3)) > 0
            chamfer = float(np.minimum(dt_half[bdy], 14.0).mean())
            inter = int((fg_r & fg_half).sum())
            union = max(1, int((fg_r | fg_half).sum()))
            iou_loss = 14.0 * (1.0 - inter / float(union))
            dep_loss = 0.0
            if dep_half is not None:
                ok_d = fg_r & np.isfinite(dep_half) & (dep_half > 0.06) & (dep_half < max_fg_depth_m)
                if int(ok_d.sum()) > 80:
                    dep_loss = 180.0 * float(np.minimum(np.abs(dep[ok_d] - dep_half[ok_d]), 0.10).mean())
                else:
                    dep_loss = 20.0
            return chamfer + iou_loss + dep_loss

        seed_losses = sorted([(eval_static(Ts.R, Ts.t), Ts) for Ts in seeds], key=lambda x: x[0])
        for _, Ts in seed_losses[:3]:
            Rc, tc = Ts.R.copy(), Ts.t.copy()
            for sc in (1.1, 0.4):
                steps = np.array([0.012, 0.012, 0.022, 0.10, 0.10, 0.10]) * sc
                x_opt, loss = nelder_mead(
                    lambda x: eval_static(*perturb_T_cb_around_pivot(Rc, tc, x, piv)),
                    np.zeros(6), steps, max_iter=120, tol=1e-4,
                )
                Rc, tc = perturb_T_cb_around_pivot(Rc, tc, x_opt, piv)
            if loss < best_loss:
                best_loss = loss
                best_T_cb = SE3Transform(Rc, tc)

    if verbose:
        print(
            f"[coarse-init] single-frame static init finished in {time.perf_counter() - t0:.2f}s (loss={best_loss:.3f})",
            flush=True,
        )
    return best_T_cb.inverse()
