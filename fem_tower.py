import csv
import re
from collections import deque
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def parse_step_wireframe(step_path, tol=0.2):
    text = Path(step_path).read_text(encoding="utf-8", errors="ignore")

    num_re = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
    pt_pattern = re.compile(
        rf"#(\d+)\s*=\s*CARTESIAN_POINT\s*\(\s*'[^']*'\s*,\s*\(\s*"
        rf"({num_re})\s*,\s*({num_re})\s*,\s*({num_re})\s*\)\s*\)\s*;"
    )
    raw_pts = {
        int(m.group(1)): np.array([float(m.group(2)), float(m.group(3)), float(m.group(4))])
        for m in pt_pattern.finditer(text)
    }

    trim_pattern = re.compile(
        r"#\d+\s*=\s*TRIMMED_CURVE\s*\(\s*'[^']*'\s*,\s*#\d+\s*,\s*"
        r"\(\s*#(\d+)\s*,\s*PARAMETER_VALUE\s*\([^)]*\)\s*\)\s*,\s*"
        r"\(\s*#(\d+)\s*,\s*PARAMETER_VALUE\s*\([^)]*\)\s*\)"
    )

    nodes, node_map, raw_elements, edge_set = [], {}, [], set()

    def get_node_id(coord):
        key = tuple(np.round(coord / tol).astype(int))
        if key not in node_map:
            node_map[key] = len(nodes)
            nodes.append(coord)
        return node_map[key]

    for m in trim_pattern.finditer(text):
        p1_id, p2_id = int(m.group(1)), int(m.group(2))
        if p1_id in raw_pts and p2_id in raw_pts:
            u = get_node_id(raw_pts[p1_id])
            v = get_node_id(raw_pts[p2_id])
            if u != v:
                edge = (min(u, v), max(u, v))
                if edge not in edge_set:
                    edge_set.add(edge)
                    raw_elements.append(edge)

    nodes = np.array(nodes, dtype=float)

    # Tự động chia đôi thanh tại các nút giao chữ T
    split_elements, split_set = [], set()
    for u, v in raw_elements:
        p1, p2 = nodes[u], nodes[v]
        vec = p2 - p1
        L = np.linalg.norm(vec)
        if L < tol:
            continue
        dir_u = vec / L
        rel = nodes - p1
        proj = rel @ dir_u
        cand = np.where((proj > tol) & (proj < L - tol))[0]
        splits = []
        for idx in cand:
            if np.linalg.norm(rel[idx] - proj[idx] * dir_u) < tol:
                splits.append((proj[idx], idx))
        splits.sort(key=lambda x: x[0])
        chain = [u] + [idx for _, idx in splits] + [v]
        for a, b in zip(chain[:-1], chain[1:]):
            if a != b:
                e = (min(a, b), max(a, b))
                if e not in split_set:
                    split_set.add(e)
                    split_elements.append(e)

    # Giữ lại hệ kết cấu liên thông gắn với chân đế Z_min
    z_min = np.min(nodes[:, 2])
    base_nodes = [i for i, p in enumerate(nodes) if abs(p[2] - z_min) <= 0.5]
    adj = [[] for _ in range(len(nodes))]
    for u, v in split_elements:
        adj[u].append(v)
        adj[v].append(u)

    visited = set(base_nodes)
    q = deque(base_nodes)
    while q:
        curr = q.popleft()
        for nxt in adj[curr]:
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)

    old_to_new = {old: new for new, old in enumerate(sorted(visited))}
    clean_nodes = nodes[sorted(visited)]
    clean_elements = [(old_to_new[u], old_to_new[v]) for u, v in split_elements if u in visited and v in visited]
    return clean_nodes, clean_elements


def beam3d_matrices(p1, p2, E, G, A, Iy, Iz, J):
    vec = p2 - p1
    L = np.linalg.norm(vec)
    cx, cy, cz = vec / L

    k = np.zeros((12, 12))
    k[0, 0] = k[6, 6] = E * A / L
    k[0, 6] = k[6, 0] = -E * A / L

    k[3, 3] = k[9, 9] = G * J / L
    k[3, 9] = k[9, 3] = -G * J / L

    ez = E * Iz / (L ** 3)
    k[1, 1] = k[7, 7] = 12 * ez
    k[1, 7] = k[7, 1] = -12 * ez
    k[1, 5] = k[5, 1] = k[1, 11] = k[11, 1] = 6 * L * ez
    k[7, 5] = k[5, 7] = k[7, 11] = k[11, 7] = -6 * L * ez
    k[5, 5] = k[11, 11] = 4 * (L ** 2) * ez
    k[5, 11] = k[11, 5] = 2 * (L ** 2) * ez

    ey = E * Iy / (L ** 3)
    k[2, 2] = k[8, 8] = 12 * ey
    k[2, 8] = k[8, 2] = -12 * ey
    k[2, 4] = k[4, 2] = k[2, 10] = k[10, 2] = -6 * L * ey
    k[8, 4] = k[4, 8] = k[8, 10] = k[10, 8] = 6 * L * ey
    k[4, 4] = k[10, 10] = 4 * (L ** 2) * ey
    k[4, 10] = k[10, 4] = 2 * (L ** 2) * ey

    x_loc = np.array([cx, cy, cz])
    ref = np.array([0.0, 0.0, 1.0]) if abs(cz) < 0.9 else np.array([1.0, 0.0, 0.0])
    y_loc = np.cross(ref, x_loc)
    y_loc /= np.linalg.norm(y_loc)
    z_loc = np.cross(x_loc, y_loc)
    R = np.vstack([x_loc, y_loc, z_loc])

    T = np.zeros((12, 12))
    for i in range(4):
        T[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = R

    return T.T @ k @ T, k, T, L


def solve_3d_frame(
    nodes,
    elements,
    E=210000.0,
    nu=0.3,
    sigma_yield=235.0,
    D_out=20.0,
    t_wall=2.0,
    rho=7.85e-6,
    tip_fx=1000.0,
):
    G = E / (2.0 * (1.0 + nu))
    R_o = D_out / 2.0
    R_i = R_o - t_wall
    A = np.pi * (R_o ** 2 - R_i ** 2)
    I = (np.pi / 4.0) * (R_o ** 4 - R_i ** 4)
    J = 2.0 * I

    ndof = 6 * len(nodes)
    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)
    total_mass = 0.0
    elem_data = []

    for u, v in elements:
        K_glob, k_loc, T, L = beam3d_matrices(nodes[u], nodes[v], E, G, A, I, I, J)
        elem_data.append((u, v, k_loc, T, L))

        mass = rho * A * L
        total_mass += mass
        w = mass * 9.81
        F[6 * u + 2] -= 0.5 * w
        F[6 * v + 2] -= 0.5 * w

        dofs = np.r_[6 * u : 6 * u + 6, 6 * v : 6 * v + 6]
        K[np.ix_(dofs, dofs)] += K_glob

    top_node = int(np.argmax(nodes[:, 2]))
    F[6 * top_node + 0] += tip_fx

    z_min = np.min(nodes[:, 2])
    base_node_ids = [i for i, p in enumerate(nodes) if abs(p[2] - z_min) <= 0.5]
    fixed_dofs = [6 * i + d for i in base_node_ids for d in range(6)]
    free_dofs = np.setdiff1d(np.arange(ndof), fixed_dofs)

    U = np.zeros(ndof)
    U[free_dofs] = np.linalg.solve(K[np.ix_(free_dofs, free_dofs)], F[free_dofs])

    # Tính phản lực liên kết tại các nút chân đế: R = K*U - F_ngoại_lực
    R_all = (K @ U - F).reshape(-1, 6)
    base_reactions = {i: R_all[i] for i in base_node_ids}

    elem_results = []
    for idx, (u, v, k_loc, T, L) in enumerate(elem_data):
        dofs = np.r_[6 * u : 6 * u + 6, 6 * v : 6 * v + 6]
        f_loc = k_loc @ (T @ U[dofs])

        N_axial = f_loc[6]  # (+) Kéo, (-) Nén (N)
        Vy_max = max(abs(f_loc[1]), abs(f_loc[7]))
        Vz_max = max(abs(f_loc[2]), abs(f_loc[8]))
        T_torsion = abs(f_loc[9])
        M_max = max(np.hypot(f_loc[4], f_loc[5]), np.hypot(f_loc[10], f_loc[11]))

        sig_axial = N_axial / A
        sig_bending = (M_max * R_o) / I
        sig_combined = abs(sig_axial) + sig_bending
        safety_factor = (sigma_yield / sig_combined) if sig_combined > 1e-9 else 999.9

        elem_results.append({
            "elem_id": idx + 1,
            "node_u": u + 1,
            "node_v": v + 1,
            "L_mm": L,
            "N_N": N_axial,
            "Vy_N": Vy_max,
            "Vz_N": Vz_max,
            "T_Nmm": T_torsion,
            "M_max_Nmm": M_max,
            "sig_axial_MPa": sig_axial,
            "sig_bending_MPa": sig_bending,
            "sig_combined_MPa": sig_combined,
            "safety_factor": safety_factor,
        })

    U_reshaped = U.reshape(-1, 6)
    params = {
        "E_MPa": E,
        "nu": nu,
        "sigma_yield_MPa": sigma_yield,
        "D_out_mm": D_out,
        "t_wall_mm": t_wall,
        "Area_mm2": A,
        "Inertia_mm4": I,
        "rho_kg_mm3": rho,
        "tip_fx_N": tip_fx,
        "top_node_id": top_node + 1,
        "total_mass_kg": total_mass,
    }
    return U_reshaped, elem_results, base_reactions, params


def export_calculation_files(output_dir, step_name, nodes, U_reshaped, elem_results, base_reactions, params):
    output_dir = Path(output_dir)
    disp_xyz = U_reshaped[:, :3]
    rot_xyz = U_reshaped[:, 3:6]
    deformed_nodes = nodes + disp_xyz
    disp_mag = np.linalg.norm(disp_xyz, axis=1)

    # 1. Xuất bảng tọa độ và chuyển vị từng nút (.csv)
    nodes_csv = output_dir / "FEM_Nodes_Deformed.csv"
    with nodes_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Node_ID",
            "X0_mm", "Y0_mm", "Z0_mm",
            "Ux_mm", "Uy_mm", "Uz_mm", "U_total_mm",
            "Rx_rad", "Ry_rad", "Rz_rad",
            "X_deformed_mm", "Y_deformed_mm", "Z_deformed_mm",
        ])
        for i in range(len(nodes)):
            writer.writerow([
                i + 1,
                f"{nodes[i, 0]:.4f}", f"{nodes[i, 1]:.4f}", f"{nodes[i, 2]:.4f}",
                f"{disp_xyz[i, 0]:.6f}", f"{disp_xyz[i, 1]:.6f}", f"{disp_xyz[i, 2]:.6f}", f"{disp_mag[i]:.6f}",
                f"{rot_xyz[i, 0]:.6e}", f"{rot_xyz[i, 1]:.6e}", f"{rot_xyz[i, 2]:.6e}",
                f"{deformed_nodes[i, 0]:.4f}", f"{deformed_nodes[i, 1]:.4f}", f"{deformed_nodes[i, 2]:.4f}",
            ])

    # 2. Xuất bảng nội lực và ứng suất từng phần tử (.csv)
    elems_csv = output_dir / "FEM_Elements_Results.csv"
    with elems_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Elem_ID", "Node_Start", "Node_End", "Length_mm",
            "Axial_N_N", "Shear_Vy_N", "Shear_Vz_N",
            "Torsion_T_Nmm", "Bending_Mmax_Nmm",
            "Stress_Axial_MPa", "Stress_Bending_MPa", "Stress_Combined_MPa",
            "Safety_Factor",
        ])
        for r in elem_results:
            writer.writerow([
                r["elem_id"], r["node_u"], r["node_v"], f"{r['L_mm']:.3f}",
                f"{r['N_N']:.3f}", f"{r['Vy_N']:.3f}", f"{r['Vz_N']:.3f}",
                f"{r['T_Nmm']:.3f}", f"{r['M_max_Nmm']:.3f}",
                f"{r['sig_axial_MPa']:.4f}", f"{r['sig_bending_MPa']:.4f}", f"{r['sig_combined_MPa']:.4f}",
                f"{r['safety_factor']:.2f}",
            ])

    # 3. Xuất báo cáo kỹ thuật tổng hợp (.txt)
    report_txt = output_dir / "FEM_Calculation_Report.txt"
    max_disp_idx = int(np.argmax(disp_mag))
    max_sig_elem = max(elem_results, key=lambda x: x["sig_combined_MPa"])
    max_tens_elem = max(elem_results, key=lambda x: x["sig_axial_MPa"])
    min_comp_elem = min(elem_results, key=lambda x: x["sig_axial_MPa"])

    sum_R = np.sum(list(base_reactions.values()), axis=0)
    status = "ĐẠT ĐIỀU KIỆN BỀN" if max_sig_elem["sig_combined_MPa"] < params["sigma_yield_MPa"] else "VƯỢT GIỚI HẠN CHẢY"

    lines = [
        "==========================================================================",
        "           BÁO CÁO KẾT QUẢ PHÂN TÍCH PHẦN TỬ HỮU HẠN (3D SPACE FRAME)       ",
        "==========================================================================",
        f"Thời gian xuất báo cáo : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"File hình học đầu vào  : {step_name}",
        f"Quy mô lưới phần tử    : {len(nodes)} nút | {len(elem_results)} phần tử dầm 3D (6 DOF/nút)",
        "",
        "1. THÔNG SỐ VẬT LIỆU & TIẾT DIỆN MẶT CẮT",
        f"   - Mô-đun đàn hồi (E)        : {params['E_MPa']:.1f} MPa",
        f"   - Hệ số Poisson (nu)        : {params['nu']:.2f}",
        f"   - Giới hạn chảy vật liệu    : {params['sigma_yield_MPa']:.1f} MPa",
        f"   - Tiết diện ống tròn (CHS)  : D = {params['D_out_mm']:.1f} mm, t = {params['t_wall_mm']:.1f} mm",
        f"   - Diện tích mặt cắt (A)     : {params['Area_mm2']:.2f} mm^2",
        f"   - Mô-men quán tính (I)      : {params['Inertia_mm4']:.2f} mm^4",
        f"   - Tổng khối lượng kết cấu   : {params['total_mass_kg']:.2f} kg (Trọng lượng = {params['total_mass_kg']*9.81:.2f} N)",
        "",
        "2. TẢI TRỌNG & ĐIỀU KIỆN BIÊN",
        f"   - Ngàm cứng chân đế (Z_min) : {len(base_reactions)} nút khóa 6 bậc tự do",
        f"   - Lực ngang đặt tại đỉnh    : Fx = {params['tip_fx_N']:.2f} N tại Nút #{params['top_node_id']}",
        "   - Trọng lượng bản thân      : Phân bố đều theo phương -Z (g = 9.81 m/s^2)",
        "",
        "3. TÓM TẮT KẾT QUẢ CHUYỂN VỊ SAU BIẾN DẠNG",
        f"   - Chuyển vị tổng hợp lớn nhất : {disp_mag[max_disp_idx]:.4f} mm (tại Nút #{max_disp_idx + 1})",
        f"   - Thành phần chuyển vị tại nút này: Ux = {disp_xyz[max_disp_idx, 0]:.4f} mm | Uy = {disp_xyz[max_disp_idx, 1]:.4f} mm | Uz = {disp_xyz[max_disp_idx, 2]:.4f} mm",
        f"   - Tọa độ ban đầu (X0, Y0, Z0) : ({nodes[max_disp_idx, 0]:.2f}, {nodes[max_disp_idx, 1]:.2f}, {nodes[max_disp_idx, 2]:.2f}) mm",
        f"   - Tọa độ sau biến dạng (X', Y', Z'): ({deformed_nodes[max_disp_idx, 0]:.2f}, {deformed_nodes[max_disp_idx, 1]:.2f}, {deformed_nodes[max_disp_idx, 2]:.2f}) mm",
        "",
        "4. TÓM TẮT NỘI LỰC & KIỂM TRA BỀN",
        f"   - Ứng suất kéo dọc trục lớn nhất : +{max_tens_elem['sig_axial_MPa']:.2f} MPa (Phần tử #{max_tens_elem['elem_id']}: Nút #{max_tens_elem['node_u']} -> #{max_tens_elem['node_v']})",
        f"   - Ứng suất nén dọc trục lớn nhất : {min_comp_elem['sig_axial_MPa']:.2f} MPa (Phần tử #{min_comp_elem['elem_id']}: Nút #{min_comp_elem['node_u']} -> #{min_comp_elem['node_v']})",
        f"   - Ứng suất tổng hợp cực đại      : {max_sig_elem['sig_combined_MPa']:.2f} MPa (Phần tử #{max_sig_elem['elem_id']}: Nút #{max_sig_elem['node_u']} -> #{max_sig_elem['node_v']})",
        f"   - Hệ số an toàn nhỏ nhất (SF)   : {max_sig_elem['safety_factor']:.2f}",
        f"   - Đánh giá kết cấu               : {status}",
        "",
        "5. TỔNG PHẢN LỰC LIÊN KẾT TẠI CHÂN ĐẾ (KIỂM TRA CÂN BẰNG TĨNH HỌC)",
        f"   - Tổng phản lực ngang Sum(Rx) : {sum_R[0]:+.2f} N",
        f"   - Tổng phản lực ngang Sum(Ry) : {sum_R[1]:+.2f} N",
        f"   - Tổng phản lực đứng  Sum(Rz) : {sum_R[2]:+.2f} N",
        "==========================================================================",
    ]
    report_txt.write_text("\n".join(lines), encoding="utf-8")

    return nodes_csv, elems_csv, report_txt


def visualize_deformation(nodes, elements, disp, save_png_path=None):
    disp_mag = np.linalg.norm(disp, axis=1)
    max_disp = np.max(disp_mag)
    tower_height = np.ptp(nodes[:, 2])

    scale = (0.12 * tower_height / max_disp) if max_disp > 1e-9 else 1.0
    deformed_nodes = nodes + scale * disp
    elem_disp = np.array([0.5 * (disp_mag[u] + disp_mag[v]) for u, v in elements])

    fig = plt.figure(figsize=(14, 7.5))
    fig.canvas.manager.set_window_title("3D FEM Deformation Simulation - Eiffel Tower")

    def setup_3d_axis(ax, title):
        pad = 0.25 * np.ptp(nodes[:, 0])
        ax.set_xlim(np.min(nodes[:, 0]) - pad, np.max(nodes[:, 0]) + pad)
        ax.set_ylim(np.min(nodes[:, 1]) - pad, np.max(nodes[:, 1]) + pad)
        ax.set_zlim(np.min(nodes[:, 2]), np.max(nodes[:, 2]) * 1.03)
        ax.set_box_aspect((
            np.ptp(nodes[:, 0]) + 2 * pad,
            np.ptp(nodes[:, 1]) + 2 * pad,
            np.ptp(nodes[:, 2]) * 1.03,
        ))
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.view_init(elev=18, azim=-55)

    ax1 = fig.add_subplot(121, projection="3d")
    orig_segs = np.array([[nodes[u], nodes[v]] for u, v in elements])
    def_segs = np.array([[deformed_nodes[u], deformed_nodes[v]] for u, v in elements])

    lc_orig1 = Line3DCollection(orig_segs, colors="gray", linewidths=0.6, linestyles="--", alpha=0.35)
    ax1.add_collection3d(lc_orig1)

    lc_def1 = Line3DCollection(def_segs, cmap="jet", linewidths=1.5)
    lc_def1.set_array(elem_disp)
    lc_def1.set_clim(0.0, max_disp)
    ax1.add_collection3d(lc_def1)

    setup_3d_axis(ax1, f"Biến dạng tĩnh (Scale: {scale:.1f}x)\nMax = {max_disp:.3f} mm")
    cbar = fig.colorbar(lc_def1, ax=ax1, shrink=0.65, pad=0.08)
    cbar.set_label("Tổng chuyển vị U (mm)")

    ax2 = fig.add_subplot(122, projection="3d")
    lc_orig2 = Line3DCollection(orig_segs, colors="gray", linewidths=0.6, linestyles="--", alpha=0.3)
    ax2.add_collection3d(lc_orig2)

    lc_anim = Line3DCollection(orig_segs.copy(), cmap="jet", linewidths=1.5)
    lc_anim.set_array(np.zeros_like(elem_disp))
    lc_anim.set_clim(0.0, max_disp)
    ax2.add_collection3d(lc_anim)
    setup_3d_axis(ax2, "Mô phỏng động quá trình chịu tải (0% -> 100%)")

    plt.tight_layout()
    if save_png_path is not None:
        fig.savefig(save_png_path, dpi=200, bbox_inches="tight")
        print(f"Đã xuất ảnh biểu đồ biến dạng: {save_png_path}")

    def update(frame):
        factor = 0.5 * (1.0 - np.cos(2.0 * np.pi * frame / 60.0))
        curr_nodes = nodes + (factor * scale) * disp
        curr_segs = np.array([[curr_nodes[u], curr_nodes[v]] for u, v in elements])
        lc_anim.set_segments(curr_segs)
        lc_anim.set_array(factor * elem_disp)
        ax2.set_title(f"Mô phỏng động (Tải trọng: {factor * 100:.0f}% | Scale: {scale:.1f}x)", fontsize=11, fontweight="bold")
        return (lc_anim,)

    ani = FuncAnimation(fig, update, frames=60, interval=40, blit=False)
    plt.show()
    return ani


if __name__ == "__main__":
    search_paths = [
        Path(__file__).with_name("Eiffel_Tower_CATIA_Ready.step"),
        Path.cwd() / "Eiffel_Tower_CATIA_Ready.step",
        Path.home() / "Eiffel_Tower_CATIA_Ready.step",
        Path.home() / "Desktop" / "FEM_Tower" / "Eiffel_Tower_CATIA_Ready.step",
        Path.home() / "Desktop" / "Eiffel_Tower_CATIA_Ready.step",
        Path.home() / "Downloads" / "Eiffel_Tower_CATIA_Ready.step",
    ]
    step_file = next((p for p in search_paths if p.exists()), None)
    if step_file is None:
        raise FileNotFoundError("Không tìm thấy file Eiffel_Tower_CATIA_Ready.step!")

    nodes, elements = parse_step_wireframe(step_file)
    U_reshaped, elem_results, base_reactions, params = solve_3d_frame(nodes, elements)

    out_dir = Path(__file__).parent
    nodes_csv, elems_csv, report_txt = export_calculation_files(
        out_dir, step_file.name, nodes, U_reshaped, elem_results, base_reactions, params
    )

    disp = U_reshaped[:, :3]
    max_sig = max(r["sig_combined_MPa"] for r in elem_results)

    print(f"Đường dẫn file: {step_file}")
    print(f"Số nút liên thông: {len(nodes)} | Số phần tử khung: {len(elements)}")
    print(f"Tổng khối lượng kết cấu: {params['total_mass_kg']:.2f} kg")
    print(f"Chuyển vị lớn nhất: {np.max(np.linalg.norm(disp, axis=1)):.3f} mm")
    print(f"Ứng suất tổng hợp cực đại: {max_sig:.2f} MPa")
    print("--------------------------------------------------")
    print(f"Đã xuất file tọa độ sau chuyển vị : {nodes_csv}")
    print(f"Đã xuất file nội lực & ứng suất  : {elems_csv}")
    print(f"Đã xuất báo cáo kỹ thuật tổng hợp: {report_txt}")

    out_png = out_dir / "deformation_result.png"
    visualize_deformation(nodes, elements, disp, save_png_path=out_png)
