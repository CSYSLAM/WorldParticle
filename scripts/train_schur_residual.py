import math, os, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wp_vbd.learned_schur_residual import LearnedSchurResidual, FEAT_DIM, MAX_LOG_SCALE

def build_shell_patch(nx=5, ny=5, h=0.02, km=600.0, kb=5e-5, m=1e-3, dt=1/180):
    xs, ys = torch.meshgrid(torch.arange(nx), torch.arange(ny), indexing="ij")
    pts = torch.stack([xs.float()*h, ys.float()*h, torch.zeros_like(xs.float())], -1).reshape(-1, 3)
    N = len(pts)
    edges = []
    for i in range(nx):
        for j in range(ny):
            u = i*ny + j
            if i+1 < nx: edges.append((u, (i+1)*ny+j))
            if j+1 < ny: edges.append((u, i*ny+j+1))
            if i+1 < nx and j+1 < ny: edges.append((u, (i+1)*ny+j+1))
    H = torch.eye(3*N, dtype=torch.float64) * (m / (dt*dt))
    deg = torch.zeros(N)
    for u, v in edges:
        d = (pts[v] - pts[u]).double()
        L = d.norm().item()
        dir_v = d / L
        k_eff = km * (h / L)
        K3 = k_eff * torch.outer(dir_v, dir_v) + (kb / (L*L)) * torch.eye(3, dtype=torch.float64)
        for a, b, s in ((u,u,1),(v,v,1),(u,v,-1),(v,u,-1)):
            H[3*a:3*a+3, 3*b:3*b+3] += s * K3
        deg[u] += 1; deg[v] += 1
    return H, deg, m/(dt*dt)

def build_tet_patch(n=3, h=0.02, E=2e4, m=5e-3, dt=1/180):
    g = torch.meshgrid(torch.arange(n), torch.arange(n), torch.arange(n), indexing="ij")
    pts = torch.stack([c.float()*h for c in g], -1).reshape(-1, 3)
    N = len(pts)
    H = torch.eye(3*N, dtype=torch.float64) * (m / (dt*dt))
    deg = torch.zeros(N)
    k_edge = E * h * 0.5
    for i in range(N):
        for j in range(i+1, N):
            d = (pts[j] - pts[i]).double()
            L = d.norm().item()
            if L <= h * 1.45:
                dv = d / L
                K3 = (k_edge * (h / L)) * (0.7*torch.outer(dv, dv) + 0.3*torch.eye(3, dtype=torch.float64))
                for a, b, s in ((i,i,1),(j,j,1),(i,j,-1),(j,i,-1)):
                    H[3*a:3*a+3, 3*b:3*b+3] += s * K3
                deg[i] += 1; deg[j] += 1
    return H, deg, m/(dt*dt)

def build_joint_chain(n=4, kj=1e4, m=0.1, dt=1/180):
    H = torch.eye(3*n, dtype=torch.float64) * (m / (dt*dt))
    deg = torch.zeros(n)
    K3 = kj * torch.diag(torch.tensor([1.0, 1.0, 0.05], dtype=torch.float64))
    for i in range(n - 1):
        for a, b, s in ((i,i,1),(i+1,i+1,1),(i,i+1,-1),(i+1,i,-1)):
            H[3*a:3*a+3, 3*b:3*b+3] += s * K3
        deg[i] += 1; deg[i+1] += 1
    return H, deg, m/(dt*dt)

def extract_samples(H, deg, m_dt2, flags, n_normals=3):
    H_inv = torch.linalg.inv(H)
    N = len(deg)
    phis, ys, masks = [], [], []
    for i in range(N):
        Hii_inv = torch.linalg.inv(H[3*i:3*i+3, 3*i:3*i+3])
        Sii_inv = H_inv[3*i:3*i+3, 3*i:3*i+3]
        for _ in range(n_normals):
            nv = torch.randn(3, dtype=torch.float64); nv = nv / nv.norm()
            P = torch.eye(3, dtype=torch.float64) - torch.outer(nv, nv)
            Wt_diag = P @ Hii_inv @ P
            Wt_exact = P @ Sii_inv @ P
            ev_d = torch.linalg.eigvalsh(Wt_diag).clamp_min(1e-30)
            ev_e = torch.linalg.eigvalsh(Wt_exact).clamp_min(1e-30)
            lam_max_d, lam_min_d = ev_d[-1], ev_d[-2]
            lam_max_e = ev_e[-1]
            # Bare compliance = 1/m_dt2
            gamma = max(1.0, float((1.0 / m_dt2) / lam_max_d))
            ratio = float(lam_max_d / lam_max_e) # rho_exact / rho_diag in (0, 1]
            w_nn = max(1e-30, float(nv @ Hii_inv @ nv))
            phi = [math.log1p(gamma), math.log(max(1.0, min(1e6, float(lam_max_d/lam_min_d)))),
                   math.log(max(1e-6, min(1e6, w_nn/float(lam_max_d)))), math.log1p(float(deg[i])),
                   flags[0], flags[1], flags[2], math.log1p(max(0.0, gamma - 1.0))]
            phis.append(phi)
            ys.append(math.log(max(0.25, min(4.0, ratio))))
            masks.append(deg[i] > 0)
    return phis, ys, masks

def main():
    torch.manual_seed(42)
    t0 = time.time()
    all_phi, all_y, all_m = [], [], []
    # 1. Shell patches (cloth / flexible bag across 3 decades of stiffness)
    for km in [50.0, 200.0, 600.0, 1200.0, 3000.0, 8000.0]:
        for m in [5e-4, 2e-3]:
            p, y, ms = extract_samples(*build_shell_patch(5, 5, 0.02, km, 5e-5, m), (1., 0., 0.), 2)
            all_phi += p; all_y += y; all_m += ms
    # 2. 3D Tet patches (soft block / ball across 3 decades of stiffness)
    for E in [2e3, 1e4, 5e4, 2e5, 8e5]:
        for m in [2e-3, 1e-2]:
            p, y, ms = extract_samples(*build_tet_patch(3, 0.02, E, m), (0., 1., 0.), 2)
            all_phi += p; all_y += y; all_m += ms
    # 3. Articulated joint chains
    for kj in [1e2, 1e3, 1e4, 1e5, 1e6]:
        for m in [0.05, 0.2]:
            p, y, ms = extract_samples(*build_joint_chain(4, kj, m), (0., 0., 1.), 4)
            all_phi += p; all_y += y; all_m += ms
    X = torch.tensor(all_phi, dtype=torch.float32)
    Y = torch.tensor(all_y, dtype=torch.float32)
    M = torch.tensor(all_m, dtype=torch.bool)
    perm = torch.randperm(len(X))
    n_tr = int(0.85 * len(X))
    X_tr, Y_tr, M_tr = X[perm[:n_tr]], Y[perm[:n_tr]], M[perm[:n_tr]]
    X_va, Y_va, M_va = X[perm[n_tr:]], Y[perm[n_tr:]], M[perm[n_tr:]]
    model = LearnedSchurResidual(FEAT_DIM, 48)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for ep in range(800):
        opt.zero_grad()
        pred = torch.log(model(X_tr, M_tr))
        loss = F.mse_loss(pred, Y_tr)
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        p_va = torch.log(model(X_va, M_va))
        mse_va = F.mse_loss(p_va, Y_va).item()
        r2_va = 1.0 - mse_va / Y_va.var().item()
        for name, mask in [("shell(cloth/bag)", X[:,4]>0.5), ("tet(soft)", X[:,5]>0.5), ("joint(robot)", X[:,6]>0.5)]:
            f_true = torch.exp(Y[mask]).mean().item()
            f_pred = model(X[mask], M[mask]).mean().item()
            print(f"  {name:18s}: true_mean={f_true:.3f}  pred_mean={f_pred:.3f}")
    os.makedirs("model_releases/schur_residual", exist_ok=True)
    out = "model_releases/schur_residual/residual_mlp.pt"
    torch.save({"in_dim": FEAT_DIM, "hidden": 48, "state_dict": model.state_dict(),
                "val_mse": mse_va, "val_r2": r2_va, "n_samples": len(X)}, out)
    print(f"TRAIN_DONE n={len(X)} val_mse={mse_va:.5f} val_R2={r2_va:.4f} time={time.time()-t0:.1f}s saved={out}")

if __name__ == "__main__":
    main()
