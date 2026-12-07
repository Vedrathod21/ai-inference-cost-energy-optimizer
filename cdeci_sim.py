"""
CLOUD DYNASTY · AI Infrastructure Energy & Cost Intelligence Platform (CD-EIP)
Reference modeling engine v1.0

EVERYTHING produced by this module is MODELED (roofline-style analytical model) unless
a caller injects MEASURED telemetry. No GPU hardware was used to produce these numbers.
Every constant below is an explicit, replaceable assumption (see ASSUMPTIONS).
"""
from dataclasses import dataclass
import numpy as np

# ---------------------------------------------------------------- assumptions
GPU_SPECS = {  # approximate public datasheet figures (dense, no sparsity)
    "H100-80G": dict(bw=3.35e12, flops=989e12, tdp=700, idle=100, mem=80e9, usd_hr=4.00),
    "A100-80G": dict(bw=2.00e12, flops=312e12, tdp=400, idle=60,  mem=80e9, usd_hr=2.50),
    "L4-24G":   dict(bw=0.30e12, flops=121e12, tdp=72,  idle=15,  mem=24e9, usd_hr=0.80),
}
EFF_MEM, EFF_COMP = 0.65, 0.45     # achievable fraction of peak bandwidth / FLOPs
TP_OVERHEAD = 0.06                 # per doubling of tensor-parallel degree (all-reduce cost)
PUE = 1.2                          # data-centre power usage effectiveness
HOST_W_PER_GPU = 90                # CPU/RAM/NIC share per GPU, watts (estimated)
GRID_KG_PER_KWH = 0.40             # illustrative grid carbon intensity
KV_BYTES_PER_TOKEN = {"70B": 320e3, "8B": 128e3}   # GQA, fp16 KV (approx)
IN_TOK, OUT_TOK = 512, 256         # reference workload shape

ASSUMPTIONS = [
    ("GPU datasheet figures", "H100 3.35 TB/s, 989 TFLOPs BF16; A100 2.0 TB/s, 312 TFLOPs; L4 0.30 TB/s, 121 TFLOPs", "Vendor datasheets (approx.)"),
    ("Achievable efficiency", f"{int(EFF_MEM*100)}% memory bandwidth, {int(EFF_COMP*100)}% compute", "Estimated"),
    ("Cloud GPU price", "H100 $4.00, A100 $2.50, L4 $0.80 per GPU-hour", "Illustrative list-price placeholder"),
    ("Tensor-parallel overhead", f"{int(TP_OVERHEAD*100)}% per doubling of GPUs", "Estimated"),
    ("PUE", f"{PUE}", "Estimated"),
    ("Host power share", f"{HOST_W_PER_GPU} W per GPU", "Estimated"),
    ("Grid carbon intensity", f"{GRID_KG_PER_KWH} kgCO2e/kWh", "Illustrative; region-specific in production"),
    ("Workload shape", f"{IN_TOK} input / {OUT_TOK} output tokens per request", "Reference workload"),
]


@dataclass
class Config:
    name: str
    model: str        # "70B" or "8B"
    params: float
    bytes_per_param: float
    gpu: str
    n_gpu: int
    label: str = ""


CONFIGS = [
    Config("A: 70B BF16 · 4×H100", "70B", 70e9, 2.0, "H100-80G", 4, "Baseline"),
    Config("B: 70B FP8 · 2×H100", "70B", 70e9, 1.0, "H100-80G", 2, "Quantized"),
    Config("C: 8B BF16 · 1×H100", "8B", 8e9, 2.0, "H100-80G", 1, "Small model"),
    Config("D: 8B FP8 · 1×L4", "8B", 8e9, 1.0, "L4-24G", 1, "Edge-class"),
]


def fits_memory(c: Config, batch: int) -> bool:
    g = GPU_SPECS[c.gpu]
    weights = c.params * c.bytes_per_param
    kv = batch * (IN_TOK + OUT_TOK) * KV_BYTES_PER_TOKEN[c.model]
    return weights + kv <= 0.90 * g["mem"] * c.n_gpu


def simulate(c: Config, batch: int) -> dict:
    """Steady-state continuous-batching model at a fixed concurrency (batch)."""
    g = GPU_SPECS[c.gpu]
    n = c.n_gpu
    tp = 1 + TP_OVERHEAD * np.log2(n) if n > 1 else 1.0
    weights = c.params * c.bytes_per_param
    kv_read = batch * (IN_TOK + OUT_TOK / 2) * KV_BYTES_PER_TOKEN[c.model]
    t_mem = (weights + kv_read) / (n * g["bw"] * EFF_MEM)
    t_cmp = 2 * c.params * batch / (n * g["flops"] * EFF_COMP)
    t_step = max(t_mem, t_cmp) * tp                       # seconds per decode step
    ttft = (2 * c.params * IN_TOK / (n * g["flops"] * EFF_COMP)) * tp + t_step
    # prefill stalls amortised over the batch
    prefill_s = 2 * c.params * IN_TOK / (n * g["flops"] * EFF_COMP) * tp
    req_latency = ttft + (OUT_TOK - 1) * t_step + prefill_s * 0.5 * (batch - 1) / max(batch, 1)
    thr_tok = batch * OUT_TOK / req_latency              # output tokens / s (system)
    thr_req = batch / req_latency
    util_c = min(1.0, t_cmp / t_step)
    util_m = min(1.0, t_mem / t_step)
    util = min(1.0, 0.25 + 0.55 * util_m + 0.45 * util_c)
    p_gpu = g["idle"] + (g["tdp"] - g["idle"]) * util
    p_total = n * (p_gpu + HOST_W_PER_GPU) * PUE        # watts at the wall
    j_per_tok = p_total / thr_tok
    usd_hr = n * g["usd_hr"]
    usd_per_mtok = usd_hr / (thr_tok * 3600) * 1e6
    kwh_per_mtok = j_per_tok * 1e6 / 3.6e6
    return dict(config=c.name, batch=batch, ttft_ms=ttft * 1e3, itl_ms=t_step * 1e3,
                latency_s=req_latency, tok_s=thr_tok, req_s=thr_req,
                gpu_util=util * 100, power_w=p_total, usd_per_mtok=usd_per_mtok,
                kwh_per_mtok=kwh_per_mtok, kg_co2_per_mtok=kwh_per_mtok * GRID_KG_PER_KWH,
                usd_hr=usd_hr, fits=fits_memory(c, batch))


def sweep(batches=(1, 2, 4, 8, 16, 32, 64, 128)):
    rows = []
    for c in CONFIGS:
        for b in batches:
            r = simulate(c, b)
            if r["fits"]:
                rows.append(r)
    return rows


# ---------------------------------------------------------------- routing
TIERS = {"simple": 0.60, "moderate": 0.30, "complex": 0.10}      # assumed traffic mix
QUALITY = {  # assumed task success probability (illustrative; MUST be replaced by eval data)
    "small": {"simple": 0.95, "moderate": 0.78, "complex": 0.40},
    "large": {"simple": 0.98, "moderate": 0.94, "complex": 0.85},
}


def routing_eval(cost_small, cost_large, kwh_small, kwh_large, clf_acc=0.85, threshold="moderate"):
    """Blended cost/energy/quality when a difficulty classifier routes traffic.
    Classifier errs uniformly into an adjacent tier with prob (1-acc)."""
    order = ["simple", "moderate", "complex"]
    send_large = {"simple": False, "moderate": threshold == "moderate", "complex": True}
    if threshold == "complex":
        send_large["moderate"] = False
    frac_large = q = 0.0
    for i, t in enumerate(order):
        p = TIERS[t]
        perceived = {t: clf_acc}
        nb = [j for j in (i - 1, i + 1) if 0 <= j < 3]
        for j in nb:
            perceived[order[j]] = perceived.get(order[j], 0) + (1 - clf_acc) / len(nb)
        for t2, w in perceived.items():
            large = send_large[t2]
            frac_large += p * w * large
            q += p * w * QUALITY["large" if large else "small"][t]
    cost = frac_large * cost_large + (1 - frac_large) * cost_small + 0.01 * cost_small  # classifier overhead
    kwh = frac_large * kwh_large + (1 - frac_large) * kwh_small
    return dict(frac_large=frac_large, quality=q, usd_per_mtok=cost, kwh_per_mtok=kwh)


def routing_frontier(cs, cl, ks, kl):
    out = [("All small", routing_eval(cs, cl, ks, kl, threshold="none")),
           ("Route: complex only", routing_eval(cs, cl, ks, kl, threshold="complex")),
           ("Route: moderate+complex", routing_eval(cs, cl, ks, kl, threshold="moderate"))]
    # explicit all-small / all-large
    qs = sum(TIERS[t] * QUALITY["small"][t] for t in TIERS)
    ql = sum(TIERS[t] * QUALITY["large"][t] for t in TIERS)
    return [("All small", dict(frac_large=0, quality=qs, usd_per_mtok=cs, kwh_per_mtok=ks)),
            out[1], out[2],
            ("All large", dict(frac_large=1, quality=ql, usd_per_mtok=cl, kwh_per_mtok=kl))]


# ---------------------------------------------------------------- scheduling
def diurnal_load(peak=100.0):
    h = np.arange(24)
    base = 0.25 + 0.75 * np.exp(-((h - 14) ** 2) / (2 * 4.0 ** 2)) + 0.30 * np.exp(-((h - 10) ** 2) / (2 * 2.5 ** 2))
    return peak * base / base.max()


def grid_intensity():
    h = np.arange(24)
    return 0.40 + 0.12 * np.cos((h - 19) / 24 * 2 * np.pi) - 0.10 * np.exp(-((h - 12) ** 2) / (2 * 3.0 ** 2))


def schedule_eval(gpu_cap_rps=10.0, batch_share=0.30, usd_gpu_hr=4.0, kw_gpu=0.9, n_gpu_per_replica=2):
    rt = diurnal_load(100.0)                                # realtime req/s (synthetic)
    ci = grid_intensity()
    # static: provision for peak of realtime + batch executed inline
    batch_total = batch_share * rt.sum()
    peak_rps = rt.max() + batch_total / 24
    static_rep = np.ceil(peak_rps / gpu_cap_rps) * np.ones(24)
    # scheduled: autoscale realtime; batch pushed to lowest-carbon, lowest-load hours
    rep_rt = np.ceil(rt / gpu_cap_rps)
    order = np.argsort(ci + 0.002 * rt)                     # low carbon & low load first
    spare = np.maximum(0, rep_rt.max() * 0.0 + (np.ceil(rt.max() / gpu_cap_rps) - rep_rt)) * gpu_cap_rps
    # headroom already provisioned by autoscaling floor
    floor = np.maximum(rep_rt, 0.35 * rep_rt.max())
    spare = (floor - rep_rt) * gpu_cap_rps + 0.0
    remaining = batch_total
    batch_rep = np.zeros(24)
    for hour in order:
        if remaining <= 0:
            break
        cap_here = max(spare[hour], 0) + gpu_cap_rps * 4   # allow up to 4 extra replicas in a green window
        take = min(remaining, cap_here)
        extra = max(0, take - spare[hour]) / gpu_cap_rps
        batch_rep[hour] = np.ceil(extra)
        remaining -= take
    sched_rep = floor + batch_rep
    def tot(rep):
        cost = (rep * n_gpu_per_replica * usd_gpu_hr).sum()
        kwh = (rep * n_gpu_per_replica * kw_gpu * (0.55 + 0.45 * np.minimum(1, rt / (rep * gpu_cap_rps + 1e-9)))).sum()
        return cost, kwh
    cs, ks = tot(static_rep)
    cd, kd = tot(sched_rep)
    co2_static = (static_rep * n_gpu_per_replica * kw_gpu * 0.8 * ci).sum()
    co2_sched = ((floor + batch_rep) * n_gpu_per_replica * kw_gpu * 0.8 * ci).sum()
    return dict(hours=np.arange(24), rt=rt, ci=ci, static=static_rep, sched=sched_rep,
                cost_static=cs, cost_sched=cd, kwh_static=ks, kwh_sched=kd,
                co2_static=co2_static, co2_sched=co2_sched)


# ---------------------------------------------------------------- forecast
def synthetic_history(days=84, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    weekly = 1 + 0.18 * np.sin(2 * np.pi * (t % 7) / 7 - 1.0) - 0.15 * ((t % 7) >= 5)
    trend = 1.0e6 * (1 + 0.006 * t)
    return t, trend * weekly * (1 + 0.04 * rng.standard_normal(days))


def forecast(t, y, horizon=56):
    """Linear trend + day-of-week seasonality via least squares; 90% interval from residuals."""
    X = np.column_stack([np.ones_like(t), t] + [(t % 7 == k).astype(float) for k in range(1, 7)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    sd = res.std(ddof=X.shape[1])
    tf = np.arange(t[-1] + 1, t[-1] + 1 + horizon)
    Xf = np.column_stack([np.ones_like(tf), tf] + [(tf % 7 == k).astype(float) for k in range(1, 7)])
    yf = Xf @ beta
    return tf, yf, yf - 1.645 * sd, yf + 1.645 * sd, sd / y.mean()


if __name__ == "__main__":
    # smoke tests (physics sanity)
    rows = sweep()
    a1 = simulate(CONFIGS[0], 1); b1 = simulate(CONFIGS[1], 1)
    assert b1["itl_ms"] < a1["itl_ms"], "FP8 on fewer GPUs should have lower per-token latency in bandwidth-bound regime"
    for c in CONFIGS:
        r8, r32 = simulate(c, 8), simulate(c, 32)
        assert r32["tok_s"] > r8["tok_s"] and r32["usd_per_mtok"] < r8["usd_per_mtok"]
    assert all(r["kwh_per_mtok"] > 0 for r in rows)
    print("smoke tests passed;", len(rows), "feasible (config,batch) points")
