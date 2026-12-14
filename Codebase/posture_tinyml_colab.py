# ======================================================================
#  Radar posture recognition  ->  TinyML for ESP32-S3   (v2, two-stage)
#  Paste into ONE Colab cell and run. Needs your CSV files
#  (upload them to /content first, or the cell will ask for them).
#
#  Stage 1  MOTION model  (4 s window): No Person / Entry / Exit / Walking /
#           Sit to Stand / Stand to Sit / Static      <- uses speed + distance TRENDS
#  Stage 2  STATIC model  (8 s window): Sitting vs Standing (speed is 0 for both, so it
#           uses the radar echo energy corrected for distance)
# ======================================================================
import os, glob, hashlib, json
import numpy as np, pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
np.random.seed(SEED); tf.random.set_seed(SEED)

# ---------------- 1. load CSVs ----------------
DATA_DIR = "/content"
csvs = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
if not csvs:
    from google.colab import files
    print("Select all your CSV files..."); files.upload()
    csvs = sorted(glob.glob("*.csv")); DATA_DIR = "."

F = ["rd_x_mm", "rd_y_mm", "rd_speed_cms", "rd_distance_cm", "rd_angle_deg",
     "c4001_targets", "c4001_range_m", "c4001_speed_mps", "c4001_energy"]
W_MOTION, W_STATIC, STRIDE, MAX_GAP_MS, CHUNK = 20, 40, 2, 600, 100

seen, frames = set(), []
for p in csvs:
    h = hashlib.md5(open(p, "rb").read()).hexdigest()
    if h in seen: print("skip duplicate:", os.path.basename(p)); continue
    seen.add(h)
    d = pd.read_csv(p); d.columns = [c.strip() for c in d.columns]
    if "activity" not in d.columns or "timestamp_ms" not in d.columns: continue
    d["activity"] = d["activity"].astype(str).str.strip()
    b = os.path.basename(p)
    d["grp"] = (b + "_r" + d["repetition_id"].astype(str)) if "repetition_id" in d.columns \
               else (b + "_c" + (np.arange(len(d)) // CHUNK).astype(str))
    frames.append(d[["activity", "grp", "timestamp_ms"] + F])
df = pd.concat(frames, ignore_index=True)
df[F] = np.nan_to_num(df[F].astype(float).values)
print(df.groupby("activity").size().to_string(), "\n")

# ---------------- 2. CHECK THE DATA AGAINST THE PHYSICAL RULES ----------------
print("=== Rule check (per activity, radar present only) ===")
rows = []
for a, d in df.groupby("activity"):
    sl, mabs, msp, emp = [], [], [], (d.rd_y_mm == 0).mean()
    for _, g in d.groupby("grp"):
        g = g[g.rd_y_mm != 0]
        if len(g) >= 4:
            t = (g.timestamp_ms.values - g.timestamp_ms.values[0]) / 1000.0
            if t[-1] > 0: sl.append(np.polyfit(t, g.rd_distance_cm.values, 1)[0])
        if len(g): mabs.append(g.rd_speed_cms.abs().mean()); msp.append(g.rd_speed_cms.mean())
    rows.append([a, f"{emp:.0%}", f"{np.mean(msp) if msp else 0:+.1f}", f"{np.mean(mabs) if mabs else 0:.1f}",
                 f"{np.mean(sl) if sl else 0:+.1f}"])
print(pd.DataFrame(rows, columns=["activity", "empty frames", "mean speed cm/s", "mean |speed|", "distance trend cm/s"]).to_string(index=False))
print("(Entry: speed<0 & distance falling | Exit: speed>0 & distance rising | Sitting/Standing: speed~0 | No Person: all empty)\n")

# ---------------- 3. features (mirrored 1:1 in posture_features.h on the ESP32) ----------------
def lin_slope(v, t):
    tc = t - t.mean()
    return float((tc * (v - v.mean())).sum() / ((tc ** 2).sum() + 1e-9))

def motion_feats(w):                         # w: (20, 9) raw sensor samples
    x, y, sp, di, an, tg, rg, cs, en = w.T
    n = len(w); t = np.arange(n, dtype=float); h = n // 2
    pres = y != 0
    cs = np.clip(cs, -4, 4); rg = np.clip(rg, 0, 12)
    xp, yp, sp_, dp, tp = x[pres], y[pres], sp[pres], di[pres], t[pres]
    k = int(pres.sum()); tm = tg > 0
    return [(~pres).mean(), (~pres[:h]).mean(), (~pres[h:]).mean(), tm.mean(),
            lin_slope(dp, tp) / 10 if k >= 3 else 0.,
            (dp[-1] - dp[0]) / 100 if k >= 2 else 0.,
            sp_.mean() / 10 if k else 0., np.abs(sp_).mean() / 10 if k else 0.,
            (sp == 0).mean(), sp.min() / 10, sp.max() / 10,
            yp.std() / 100 if k else 0., xp.std() / 100 if k else 0.,
            (yp[-1] - yp[0]) / 1000 if k >= 2 else 0.,
            cs.mean(), np.abs(cs).mean(),
            lin_slope(rg[tm], t[tm]) if tm.sum() >= 3 else 0.]

def static_feat(w):                          # w: (40, 9) -> energy corrected for distance
    tm = w[:, 5] > 0
    if tm.sum() < 3: return None
    le = np.log1p(np.clip(w[:, 8], 0, 65535))[tm].mean()
    r = max(np.median(np.clip(w[:, 6], 0, 12)[tm]), 0.3)
    return le + 2.0 * np.log(r)

# ---------------- 4. windows ----------------
MC = ["No Person", "Entry", "Exit", "Walking", "Sit to Stand", "Stand to Sit", "Static"]
SC = ["Sitting", "Standing"]
Xm, ym, gm, Wm = [], [], [], []
Xs, ys, gs, Ws = [], [], [], []
grp_act = {}
for (act, grp), d in df.groupby(["activity", "grp"], sort=False):
    grp_act[grp] = act
    v = d[F].values; ts = d.timestamp_ms.values
    for run in np.split(np.arange(len(d)), np.where(np.diff(ts) > MAX_GAP_MS)[0] + 1):
        for s in range(0, len(run) - W_MOTION + 1, STRIDE):
            w = v[run[s:s + W_MOTION]]
            if (w[:, 1] == 0).all() and (w[:, 5] == 0).all(): lab = "No Person"   # nobody in view
            elif act in SC: lab = "Static"
            else: lab = act
            Xm.append(motion_feats(w)); ym.append(MC.index(lab)); gm.append(grp); Wm.append(w)
        if act in SC:
            for s in range(0, len(run) - W_STATIC + 1, 5):
                w = v[run[s:s + W_STATIC]]; f = static_feat(w)
                if f is not None:
                    Xs.append([f]); ys.append(SC.index(act)); gs.append(grp); Ws.append(w)
Xm = np.array(Xm, np.float32); ym = np.array(ym); gm = np.array(gm); Wm = np.array(Wm, np.float32)
Xs = np.array(Xs, np.float32); ys = np.array(ys); gs = np.array(gs); Ws = np.array(Ws, np.float32)
print("motion windows:", Xm.shape, " static windows:", Xs.shape)

# ---------------- 5. group-wise split (whole repetitions held out) ----------------
rng = np.random.RandomState(SEED)
role_of = {}
for act in sorted(set(grp_act.values())):
    gl = sorted(g for g, a in grp_act.items() if a == act); rng.shuffle(gl)
    n = len(gl); nte = max(1, round(0.2 * n)); nva = max(1, round(0.15 * n)) if n >= 4 else 0
    for i, g in enumerate(gl): role_of[g] = "test" if i < nte else ("val" if i < nte + nva else "train")
def split(g):
    r = np.array([role_of[x] for x in g]); return r == "train", r == "val", r == "test"

# ---------------- helpers ----------------
def to_c(b):
    return ",\n  ".join(", ".join(f"0x{v:02x}" for v in b[i:i + 12]) for i in range(0, len(b), 12))

def convert_int8(model, Xcal):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([x[None].astype(np.float32)] for x in Xcal[:500])
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
    return conv.convert()

class TFL:
    def __init__(self, blob):
        self.i = tf.lite.Interpreter(model_content=blob); self.i.allocate_tensors()
        self.inp, self.out = self.i.get_input_details()[0], self.i.get_output_details()[0]
    def __call__(self, x):                   # x already standardised, shape (nfeat,)
        s, z = self.inp["quantization"]; os_, oz = self.out["quantization"]
        q = np.clip(np.round(x[None] / s + z), -128, 127).astype(np.int8)
        self.i.set_tensor(self.inp["index"], q); self.i.invoke()
        return (self.i.get_tensor(self.out["index"])[0].astype(np.float32) - oz) * os_

def train(X, y, g, classes, hidden, epochs=120, noise=0.05):
    tr, va, te = split(g)
    mean = X[tr].mean(0); std = X[tr].std(0) + 1e-6
    Z = (X - mean) / std
    cnt = np.bincount(y[tr], minlength=len(classes)).astype(float)
    cw = {i: float(tr.sum() / (len(classes) * max(c, 1))) for i, c in enumerate(cnt)}
    def build(batch=None):
        L = [tf.keras.layers.Input(batch_shape=(batch, X.shape[1]))]
        for u in hidden: L += [tf.keras.layers.Dense(u, activation="relu"), tf.keras.layers.Dropout(0.1)]
        L += [tf.keras.layers.Dense(len(classes), activation="softmax")]
        return tf.keras.Sequential(L)
    m = build()
    m.compile(tf.keras.optimizers.Adam(2e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    ds = tf.data.Dataset.from_tensor_slices((Z[tr], y[tr])).shuffle(4096, seed=SEED) \
            .map(lambda a, b: (a + tf.random.normal(tf.shape(a), stddev=noise), b)).batch(64)
    vz, vy = (Z[va], y[va]) if va.sum() else (Z[te], y[te])
    m.fit(ds, validation_data=(vz, vy), epochs=epochs, class_weight=cw, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, monitor="val_accuracy")])
    e = build(1); e.set_weights(m.get_weights())
    blob = convert_int8(e, Z[tr])
    tfl = TFL(blob)
    p = np.array([tfl(z).argmax() for z in Z[te]])
    print(classification_report(y[te], p, labels=range(len(classes)), target_names=classes, digits=3, zero_division=0))
    print("confusion (rows true, cols pred):")
    print(pd.DataFrame(confusion_matrix(y[te], p, labels=range(len(classes))), index=classes, columns=[c[:7] for c in classes]))
    print(f"int8 test accuracy: {(p == y[te]).mean():.3f}   size: {len(blob)/1024:.1f} KB\n")
    return blob, mean, std, Z, te, tfl

print("\n############ STAGE 1: motion model ############")
mot_blob, m_mean, m_std, Zm, te_m, mot_tfl = train(Xm, ym, gm, MC, [32, 16])
print("############ STAGE 2: sitting vs standing ############")
sta_blob, s_mean, s_std, Zs, te_s, sta_tfl = train(Xs, ys, gs, SC, [8], epochs=150, noise=0.1)

# ---------------- 6. export headers ----------------
def arr(v): return ", ".join(f"{float(x):.6f}f" for x in v)
hdr = f"""// Auto-generated by posture_tinyml_colab.py  (two-stage radar posture model)
#pragma once
#define N_MOTION_CLASSES {len(MC)}
#define N_STATIC_CLASSES {len(SC)}
static const char* MOTION_LABELS[N_MOTION_CLASSES] = {{{", ".join(json.dumps(c) for c in MC)}}};
static const char* STATIC_LABELS[N_STATIC_CLASSES] = {{{", ".join(json.dumps(c) for c in SC)}}};
// standardisation applied to the features BEFORE the model:  z = (feature - MEAN) / STD
static const float MOTION_MEAN[{Xm.shape[1]}] = {{{arr(m_mean)}}};
static const float MOTION_STD[{Xm.shape[1]}]  = {{{arr(m_std)}}};
static const float STATIC_MEAN[1] = {{{arr(s_mean)}}};
static const float STATIC_STD[1]  = {{{arr(s_std)}}};

alignas(16) const unsigned char motion_model_tflite[] = {{
  {to_c(mot_blob)}
}};
const unsigned int motion_model_tflite_len = {len(mot_blob)};

alignas(16) const unsigned char static_model_tflite[] = {{
  {to_c(sta_blob)}
}};
const unsigned int static_model_tflite_len = {len(sta_blob)};
"""
open("posture_model_data.h", "w").write(hdr)

# self-test windows: the best correctly-classified RAW window of every class from the held-out reps
def pick(W, Z, y, te, tfl, classes):
    idx = np.where(te)[0]; pr = np.array([tfl(Z[i]) for i in idx]); out = []
    for c in range(len(classes)):
        ok = [j for j, i in enumerate(idx) if y[i] == c and pr[j].argmax() == c]
        if ok: j = max(ok, key=lambda j: pr[j][c]); out.append((classes[c], W[idx[j]]))
    return out
def rows(ws): return ",\n".join("  {" + ",".join("{" + ",".join(f"{v:.4f}f" for v in r) + "}" for r in w) + "}" for _, w in ws)
tm_, ts_ = pick(Wm, Zm, ym, te_m, mot_tfl, MC), pick(Ws, Zs, ys, te_s, sta_tfl, SC)
st = f"""// Auto-generated self-test windows (raw sensor units)
#pragma once
#define ST_MOTION_N {len(tm_)}
#define ST_STATIC_N {len(ts_)}
static const char* ST_MOTION_LABEL[ST_MOTION_N] = {{{", ".join(json.dumps(l) for l, _ in tm_)}}};
static const float ST_MOTION_RAW[ST_MOTION_N][{W_MOTION}][9] = {{
{rows(tm_)}
}};
static const char* ST_STATIC_LABEL[ST_STATIC_N] = {{{", ".join(json.dumps(l) for l, _ in ts_)}}};
static const float ST_STATIC_RAW[ST_STATIC_N][{W_STATIC}][9] = {{
{rows(ts_)}
}};
"""
open("posture_selftest.h", "w").write(st)
open("posture_motion.tflite", "wb").write(mot_blob); open("posture_static.tflite", "wb").write(sta_blob)
print("Saved: posture_model_data.h  posture_selftest.h  (+ the two .tflite files)")
print("Put them next to posture_esp32.ino and posture_features.h")
try:
    from google.colab import files
    for f in ("posture_model_data.h", "posture_selftest.h"): files.download(f)
except ImportError: pass
