"""
Deney 1 — PVS üzerinde Katman 1: Eşik yöntemi ve Random Forest
TÜBİTAK 2209-A: Kitle kaynaklı yol hasarı tespitinde yanlış alarmların azaltılması

Kullanım:
    python deney1.py <veri_klasoru> <cikti_klasoru>

Veri klasöründe her sürüş için iki dosya olmalı:
    pvsN_mpu.csv     (Kaggle'daki dataset_gps_mpu_left.csv)
    pvsN_labels.csv  (Kaggle'daki dataset_labels.csv)

Adımlar:
    1) Veriyi oku, aracın hızını GPS'ten hesapla
    2) Gürültüyü filtrele, veriyi 1,3 sn'lik pencerelere böl
    3) Her pencereye etiket ver: normal / bozuk / kasis
    4) Her pencereden sayısal özellikler çıkar
    5) Bir sürüşü dışarıda bırakarak eğit ve test et
    6) Eşik ve Random Forest'ı aynı ölçütlerle karşılaştır
"""
import sys, json, glob, os, re
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix, classification_report

# ---------------------------------------------------------------- AYARLAR
FS = 100            # örnekleme frekansı (Hz) — PVS saniyede 100 ölçüm alır
WIN_SEC = 1.3       # pencere uzunluğu (sn) — raporda belirtilen değer
STEP_SEC = 0.65     # pencere kayması (%50 örtüşme)
PURITY = 0.8        # bir pencereye etiket vermek için o etiketin en az bu oranda olması gerekir
TARGET_RECALL = 0.90  # raporda: bozuk yolların en az %90'ı yakalanmalı
SEED = 42
CLASSES = ["normal", "bozuk", "kasis"]

# Sensör seçimi: torpido (dashboard) sensörü, telefonun araç içindeki konumuna en yakın olanı
ACC = ["acc_x_dashboard", "acc_y_dashboard", "acc_z_dashboard"]
GYR = ["gyro_x_dashboard", "gyro_y_dashboard", "gyro_z_dashboard"]


# ---------------------------------------------------------------- 1) OKUMA
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def speed_from_gps(df):
    """GPS saniyede bir güncellenir; konumun değiştiği anlar arasındaki mesafeden hız (km/s) hesaplanır."""
    g = df[["timestamp", "latitude", "longitude"]].copy()
    chg = (g.latitude.diff() != 0) | (g.longitude.diff() != 0)
    k = g[chg].reset_index()
    d = haversine(k.latitude.shift(), k.longitude.shift(), k.latitude, k.longitude)
    dt = k.timestamp.diff()
    v = (d / dt * 3.6).clip(0, 120).rolling(3, center=True, min_periods=1).median()
    sp = pd.Series(np.nan, index=g.index)
    sp.iloc[k["index"].values] = v.values
    return sp.interpolate(limit_direction="both").fillna(0).values


def load_run(data_dir, name):
    m = pd.read_csv(os.path.join(data_dir, f"{name}_mpu.csv"),
                    usecols=["timestamp"] + ACC + GYR + ["latitude", "longitude"])
    lab = pd.read_csv(os.path.join(data_dir, f"{name}_labels.csv"))
    n = min(len(m), len(lab))
    m, lab = m.iloc[:n].reset_index(drop=True), lab.iloc[:n].reset_index(drop=True)
    m["speed"] = speed_from_gps(m)
    # Örnek düzeyinde etiket: kasis > bozuk > normal; "orta" (regular) ayrı tutulur
    bump = (lab.speed_bump_asphalt + lab.speed_bump_cobblestone) > 0
    q = lab[["good_road_left", "regular_road_left", "bad_road_left"]].values.argmax(1)
    m["lbl"] = np.where(bump, "kasis", np.array(["normal", "orta", "bozuk"])[q])
    m["surface"] = np.array(["asfalt", "parke", "toprak"])[
        lab[["asphalt_road", "cobblestone_road", "dirt_road"]].values.argmax(1)]
    return m


# ---------------------------------------------------------------- 2) FİLTRE + PENCERE
def lowpass(x, fc=20, order=4):
    """Motor titreşimi gibi yüksek frekanslı gürültüyü bastırır (20 Hz üstü)."""
    b, a = butter(order, fc / (FS / 2), btype="low")
    return filtfilt(b, a, x, axis=0)


def band_energy(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / FS)
    P = np.abs(np.fft.rfft(x - x.mean())) ** 2
    return P[(f >= lo) & (f < hi)].sum() / len(x)


def window_features(a, g, v):
    """Bir pencere için sayısal özellikler. a: ivme (N×3), g: jiroskop (N×3), v: hız (N)."""
    f = {}
    for i, ax in enumerate("xyz"):
        x = a[:, i] - a[:, i].mean()
        f[f"acc_{ax}_std"] = x.std()
        f[f"acc_{ax}_ptp"] = x.max() - x.min()
        f[f"acc_{ax}_maxabs"] = np.abs(x).max()
        f[f"acc_{ax}_rms"] = np.sqrt((x ** 2).mean())
    z = a[:, 2] - a[:, 2].mean()
    f["acc_z_skew"] = skew(z)
    f["acc_z_kurt"] = kurtosis(z)
    f["acc_z_min"] = z.min()
    f["acc_z_max"] = z.max()
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20)]:
        f[f"acc_z_e{lo}_{hi}hz"] = band_energy(a[:, 2], lo, hi)
    for i, ax in enumerate("xyz"):
        y = g[:, i] - g[:, i].mean()
        f[f"gyr_{ax}_std"] = y.std()
        f[f"gyr_{ax}_ptp"] = y.max() - y.min()
    f["speed"] = v.mean()
    return f


def windowize(run, name):
    a = lowpass(run[ACC].values)
    g = lowpass(run[GYR].values)
    v, lbl, surf = run.speed.values, run.lbl.values, run.surface.values
    W, S = int(WIN_SEC * FS), int(STEP_SEC * FS)
    rows = []
    for s in range(0, len(run) - W, S):
        e = s + W
        L = pd.Series(lbl[s:e]).value_counts(normalize=True)
        if L.get("kasis", 0) >= 0.5:
            y = "kasis"
        elif L.get("kasis", 0) > 0:
            continue                      # kasisin kenarı: belirsiz, at
        elif L.iloc[0] >= PURITY and L.index[0] in ("normal", "bozuk"):
            y = L.index[0]
        else:
            continue                      # "orta" yol ya da karışık pencere: at
        f = window_features(a[s:e], g[s:e], v[s:e])
        f.update(run=name, y=y, surface=pd.Series(surf[s:e]).mode()[0], t0=s / FS)
        rows.append(f)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3) DEĞERLENDİRME
def pick_threshold(score, is_pos, target=TARGET_RECALL):
    """Eğitim verisinde bozuk yolların en az %90'ını yakalayan en yüksek eşik."""
    s = np.sort(score[is_pos])
    k = int(np.floor((1 - target) * len(s)))
    return s[k]


def binary_metrics(alarm, is_pos):
    TP = int(np.sum(alarm & is_pos)); FP = int(np.sum(alarm & ~is_pos))
    FN = int(np.sum(~alarm & is_pos)); TN = int(np.sum(~alarm & ~is_pos))
    R = TP / (TP + FN) if TP + FN else np.nan
    FAR = FP / (FP + TN) if FP + TN else np.nan
    FDR = FP / (TP + FP) if TP + FP else np.nan
    return dict(TP=TP, FP=FP, FN=FN, TN=TN, R=R, FAR=FAR, FDR=FDR)


def vehicle_of(name):
    """PVS'de her araç üç sürüş yaptı: PVS 1-3 araç 1, 4-6 araç 2, 7-9 araç 3."""
    return f"arac{(int(name[3:]) - 1) // 3 + 1}"


def main(data_dir, out_dir, group="surus"):
    os.makedirs(out_dir, exist_ok=True)
    names = sorted({re.match(r"(pvs\d+)_mpu\.csv", os.path.basename(p)).group(1)
                    for p in glob.glob(os.path.join(data_dir, "pvs*_mpu.csv"))},
                   key=lambda s: int(s[3:]))
    D = pd.concat([windowize(load_run(data_dir, n), n) for n in names], ignore_index=True)
    # Test birimi: "surus" -> her sürüş ayrı; "arac" -> aynı aracın sürüşleri birlikte dışarıda bırakılır
    D["grp"] = D.run if group == "surus" else D.run.map(vehicle_of)
    units = list(dict.fromkeys(D.grp))
    D.to_csv(os.path.join(out_dir, "pencereler.csv"), index=False)
    feats = [c for c in D.columns if c not in ("run", "grp", "y", "surface", "t0")]

    summary = {"runs": names, "n_windows": int(len(D)),
               "group": group, "class_counts": D.groupby(["grp", "y"]).size().unstack(fill_value=0).to_dict("index"),
               "folds": []}
    allp, ally, allr, all_alarm_thr, all_alarm_rf, allpos = [], [], [], [], [], []

    for test in units:
        tr, te = D[D.grp != test], D[D.grp == test]
        # --- Eşik yöntemi: dikey ivmedeki en büyük sapma
        s_tr, s_te = tr.acc_z_maxabs.values, te.acc_z_maxabs.values
        T = pick_threshold(s_tr, (tr.y == "bozuk").values)
        alarm_thr = s_te >= T
        # --- Random Forest (3 sınıf)
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                    class_weight="balanced", n_jobs=-1, random_state=SEED)
        rf.fit(tr[feats], tr.y)
        pred = rf.predict(te[feats])
        # Bozuk yol alarmı için olasılık eşiği de eğitimde %90 yakalamaya göre seçilir
        ib = list(rf.classes_).index("bozuk")
        p_tr = rf.predict_proba(tr[feats])[:, ib]  # (eğitim üzerinde iyimser; aşağıda iç-çapraz ile)
        # iç doğrulama: eğitim sürüşlerinden birini dışarıda bırakarak olasılık topla
        inner = np.zeros(len(tr))
        tr_runs = tr.grp.unique()
        if len(tr_runs) > 1:
            for r in tr_runs:
                a, b = tr[tr.grp != r], tr[tr.grp == r]
                m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                           class_weight="balanced", n_jobs=-1, random_state=SEED).fit(a[feats], a.y)
                inner[(tr.grp == r).values] = m.predict_proba(b[feats])[:, list(m.classes_).index("bozuk")]
        else:
            inner = p_tr
        Tp = pick_threshold(inner, (tr.y == "bozuk").values)
        p_te = rf.predict_proba(te[feats])[:, ib]
        alarm_rf = p_te >= Tp

        is_pos = (te.y == "bozuk").values
        fold = dict(test=test, n_test=int(len(te)),
                    threshold_g=float(T), rf_prob_threshold=float(Tp),
                    esik=binary_metrics(alarm_thr, is_pos),
                    rf=binary_metrics(alarm_rf, is_pos),
                    rf_macroF1=float(f1_score(te.y, pred, labels=CLASSES, average="macro", zero_division=0)),
                    rf_report=classification_report(te.y, pred, labels=CLASSES, zero_division=0, output_dict=True),
                    kasis_alarm_esik=float(alarm_thr[(te.y == "kasis").values].mean()) if (te.y == "kasis").any() else None,
                    kasis_alarm_rf=float(alarm_rf[(te.y == "kasis").values].mean()) if (te.y == "kasis").any() else None)
        summary["folds"].append(fold)
        allp += list(pred); ally += list(te.y); allr += [test] * len(te)
        all_alarm_thr += list(alarm_thr); all_alarm_rf += list(alarm_rf); allpos += list(is_pos)

    allpos = np.array(allpos)
    summary["toplam"] = dict(
        esik=binary_metrics(np.array(all_alarm_thr), allpos),
        rf=binary_metrics(np.array(all_alarm_rf), allpos),
        rf_macroF1=float(f1_score(ally, allp, labels=CLASSES, average="macro", zero_division=0)),
        confusion=confusion_matrix(ally, allp, labels=CLASSES).tolist(),
    )
    # Özellik önemleri: tüm veriyle eğitilmiş model
    rf_all = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                    n_jobs=-1, random_state=SEED).fit(D[feats], D.y)
    imp = pd.Series(rf_all.feature_importances_, index=feats).sort_values(ascending=False)
    summary["feature_importance"] = imp.round(4).to_dict()
    pd.DataFrame(dict(run=allr, y=ally, pred=allp)).to_csv(os.path.join(out_dir, "tahminler.csv"), index=False)
    with open(os.path.join(out_dir, "sonuclar.json"), "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=float)
    print(json.dumps(summary["toplam"], indent=2, default=float))
    return summary


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "surus")
