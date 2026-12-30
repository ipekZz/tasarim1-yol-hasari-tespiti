"""
Deney 2 — PVS üzerinde Katman 1: beş yöntemin karşılaştırması
TÜBİTAK 2209-A: Kitle kaynaklı yol hasarı tespitinde yanlış alarmların azaltılması

Kullanım (deney1.py ile aynı klasörde):
    python deney2.py data sonuc2                 # ana deney: araç testi, tüm pencereler
    python deney2.py data sonuc2_durma --durma   # aracın durduğu pencereler (hız < 3 km/s) çıkarılmış
    python deney2.py data sonuc2_yuzey --yuzey   # yüzey sınaması: yalnız parke/toprak, orta - bozuk

Deney 1'den farkı:
    - Beş yöntem: Eşik, ELM, SVM, Random Forest, KNN
    - SVM, KNN ve ELM için özellikler standartlaştırılır (ölçek yalnız eğitimden)
    - Yöntem ayarları (k, C, nöron sayısı, λ) yalnız eğitimdeki iki araçla seçilir (iç doğrulama)
Aynı kalan: veri, 1,3 sn pencere, 27 özellik, %90 yakalama kuralı, bir aracı dışarıda bırakma (3 tur).
"""
import sys, os, json, time, argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deney1 as d1          # okuma, pencereleme, 27 özellik, %90 eşik seçimi, ölçütler

SURUSLER = ["pvs1", "pvs2", "pvs3", "pvs4", "pvs7"]
SEED = 42


# ============================================================ 1) PENCERELER
def pencereler_yuzey(run, name):
    """Yüzey sınaması (deney1b ile aynı kural): asfalt atılır; pencerenin en az %80'i parke/toprak
    ve en az %80'i aynı etiket ("orta" ya da "bozuk") olmalı."""
    a = d1.lowpass(run[d1.ACC].values); g = d1.lowpass(run[d1.GYR].values)
    v, lbl, surf = run.speed.values, run.lbl.values, run.surface.values
    W, S = int(d1.WIN_SEC * d1.FS), int(d1.STEP_SEC * d1.FS)
    rows = []
    for s in range(0, len(run) - W, S):
        e = s + W
        L = pd.Series(lbl[s:e]).value_counts(normalize=True)
        SU = pd.Series(surf[s:e]).value_counts(normalize=True)
        if SU.index[0] == "asfalt" or SU.iloc[0] < d1.PURITY:
            continue
        if L.iloc[0] >= d1.PURITY and L.index[0] in ("orta", "bozuk"):
            f = d1.window_features(a[s:e], g[s:e], v[s:e])
            f.update(run=name, y=L.index[0], surface=SU.index[0], t0=s / d1.FS)
            rows.append(f)
    return pd.DataFrame(rows)


def pencereleri_hazirla(data_dir, yuzey):
    parcalar = []
    for s in SURUSLER:
        run = d1.load_run(data_dir, s)
        parcalar.append(pencereler_yuzey(run, s) if yuzey else d1.windowize(run, s))
    D = pd.concat(parcalar, ignore_index=True)
    D["arac"] = D.run.map(d1.vehicle_of)
    return D


# ============================================================ 2) YÖNTEMLER
class ELM:
    """Extreme Learning Machine (Huang vd., 2006).
    Giriş -> gizli katman ağırlıkları RASTGELE seçilir ve hiç değiştirilmez.
    Yalnızca gizli -> çıkış ağırlıkları (beta) tek bir hesapla bulunur:
        beta = (H' W H + λ I)^-1 H' W T
    H: gizli katman çıkışları, T: hedefler (her sınıf için 1/0), W: sınıf ağırlıkları, λ: düzenleme."""
    def __init__(self, n_hidden=300, lam=1.0, seed=SEED):
        self.n_hidden, self.lam, self.seed = n_hidden, lam, seed

    def _H(self, X):
        return 1.0 / (1.0 + np.exp(-(X @ self.Win + self.b)))     # sigmoid etkinleştirme

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.classes_ = np.unique(y)
        self.Win = rng.normal(0, 1, (X.shape[1], self.n_hidden))   # rastgele giriş ağırlıkları
        self.b = rng.normal(0, 1, self.n_hidden)
        H = self._H(X)
        T = (y[:, None] == self.classes_[None, :]).astype(float)   # one-hot hedef
        # sınıf dengesizliği: az olan sınıfa daha büyük ağırlık (class_weight="balanced" gibi)
        cnt = {c: np.sum(y == c) for c in self.classes_}
        w = np.array([len(y) / (len(self.classes_) * cnt[c]) for c in y])
        HW = H * w[:, None]
        A = H.T @ HW + self.lam * np.eye(self.n_hidden)
        self.beta = np.linalg.solve(A, HW.T @ T)
        return self

    def decision_function(self, X):
        return self._H(X) @ self.beta

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


def yontem_kur(ad, ayar):
    """Her yöntemin bir örneğini kurar. Ölçeğe duyarlı olanlar için standartlaştırma ayrıca yapılır."""
    if ad == "RF":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                      n_jobs=-1, random_state=SEED)
    if ad == "SVM":
        return SVC(kernel="rbf", C=ayar["C"], gamma="scale", class_weight="balanced",
                   decision_function_shape="ovr")
    if ad == "KNN":
        return KNeighborsClassifier(n_neighbors=ayar["k"], weights="distance")
    if ad == "ELM":
        return ELM(n_hidden=ayar["n_hidden"], lam=ayar["lam"])
    raise ValueError(ad)


# Denenecek ayarlar (yalnız eğitimdeki iki araçla seçilir). RF Deney 1'deki gibi sabit.
AYARLAR = {
    "RF":  [{}],
    "SVM": [{"C": 1}, {"C": 10}, {"C": 100}],
    "KNN": [{"k": 3}, {"k": 5}, {"k": 15}, {"k": 31}],
    "ELM": [{"n_hidden": h, "lam": l} for h in (100, 300) for l in (0.1, 1.0, 10.0, 100.0)],
}
OLCEKLI = {"SVM", "KNN", "ELM"}      # standartlaştırma gerektirenler


def egit_ve_skorla(ad, ayar, Xtr, ytr, Xte, pozitif):
    """Yöntemi eğitir; test için (sınıf tahmini, pozitif sınıf skoru) döndürür."""
    if ad in OLCEKLI:
        sc = StandardScaler().fit(Xtr)          # ortalama ve sapma YALNIZ eğitimden
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    m = yontem_kur(ad, ayar).fit(Xtr, ytr)
    tahmin = m.predict(Xte)
    i = list(m.classes_).index(pozitif)
    if hasattr(m, "predict_proba") and ad != "SVM":
        skor = m.predict_proba(Xte)[:, i]
    else:
        df = m.decision_function(Xte)
        # iki sınıflı SVM tek sütun verir: pozitif değer classes_[1] yönünde
        skor = df[:, i] if df.ndim == 2 else (df if i == 1 else -df)
    return tahmin, skor


# ============================================================ 3) TEST
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--durma", action="store_true", help="hız < 3 km/s pencereleri çıkar")
    ap.add_argument("--yuzey", action="store_true", help="yüzey sınaması (orta - bozuk)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    D = pencereleri_hazirla(a.data, a.yuzey)
    if a.durma:
        D = D[D.speed >= 3].reset_index(drop=True)
    D.to_csv(os.path.join(a.out, "pencereler.csv"), index=False)
    SINIFLAR = ["orta", "bozuk"] if a.yuzey else d1.CLASSES
    POZ = "bozuk"
    F = [c for c in D.columns if c not in ("run", "arac", "y", "surface", "t0")]
    araclar = list(dict.fromkeys(D.arac))
    print(f"{len(D)} pencere, sınıflar: {D.y.value_counts().to_dict()}")

    YONTEMLER = ["Eşik", "ELM", "SVM", "RF", "KNN"]
    kayit = {m: dict(alarm=[], y=[], tahmin=[], arac=[]) for m in YONTEMLER}
    turlar = []

    for test in araclar:                               # ---- dış döngü: bir aracı sakla
        tr, te = D[D.arac != test], D[D.arac == test]
        Xtr, ytr, Xte, yte = tr[F].to_numpy(float), tr.y.to_numpy(str), te[F].to_numpy(float), te.y.to_numpy(str)
        pos_tr, pos_te = (ytr == POZ), (yte == POZ)
        tur = {"test": test, "n_test": int(len(te)), "yontemler": {}}

        # Eşik yöntemi: τ eğitimde bozukların %90'ını yakalayacak şekilde
        T = d1.pick_threshold(tr.acc_z_maxabs.values, pos_tr)
        alarm = te.acc_z_maxabs.values >= T
        kayit["Eşik"]["alarm"] += list(alarm); kayit["Eşik"]["y"] += list(yte); kayit["Eşik"]["arac"] += [test] * len(te)
        tur["yontemler"]["Eşik"] = {"ayar": {"tau": round(float(T), 3)}, **d1.binary_metrics(alarm, pos_te)}

        ic_araclar = list(tr.arac.unique())            # eğitimdeki iki araç
        for ad in ["ELM", "SVM", "RF", "KNN"]:
            # ---- iç döğrulama: her ayar için bir eğitim aracıyla eğit, diğerinde dene (2 iç tur)
            en_iyi = None
            for ayar in AYARLAR[ad]:
                ic_skor, ic_tahmin = np.zeros(len(tr)), np.empty(len(tr), dtype=object)
                for v in ic_araclar:
                    m_tr, m_va = (tr.arac != v).values, (tr.arac == v).values
                    t_, s_ = egit_ve_skorla(ad, ayar, Xtr[m_tr], ytr[m_tr], Xtr[m_va], POZ)
                    ic_tahmin[m_va], ic_skor[m_va] = t_, s_
                f1 = f1_score(ytr, ic_tahmin.astype(str), labels=SINIFLAR, average="macro", zero_division=0)
                if en_iyi is None or f1 > en_iyi[0]:
                    en_iyi = (f1, ayar, ic_skor.copy())
            f1_ic, ayar, ic_skor = en_iyi
            esik = d1.pick_threshold(ic_skor, pos_tr)  # alarm eşiği: iç doğrulama skorlarında %90
            # ---- seçilen ayarla iki eğitim aracının tamamında eğit, saklanan araçta dene
            tahmin, skor = egit_ve_skorla(ad, ayar, Xtr, ytr, Xte, POZ)
            alarm = skor >= esik
            k = kayit[ad]
            k["alarm"] += list(alarm); k["y"] += list(yte); k["tahmin"] += list(tahmin); k["arac"] += [test] * len(te)
            tur["yontemler"][ad] = {"ayar": ayar, "ic_makroF1": round(float(f1_ic), 3),
                                    "makroF1": float(f1_score(yte, tahmin, labels=SINIFLAR, average="macro", zero_division=0)),
                                    **d1.binary_metrics(alarm, pos_te)}
            print(f"  test={test:6s} {ad:4s} ayar={ayar} R={tur['yontemler'][ad]['R']:.2f} FAR={tur['yontemler'][ad]['FAR']:.3f}")
        turlar.append(tur)

    # ---- toplam sonuçlar
    toplam = {}
    for ad in YONTEMLER:
        k = kayit[ad]; y = np.array(k["y"]); al = np.array(k["alarm"])
        r = d1.binary_metrics(al, y == POZ)
        if not a.yuzey:
            ks = (y == "kasis")
            r["kasis_alarm_orani"] = float(al[ks].mean())
        if ad != "Eşik":
            r["makroF1"] = float(f1_score(y, k["tahmin"], labels=SINIFLAR, average="macro", zero_division=0))
            r["karisiklik"] = confusion_matrix(y, k["tahmin"], labels=SINIFLAR).tolist()
        toplam[ad] = r
    sonuc = {"pencere": int(len(D)), "siniflar": SINIFLAR, "durma_cikarildi": a.durma, "yuzey": a.yuzey,
             "sure_sn": round(time.time() - t0, 1), "toplam": toplam, "turlar": turlar}
    np.savez(os.path.join(a.out, "pencere_tahminleri.npz"), **{f"{m}__{k}": np.array(v) for m in YONTEMLER for k, v in kayit[m].items()})
    with open(os.path.join(a.out, "sonuclar.json"), "w", encoding="utf-8") as fh:
        json.dump(sonuc, fh, indent=2, ensure_ascii=False, default=float)

    # ---- ekrana özet tablo
    print("\nYöntem   R      FAR     FDR    FP    makro-F1" + ("  kasis alarm" if not a.yuzey else ""))
    for ad in YONTEMLER:
        r = toplam[ad]
        mf = f"{r['makroF1']:.3f}" if "makroF1" in r else "  -  "
        ka = f"   %{100*r['kasis_alarm_orani']:.0f}" if not a.yuzey else ""
        print(f"{ad:6s} {r['R']:.3f}  {r['FAR']:.3f}  {r['FDR']:.3f}  {r['FP']:4d}   {mf}{ka}")
    print(f"\nSüre: {sonuc['sure_sn']} sn. Ayrıntılar: {os.path.join(a.out, 'sonuclar.json')}")


if __name__ == "__main__":
    main()
