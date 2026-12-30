import json, numpy as np, pandas as pd
OUT="./"
A=json.load(open("s_ana/sonuclar.json")); Dm=json.load(open("s_durma/sonuclar.json")); Y=json.load(open("s_yuzey/sonuclar.json"))
S=json.load(open("istatistik.json")); D1=json.load(open("d1_surus/sonuclar.json"))
M=["Eşik","ELM","SVM","RF","KNN"]
f=lambda v,n=3: f"{v:.{n}f}".replace(".",",")
pc=lambda v: f"\\%{100*v:.0f}"
def f1b(r): return 2*r["TP"]/(2*r["TP"]+r["FP"]+r["FN"])
def w(name,s): open(OUT+name,"w").write(s); print("---",name); print(s)
# ana sonuç
rows=[]
for m in M:
    r=A["toplam"][m]; ci=S["s_ana"]["ci"][m]
    mf=f(r["makroF1"]) if "makroF1" in r else "--"
    rows.append(f"{m} & {r['TP']} & {r['FP']} & {r['FN']} & {r['TN']} & {f(r['R'])} & {f(r['FAR'])} \\scriptsize[{f(ci['FAR'][0])}; {f(ci['FAR'][1])}] & {f(r['FDR'])} & {f(f1b(r))} & {mf} & {pc(r['kasis_alarm_orani'])} \\\\")
w("ana_sonuc.tex","\n".join(rows))
# göreli azalma
e=A["toplam"]["Eşik"]
w("azalma.tex","\n".join(f"{m}: FP {e['FP']}->{A['toplam'][m]['FP']} = %{100*(1-A['toplam'][m]['FP']/e['FP']):.1f} ; FAR %{100*(1-A['toplam'][m]['FAR']/e['FAR']):.1f}" for m in M[1:]))
# araç bazında
rows=[]
for t,lab in zip(A["turlar"],["Araç 1","Araç 2","Araç 3"]):
    cells=[]
    for m in M:
        v=t["yontemler"][m]; cells.append(f"{f(v['R'],2)} / {f(v['FAR'],3)}")
    rows.append(f"{lab} ({t['n_test']}) & "+" & ".join(cells)+" \\\\")
w("arac_bazli.tex","\n".join(rows))
# seçilen ayarlar
def ay(m,v):
    a=v["ayar"]
    if m=="Eşik": return f"$\\tau={f(a['tau'],2)}$"
    if m=="ELM": return f"$L={a['n_hidden']}$, $\\lambda={a['lam']:g}$"
    if m=="SVM": return f"$C={a['C']}$"
    if m=="KNN": return f"$k={a['k']}$"
    return "sabit"
rows=[]
for t,lab in zip(A["turlar"],["Araç 1","Araç 2","Araç 3"]):
    rows.append(f"{lab} & "+" & ".join(ay(m,t["yontemler"][m])+(f" ({f(t['yontemler'][m]['ic_makroF1'],2)})" if m in ['ELM','SVM','KNN'] else "") for m in M)+" \\\\")
w("secilen_ayarlar.tex","\n".join(rows))
# durma
rows=[]
for m in M:
    r=Dm["toplam"][m]; mf=f(r["makroF1"]) if "makroF1" in r else "--"
    rows.append(f"{m} & {f(r['R'])} & {f(r['FAR'])} & {r['FP']} & {mf} & {pc(r['kasis_alarm_orani'])} \\\\")
w("durma.tex","\n".join(rows))
# yüzey
rows=[]
for m in M:
    r=Y["toplam"][m]; ci=S["s_yuzey"]["ci"][m]; mf=f(r["makroF1"]) if "makroF1" in r else "--"
    rows.append(f"{m} & {f(r['R'])} & {f(r['FAR'])} \\scriptsize[{f(ci['FAR'][0])}; {f(ci['FAR'][1])}] & {f(r['FDR'])} & {r['FP']} & {mf} \\\\")
w("yuzey.tex","\n".join(rows))
# mcnemar
def pfmt(p):
    if p<1e-100: return "$<10^{-100}$"
    if p<1e-3:
        e=int(np.floor(np.log10(p))); m_=p/10**e; return f"${f(m_,1)}\\times10^{{{e}}}$"
    return f(p,3)
rows=[]
for x in S["s_ana"]["mcnemar_esik"]+S["s_ana"]["mcnemar_ml"]:
    xd=[y for y in S["s_durma"]["mcnemar_esik"]+S["s_durma"]["mcnemar_ml"] if y["a"]==x["a"] and y["b"]==x["b"]][0]
    rows.append(f"{x['a']} -- {x['b']} & {x['a_dogru_b_yanlis']} & {x['a_yanlis_b_dogru']} & {pfmt(x['p_holm'])} & {pfmt(xd['p_holm'])} \\\\")
w("mcnemar.tex","\n".join(rows))
# deney 1
e1=D1["toplam"]["esik"]; r1=D1["toplam"]["rf"]; e2=A["toplam"]["Eşik"]; r2=A["toplam"]["RF"]
w("deney1.tex",f"""Eşik & {f(e1['R'])} & {f(e1['FAR'])} & {e1['FP']} & -- & {f(e2['R'])} & {f(e2['FAR'])} & {e2['FP']} & -- \\\\
RF & {f(r1['R'])} & {f(r1['FAR'])} & {r1['FP']} & {f(D1['toplam']['rf_macroF1'])} & {f(r2['R'])} & {f(r2['FAR'])} & {r2['FP']} & {f(r2['makroF1'])} \\\\""")
# özellik önemi
imp=list(D1["feature_importance"].items())[:8]
w("ozellik_onem.tex","\n".join(f"{i+1} & \\texttt{{{k.replace('_','\\_')}}} & {f(v,3)} \\\\" for i,(k,v) in enumerate(imp)))
# sınıf sayıları
P=pd.read_csv("s_ana/pencereler.csv")
ct=pd.crosstab(P.run,P.y)
print(ct); print(pd.crosstab(P.y,P.surface))
print("kasis R/F per fold esik:",[ (t['test']) for t in A['turlar']])
print({m:A['toplam'][m]['kasis_alarm_orani'] for m in M})
print("bloklar",{d:S[d]["bloklar"] for d in S})
