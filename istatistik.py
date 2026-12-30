import numpy as np, pandas as pd, json, itertools
from scipy.stats import binomtest
M=["Eşik","ELM","SVM","RF","KNN"]
def yukle(d, poz="bozuk"):
    P=pd.read_csv(f"{d}/pencereler.csv"); z=np.load(f"{d}/pencere_tahminleri.npz",allow_pickle=True)
    araclar=list(dict.fromkeys(P.run.map(lambda n:f"arac{(int(n[3:])-1)//3+1}")))
    P["arac"]=P.run.map(lambda n:f"arac{(int(n[3:])-1)//3+1}")
    order=pd.concat([P[P.arac==a] for a in araclar])
    y=z["Eşik__y"].astype(str); assert (y==order.y.values).all()
    A={m:z[f"{m}__alarm"].astype(bool) for m in M}
    return order.reset_index(drop=True), y==poz, A
def holm(p):
    p=np.array(p); o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for i,j in enumerate(o):
        run=max(run,(m-i)*p[j]); adj[j]=min(1,run)
    return adj
def mcnemar(a,b,pos):
    ca,cb=(a==pos),(b==pos); n01=int(np.sum(ca&~cb)); n10=int(np.sum(~ca&cb))
    p=binomtest(n01,n01+n10,0.5).pvalue if n01+n10 else 1.0
    return n01,n10,p
def blok_boot(O,pos,A,B=1000,L=50,seed=0):
    rng=np.random.default_rng(seed)
    bloklar=[]
    for r,g in O.groupby("run",sort=False):
        idx=g.index.values
        for s in range(0,len(idx),L): bloklar.append(idx[s:s+L])
    nb=len(bloklar); out={m:{"FAR":[],"R":[]} for m in M}; dif={m:[] for m in M[1:]}
    for _ in range(B):
        sel=np.concatenate([bloklar[i] for i in rng.integers(0,nb,nb)])
        p=pos[sel]
        for m in M:
            a=A[m][sel]; far=np.sum(a&~p)/np.sum(~p); r=np.sum(a&p)/np.sum(p)
            out[m]["FAR"].append(far); out[m]["R"].append(r)
        for m in M[1:]: dif[m].append(out[m]["FAR"][-1]-out["Eşik"]["FAR"][-1])
    q=lambda v:[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
    return {m:{k:q(v) for k,v in out[m].items()} for m in M}, {m:q(v) for m,v in dif.items()}, nb
res={}
for d in ["s_ana","s_durma","s_yuzey"]:
    O,pos,A=yukle(d)
    ci,dif,nb=blok_boot(O,pos,A)
    fam1=[(m,"Eşik") for m in M[1:]]; fam2=list(itertools.combinations(M[1:],2))
    t1=[mcnemar(A[a],A[b],pos)+(a,b) for a,b in fam1]; t2=[mcnemar(A[a],A[b],pos)+(a,b) for a,b in fam2]
    h1=holm([t[2] for t in t1]); h2=holm([t[2] for t in t2])
    res[d]={"n":int(len(O)),"bloklar":nb,"ci":ci,"far_fark_ci":dif,
            "mcnemar_esik":[dict(a=t[3],b=t[4],a_dogru_b_yanlis=t[0],a_yanlis_b_dogru=t[1],p=t[2],p_holm=float(h)) for t,h in zip(t1,h1)],
            "mcnemar_ml":[dict(a=t[3],b=t[4],a_dogru_b_yanlis=t[0],a_yanlis_b_dogru=t[1],p=t[2],p_holm=float(h)) for t,h in zip(t2,h2)]}
    print("=====",d,len(O),"pencere",nb,"blok")
    for m in M: print(f"  {m:5s} FAR GA {ci[m]['FAR'][0]:.3f}-{ci[m]['FAR'][1]:.3f}  R GA {ci[m]['R'][0]:.3f}-{ci[m]['R'][1]:.3f}")
    for m in M[1:]: print(f"  ΔFAR {m}-Eşik GA {dif[m][0]:.3f}..{dif[m][1]:.3f}")
    for x in res[d]["mcnemar_esik"]+res[d]["mcnemar_ml"]: print(f"  {x['a']:4s} vs {x['b']:4s} n01={x['a_dogru_b_yanlis']:5d} n10={x['a_yanlis_b_dogru']:5d} p={x['p']:.2e} holm={x['p_holm']:.2e}")
json.dump(res,open("istatistik.json","w"),indent=1,ensure_ascii=False)
