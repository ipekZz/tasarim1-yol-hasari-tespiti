import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import deney1 as d1
OUT="./"
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif"],"mathtext.fontset":"stix",
    "font.size":10,"axes.titlesize":10,"axes.labelsize":10,"legend.fontsize":9,"xtick.labelsize":9,"ytick.labelsize":9,
    "axes.spines.top":False,"axes.spines.right":False,"savefig.bbox":"tight","pdf.fonttype":42})
M=["Eşik","ELM","SVM","RF","KNN"]; ML={"Eşik":"Eşik","ELM":"ELM","SVM":"SVM","RF":"RF","KNN":"KNN"}
C={"Eşik":"#8C8C8C","ELM":"#C9822B","SVM":"#4F7CAC","RF":"#2E5E3E","KNN":"#8E4F8E"}
SC={"normal":"#E8EEF6","orta":"#F3F0E2","bozuk":"#F6DCD6","kasis":"#DCEBDC"}
A=json.load(open("s_ana/sonuclar.json")); Dm=json.load(open("s_durma/sonuclar.json")); Y=json.load(open("s_yuzey/sonuclar.json"))
S=json.load(open("istatistik.json"))
W=6.3
from matplotlib.ticker import FuncFormatter
VF=FuncFormatter(lambda v,p: (f"{v:g}").replace(".",","))
_save=plt.Figure.savefig
def _sv(self,*a,**k):
    for ax in self.axes:
        for axis in (ax.xaxis,ax.yaxis):
            if axis.get_scale()=="linear" and type(axis.get_major_formatter()).__name__=="ScalarFormatter": axis.set_major_formatter(VF)
    return _save(self,*a,**k)
plt.Figure.savefig=_sv

# 1) örnek sinyal: üç sınıftan aynı ölçekte kesitler
from matplotlib.ticker import FuncFormatter
r=d1.load_run("data","pvs1"); az=d1.lowpass(r[d1.ACC].values)[:,2]; lb=r.lbl.values; sp=r.speed.values; FS=100
def bul(c,vmin,L):
    for s in range(20000,len(r)-L,50):
        if (lb[s:s+L]==c).all() and sp[s:s+L].min()>vmin: return s
    raise SystemExit(c)
fig,axs=plt.subplots(1,3,figsize=(W,2.3),sharey=True)
for ax,(c,vmin,L,t) in zip(axs,[("normal",30,600,"(a) Normal"),("bozuk",10,600,"(b) Bozuk"),("kasis",5,250,"(c) Kasis")]):
    s=bul(c,vmin,L); e=s+600 if c!="kasis" else s+600
    if c=="kasis": s=max(0,s-175); e=s+600
    tt=(np.arange(s,e)-s)/FS; z=az[s:e]-az[s:e].mean(); Lb=lb[s:e]
    st=0
    for i in range(1,len(Lb)+1):
        if i==len(Lb) or Lb[i]!=Lb[st]:
            ax.axvspan(tt[st],tt[min(i,len(Lb)-1)],color=SC[Lb[st]],lw=0); st=i
    ax.plot(tt,z,color="#1F2A44",lw=0.6); ax.set_xlim(0,6); ax.set_title(t+f", {sp[s:e].mean():.0f} km/sa",loc="left")
    ax.set_xlabel("Zaman (sn)")
    ax.plot([0.3,1.6],[-6.3,-6.3],color="k",lw=2)
axs[0].set_ylabel(r"$a_z$ (m/s$^2$)"); axs[0].set_ylim(-7.2,7.2); axs[0].text(1.75,-6.3,"1,3 sn",va="center",fontsize=8)
fig.legend(handles=[Patch(color=SC[k],label=k+" etiketi") for k in ["normal","orta","bozuk","kasis"]],loc="lower center",ncol=4,bbox_to_anchor=(0.5,-0.06),frameon=False)
fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig(OUT+"ornek_sinyal.pdf"); plt.close()

# 2) kutu grafiği
P=pd.read_csv("s_ana/pencereler.csv"); P["arac"]=P.run.map(lambda n:f"Araç {(int(n[3:])-1)//3+1}")
fig,ax=plt.subplots(figsize=(W,2.9))
cls=["normal","bozuk","kasis"]; cc={"normal":"#9FB7D6","bozuk":"#D98C7A","kasis":"#8DBF8D"}
pos=[];data=[];cols=[]
for i,a in enumerate(["Araç 1","Araç 2","Araç 3"]):
    for j,c in enumerate(cls):
        pos.append(i*4+j); data.append(P[(P.arac==a)&(P.y==c)].acc_z_maxabs.values); cols.append(cc[c])
b=ax.boxplot(data,positions=pos,widths=0.75,showfliers=False,patch_artist=True,medianprops=dict(color="k",lw=1))
for p,c in zip(b["boxes"],cols): p.set_facecolor(c); p.set_edgecolor("#333"); p.set_linewidth(0.7)
ax.set_xticks([1,5,9]); ax.set_xticklabels(["Araç 1 (3 sürüş)","Araç 2 (1 sürüş)","Araç 3 (1 sürüş)"])
ax.set_ylabel(r"$a_{z,\max}$ (m/s$^2$)")
for t,lab in zip(A["turlar"],["Araç 1","Araç 2","Araç 3"]): pass
ax.legend(handles=[Patch(facecolor=cc[c],edgecolor="#333",label=c) for c in cls],loc="upper left",ncol=3,frameon=False)
fig.savefig(OUT+"kutu_amax.pdf"); plt.close()

# 3) ana sonuç
T=A["toplam"]; ci=S["s_ana"]["ci"]
fig,(a1,a2)=plt.subplots(1,2,figsize=(W,2.6))
fp=[T[m]["FP"] for m in M]; a1.bar(M,fp,color=[C[m] for m in M])
for i,v in enumerate(fp): a1.text(i,v+15,str(v),ha="center",fontsize=9)
a1.set_ylabel("Yanlış alarm sayısı (FP)"); a1.set_title("(a) Yanlış alarm sayısı",loc="left"); a1.set_ylim(0,1050)
far=np.array([T[m]["FAR"] for m in M]); lo=far-np.array([ci[m]["FAR"][0] for m in M]); hi=np.array([ci[m]["FAR"][1] for m in M])-far
a2.bar(M,far*100,color=[C[m] for m in M],yerr=[lo*100,hi*100],capsize=3,error_kw=dict(lw=0.8))
a2.set_yscale("log"); a2.set_ylabel("FAR (%, log ölçek)"); a2.set_title("(b) Yanlış alarm oranı ve %95 GA",loc="left")
for i,v in enumerate(far): a2.text(i,v*100*1.9,f"{v*100:.1f}".replace(".",","),ha="center",fontsize=9)
a2.set_ylim(0.3,60)
fig.tight_layout(); fig.savefig(OUT+"ana_sonuc.pdf"); plt.close()

# 4) araç bazlı
fig,(a1,a2)=plt.subplots(1,2,figsize=(W,2.7))
x=np.arange(3); w=0.16
for i,m in enumerate(M):
    R=[t["yontemler"][m]["R"] for t in A["turlar"]]; F=[t["yontemler"][m]["FAR"] for t in A["turlar"]]
    a1.bar(x+(i-2)*w,R,w,color=C[m],label=m); a2.bar(x+(i-2)*w,np.array(F)*100,w,color=C[m],label=m)
a1.axhline(0.9,ls="--",lw=0.8,color="k"); a1.set_ylim(0.4,1.02); a1.set_ylabel("Yakalama oranı (R)")
a2.set_yscale("log"); a2.set_ylabel("FAR (%, log ölçek)")
for a,t in [(a1,"(a) Yakalama oranı"),(a2,"(b) Yanlış alarm oranı")]:
    a.set_xticks(x); a.set_xticklabels(["Araç 1","Araç 2","Araç 3"]); a.set_title(t,loc="left")
a1.legend(ncol=5,loc="lower center",bbox_to_anchor=(1.1,-0.38),frameon=False)
fig.tight_layout(); fig.savefig(OUT+"arac_bazli.pdf"); plt.close()

# 5) karışıklık matrisleri
lab=["normal","bozuk","kasis"]
for m in ["ELM","SVM","RF","KNN"]:
    cm=np.array(T[m]["karisiklik"]); rn=cm/cm.sum(1,keepdims=True)
    fig,ax=plt.subplots(figsize=(2.75,2.45))
    ax.imshow(rn,cmap="Blues",vmin=0,vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j,i,f"{cm[i,j]}\n(%{rn[i,j]*100:.0f})",ha="center",va="center",fontsize=8.5,color="white" if rn[i,j]>0.6 else "black")
    ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(lab); ax.set_yticklabels(lab)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    for s in ax.spines.values(): s.set_visible(False)
    fig.savefig(OUT+f"karisiklik_{m}.pdf"); plt.close()

# 6) yüzey
T2=Y["toplam"]; ci2=S["s_yuzey"]["ci"]
fig,ax=plt.subplots(figsize=(W,2.5))
far=np.array([T2[m]["FAR"] for m in M]); lo=far-np.array([ci2[m]["FAR"][0] for m in M]); hi=np.array([ci2[m]["FAR"][1] for m in M])-far
ax.barh(M[::-1],far[::-1],color=[C[m] for m in M[::-1]],xerr=[lo[::-1],hi[::-1]],capsize=3,error_kw=dict(lw=0.8))
for i,m in enumerate(M[::-1]):
    v=T2[m]["FAR"]; mf=T2[m].get("makroF1"); s=f"{v:.2f}".replace(".",",")+(f"   (makro-F1 {mf:.2f})".replace(".",",") if mf else "")
    ax.text(min(ci2[m]["FAR"][1],1)+0.03,i,s,va="center",fontsize=9)
ax.set_xlim(0,1.45); ax.set_xticks([0,0.25,0.5,0.75,1.0]); ax.set_xlabel("Yanlış alarm oranı (FAR) ve %95 GA")
fig.savefig(OUT+"yuzey_far.pdf"); plt.close()
print("ok")
