from pathlib import Path
import json, random
import pandas as pd
import numpy as np
from scipy.stats import binomtest
import matplotlib.pyplot as plt
S=Path('sources')
def read(name):return json.loads((S/(name+'.json')).read_text())
a,b=[pd.read_csv(S/f,index_col='patient').sort_index() for f in ('v1.csv','patients.csv')]
folds=read('folds')
assert folds==read('reference') and len(folds)==5
assert a.fold.equals(b.fold) and len(b)==32 and b.index.is_unique
regions=['whole','PZ','TZ']
s=pd.read_csv(S/'summary.csv',index_col='region')
for k in regions:
 for df in (a,b):
  assert set(df.index[df[k].isna()])==(set() if k=='whole' else {'prostate_18','prostate_32'})
  assert df[k].dropna().between(0,1).all()
 np.testing.assert_allclose(b[k].agg(['count','mean','std','median']),s.loc[k],atol=1e-12,rtol=0)
H=[];best=[]
for i,g in enumerate(folds,1):
 d=read(f'split_fold_{i}')
 assert sorted(d['train']+d['held']+d['val'])==list(b.index)
 assert d['held']==g==list(b.index[b.fold==i])
 assert d['val']==sorted(random.Random(42+i).sample(sorted(set(b.index)-set(g)-{'prostate_18','prostate_32'}),4))
 assert (d['seed'],d['lr'],d['epochs'],d['fold'],d['batch'])==(42+i,.0003,50,i,2)
 h=pd.DataFrame(read(f'history_fold_{i}')).assign(fold=i)
 assert list(h.epoch)==list(range(1,51)) and np.isfinite(h).all().all()
 assert h[regions].apply(lambda x:x.between(0,1)).all().all() and h.empty_PZ.between(0,4).all()
 np.testing.assert_allclose(h.score,(h.PZ+h.TZ)/2)
 H.append(h);best.append(h.loc[h.score.idxmax()])
h=pd.concat(H);h.to_csv('historique.csv',index=False)
e=pd.DataFrame(best).set_index('fold').join(b.groupby('fold')[regions].mean().add_prefix('test_'))
e.to_csv('plis.csv')
c=pd.read_csv(S/'classiques.csv',sep=';',decimal=',')
c=c[c.initialisation=='automatique'].pivot(index='cas',columns='methode',values='dice')
assert len(c)==28 and set(b.index)-set(c.index)=={'prostate_'+j for j in ['00','01','02','41']} and not c.isna().any().any()
t=b[['fold']].join(a[regions].add_prefix('V1_')).join(b[regions].add_prefix('V2_')).join((b[regions]-a[regions]).add_prefix('gain_')).join(c)
t.to_csv('comparaison_patients.csv')
rng=np.random.default_rng(42)
stats=[]
def compare(label,x,y):
 delta=(y-x).dropna().values*100
 n=len(delta);pos=sum(delta>0);neg=sum(delta<0)
 lo,hi=np.percentile(rng.choice(delta,(20000,n)).mean(axis=1),[2.5,97.5])
 stats.append(dict(test=label,n=n,base=x.loc[y.index].mean()*100,v2=y.mean()*100,gain=delta.mean(),IC_inf=lo,IC_sup=hi,plus=pos,moins=neg,p=binomtest(pos,pos+neg).pvalue))
for k in regions:compare(k,a[k],b[k])
for k in ['A','B']:compare(k,c[k],b.loc[c.index,'whole'])
r=pd.DataFrame(stats)
order=r.p.argsort().values
r.loc[order,'Holm']=np.minimum(1,np.maximum.accumulate(r.p.values[order]*np.arange(5,0,-1)))
r.to_csv('comparaisons_points.csv',index=False)
print(r.to_string(index=False));print(e.round(4).to_string());print(b.nsmallest(4,'PZ'));print(b.nsmallest(3,'whole'));print(t.nsmallest(3,'gain_whole').iloc[:,[0,1,4,7]]);print(t.loc[c.index].mean())
navy='#15324C';teal='#007E79';orange='#C76129';gray='#65768B'
plt.rcParams.update({'text.color':navy,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.grid':True,'grid.color':'#E2EAF0','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def chart(name,fig):
 fig.savefig(name+'.png',dpi=190,facecolor='white')
 plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(10,3.65))
fig.subplots_adjust(left=.05,right=.99,top=.86,bottom=.12,wspace=.25)
for j,(k,title) in enumerate(zip(regions,['Glande entière','Zone périphérique','Zone transitionnelle'])):
 z=ax[j];z.set_title(title,weight='bold',loc='left')
 for _,v in t.dropna(subset=['V1_'+k]).iterrows():
  x,y=v['V1_'+k]*100,v['V2_'+k]*100
  z.plot([1,2],[x,y],color=teal if y>x else orange,alpha=.48,lw=1.1,marker='o',ms=3)
 z.set(xlim=(.85,2.15),ylim=(-3,101),xticks=[1,2],xticklabels=['V1','V2'])
 z.grid(axis='x',visible=False)
chart('evolution',fig)
fig,ax=plt.subplots(figsize=(10,3.6));fig.subplots_adjust(left=.2,right=.965,top=.97,bottom=.16)
for i,(k,l) in enumerate(zip(['A','B','V1_whole','V2_whole'],['A · Croissance','B · Contour actif','U-Net V1','U-Net V2'])):
 v=t.loc[c.index,k]*100
 color=[gray,gray,'#4379B4',teal][i]
 ax.boxplot(v,vert=False,positions=[i],widths=.56,showfliers=False,patch_artist=True,boxprops=dict(facecolor=color+'20',edgecolor=color),medianprops=dict(color=navy,lw=2))
 ax.scatter(v,i+rng.uniform(-.16,.16,len(v)),s=18,c=color,alpha=.75,zorder=3)
 ax.text(97,i,f'{v.mean():.2f}'.replace('.',','),va='center',color=color,weight='bold')
ax.set(yticks=range(4),yticklabels=['A · Croissance','B · Contour actif','U-Net V1','U-Net V2'],xlim=(0,108),xlabel='Dice de la glande entière (%)')
ax.invert_yaxis();ax.grid(axis='y',visible=False)
chart('methodes',fig)
fig,axes=plt.subplots(5,2,figsize=(10,8.55),sharex=True)
fig.subplots_adjust(left=.095,right=.98,top=.945,bottom=.065,hspace=.25,wspace=.17)
for j,(i,g) in enumerate(h.groupby('fold')):
 l,z=axes[j];ep=e.loc[i,'epoch']
 l.plot(g.epoch,g.loss,color=navy);l.set_ylabel('Pli '+str(i),weight='bold',color=navy);l.set_ylim(0,h.loss.max()*1.06)
 for k,col in zip(['PZ','TZ','whole'],[orange,teal,'#577BC1']):
  z.plot(g.epoch,g[k]*100,color=col,lw=1.6)
 z.set(ylim=(0,100),yticks=[0,50,100])
 for q in (l,z):
  q.axvline(ep,ls='--',color=gray,lw=1)
  q.set(xlim=(1,50),xticks=[1,10,20,30,40,50])
 if j==0:
  l.set_title('Perte d’apprentissage',weight='bold',loc='left')
  z.set_title('Dice en validation interne (%)',weight='bold',loc='left')
 if j==4:
  l.set_xlabel('Époque');z.set_xlabel('Époque')
chart('courbes',fig)
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from matplotlib import font_manager
for font,w in [('R','normal'),('B','bold')]:
 pdfmetrics.registerFont(TTFont(font,font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight=w))))
p=canvas.Canvas('Rapport_Phase4.pdf',pagesize=(595,842))
p.setTitle('IRM prostatique | Évaluation de U-Net V2')
def txt(x,y,msg,size=10,font='R',color=navy):
 p.setFillColor(color);p.setFont(font,size);p.drawString(x,842-y,str(msg))
def rect(x,y,w,height,col):
 p.setFillColor(col);p.rect(x,842-y-height,w,height,fill=1,stroke=0)
def para(y,msg,size=10.4):
 for line in simpleSplit(msg,'R',size,511):
  txt(42,y,line,size);y+=size*1.5
 return y
def title(y,msg):txt(42,y,msg,13,'B',teal)
def page(i,label,main):
 if i>1:p.showPage()
 rect(0,0,595,6,teal);txt(42,39,'IRM-PROSLAB     /     PHASE 04     •     '+label,9,'B',teal)
 txt(42,82,main,21,'B')
 rect(42,793,511,1,'#D7E3EA');txt(42,813,'IRM DE LA PROSTATE     /     TASK05 PROSTATE     •     ÉVALUATION EXPLORATOIRE',8,'B',gray)
 txt(522,813,f'0{i} / 05',8,'B',gray)
def table(y,heads,rows,xs,step=25,fs=9.5):
 for j,vals in enumerate([heads]+rows):
  rect(42,y,511,step,navy if not j else ('#EAF4F4' if j%2 else '#F6F9FB'))
  for m,(x,val) in enumerate(zip(xs,vals)):
   font='B' if not j or not m else 'R'
   assert x+pdfmetrics.stringWidth(str(val),font,fs)<(xs+[555])[m+1],(val,x)
   txt(x,y+step*.5+fs*.35,val,fs,font,'white' if not j else navy)
  y+=step
def image(name,y,ht):
 p.drawImage(name+'.png',42,842-y-ht,511,ht)
def f(v):return f'{v:.2f}'.replace('.',',')
def pct(v):return f(v*100)
page(1,'RÉSULTATS HORS PLI','Segmentation de la prostate par U-Net')
para(115,'Sur les 32 patients annotés, le Dice moyen de la glande entière passe de 71,68 % à 82,65 %. Le gain le plus important concerne la zone périphérique (PZ), qui reste la région la plus difficile à segmenter.')
table(172,['Région','n','V1 (%)','V2 (%)','Écart-type V2','Médiane V2','Gain (pts)'],[[l,int(s.loc[k,'n']),pct(a[k].mean()),pct(b[k].mean()),pct(b[k].std()),pct(b[k].median()),'+'+f(r.gain[j])] for j,(k,l) in enumerate(zip(regions,['Glande entière','Périphérique','Transition (TZ)']))],[50,151,180,239,297,394,481],27,9)
para(301,'Dice 3D par patient, en pourcentage. Les écarts sont calculés avant arrondi. Les patients 18 et 32 ont une annotation globale sans distinction fiable des zones. Ils sont exclus des deux analyses zonales.',9.3)
title(353,'Évolution individuelle du Dice (%)')
image('evolution',367,187)
txt(42,571,'Une ligne par patient. Les hausses figurent en vert et les baisses en orange.',9,'R',gray)
title(614,'Une amélioration chez les 30 patients évaluables en PZ')
para(640,'En V1, 24 patients sur 30 avaient un Dice PZ nul. En V2, chaque patient présente un chevauchement positif avec la référence. Trois scores restent inférieurs à 20 % pour les cas 24, 07 et 16. Le cas 24 atteint 88,28 % pour la glande entière, mais seulement 8,01 % en PZ.')
para(726,'La qualité de la segmentation globale ne garantit donc pas la précision des contours internes. Une revue visuelle de ces trois volumes est prioritaire avant toute conclusion sur la localisation des erreurs.')
page(2,'COMPARAISONS APPARIÉES','Quatre méthodes sur les mêmes patients')
para(115,'Pour comparer les méthodes automatiques, nous excluons les quatre cas de développement des méthodes classiques (00, 01, 02 et 41). Chaque méthode est évaluée sur les 28 mêmes patients.')
image('methodes',160,184)
para(363,'Chaque point représente un patient. Les boîtes couvrent les quartiles centraux, le trait indique la médiane et les valeurs à droite donnent les moyennes. Les moustaches suivent la règle de 1,5 écart interquartile.',9)
title(423,'Gain de V2 en points de Dice')
names=['V1 · glande entière','V1 · PZ','V1 · TZ','A · croissance de régions','B · contour actif']
table(441,['Comparateur','n','Gain','IC à 95 %','Hausses','Baisses'],[[names[i],v.n,'+'+f(v.gain),f(v.IC_inf)+' à '+f(v.IC_sup),v.plus,v.moins] for i,v in enumerate(r.itertuples())],[50,202,239,305,420,490],24,9.2)
para(607,'V2 dépasse chacune des deux méthodes classiques chez 27 des 28 patients. Les trois premières lignes utilisent tous les cas admissibles à la comparaison entre réseaux. Les deux dernières concernent la glande entière sur la cohorte commune.')
title(677,'Portée statistique')
para(701,'Les intervalles percentiles reposent sur 20 000 rééchantillonnages des différences appariées par patient (graine 42). Les cinq tests des signes bilatéraux donnent p < 0,001 après correction de Holm. Ces résultats sont exploratoires. Les plis partagent des données d’apprentissage et V1 a guidé la mise au point de V2. Les intervalles ne captent pas la variabilité d’un réentraînement.',9.8)
page(3,'APPRENTISSAGE','Sélection des modèles par validation interne')
txt(42,111,'PZ',10,'B',orange);txt(81,111,'TZ',10,'B',teal);txt(122,111,'Glande entière',10,'B','#577BC1');txt(245,111,'Les pointillés marquent les époques retenues.',9,'R',gray)
image('courbes',126,437)
table(580,['Pli','Époque','Score interne','n global / zones','Glande','PZ','TZ'],[[i,int(v.epoch),pct(v.score),f"{len(folds[i-1])} / {b[b.fold==i].PZ.count()}",pct(v.test_whole),pct(v.test_PZ),pct(v.test_TZ)] for i,v in enumerate(e.itertuples(),1)],[50,86,149,248,361,438,499],21,9)
para(728,'Le score interne est la moyenne des Dice PZ et TZ de quatre patients. Les trois dernières colonnes donnent les Dice moyens hors pli (%). Le pli 4 illustre leur différence en PZ, avec 72,51 % en validation interne et 48,47 % sur les patients réservés.',9.6)
page(4,'MÉTHODES ET ANNEXE','Protocole et résultats individuels')
para(111,'Les cinq plis externes sont identiques en V1 et V2. Chaque pli V2 sépare 21 ou 22 patients pour l’apprentissage, quatre pour la validation et six ou sept pour l’évaluation. Les 16 examens sans annotation restent hors analyse. Le réseau 2D reçoit les canaux T2 et ADC sur une grille de 256 × 256 pixels.',9.6)
para(172,'V2 associe entropie croisée pondérée, Dice zonal et Dice global. Les poids proviennent des seules données d’apprentissage. Le modèle utilise un échantillonnage enrichi en PZ, des transformations spatiales et des variations d’intensité. AdamW fonctionne en FP32 avec un taux de 0,0003 et des lots de deux coupes. La meilleure moyenne zonale sur 50 époques détermine le modèle retenu.',9.6)
title(258,'Dice V2 par patient (%)')
for j in range(2):
 x=42+263*j
 for i,vals in enumerate([['Cas','Pli','Glande','PZ','TZ']]+[[pid[-2:],int(v.fold)]+[pct(v[k]) if pd.notna(v[k]) else '—' for k in regions] for pid,v in b.iloc[j*16:j*16+16].iterrows()]):
  y=274+21*i;rect(x,y,248,21,navy if i==0 else ('#EAF4F4' if i%2 else '#F6F9FB'))
  for m,(dx,val) in enumerate(zip([8,47,81,143,201],vals)):
   txt(x+dx,y+14,val,9,'B' if i==0 or m==0 else 'R','white' if i==0 else (orange if m==3 and val in ('8,01','9,18','16,64') else navy))
para(653,'Les tirets signalent les zones non évaluables. Les trois Dice PZ inférieurs à 20 % apparaissent en orange.',9)
title(695,'Traçabilité et limites')
para(718,'Sources utilisées : Results_V2.zip, patients.csv de V1 et bilan_v2.csv de l’évaluation classique. Les 250 lignes d’historique, les affectations et les statistiques agrégées ont été contrôlées. Les masques et les poids ne figurent pas dans cette archive. Une validation externe indépendante reste nécessaire.',9.6)
page(5,'REVUE QUALITATIVE','Ce que révèlent les contours sur cinq coupes')
para(111,'Pour chaque cas, la coupe axiale choisie maximise la surface de la zone périphérique (PZ) de référence. Le cyan délimite la PZ, l’orange la zone transitionnelle (TZ). Les indices de coupe commencent à zéro. Le tableau présente les Dice 3D du volume entier, en pourcentage.',10)
examples={'02':11,'07':14,'16':12,'24':13,'34':4}
rows=[]
for case,z in examples.items():
 v=t.loc['prostate_'+case]
 rows.append([case,int(v.fold),z]+[pct(v[k]) for k in ['V1_PZ','V2_PZ','V2_TZ','V2_whole']])
table(168,['Cas','Pli','Coupe','PZ V1','PZ V2','TZ V2','Glande V2'],rows,[53,102,151,223,303,381,459],23,9.5)
title(340,'02 et 34  /  Deux zones à nouveau distinctes')
para(364,'Sur ces deux coupes, V1 dessine essentiellement une seule région orange. V2 retrouve une bande périphérique continue autour de la TZ. Pour le cas 02, cette bande reste un peu moins épaisse que la référence au bas de l’image. Pour le cas 34, V2 restitue la forme en U de la PZ, avec un léger décalage de la limite interne.',10)
title(450,'07 et 16  /  Deux erreurs de sens opposé')
para(474,'Pour le cas 07, la TZ prédite par V2 dépasse largement le contour orange de référence, surtout vers le bas de l’image. La PZ se réduit à un petit fragment. Pour le cas 16, V2 couvre davantage de tissu que V1, mais la TZ reste incomplète, avec un bord très irrégulier. La bande cyan de référence ne se distingue pas dans la prédiction V2 sur cette coupe.',10)
title(561,'24  /  Une limite externe plausible masque une erreur interne')
para(585,'La PZ de référence forme un croissant continu sous la TZ. V2 ne conserve que deux segments minces sur les côtés. Le Dice de la glande passe de 88,11 % à 88,28 %, tandis que celui de la TZ recule de 89,13 % à 82,41 %. Un bon score global peut donc coexister avec une mauvaise séparation des zones.',10)
rect(42,665,511,2,teal)
title(692,'Limites de cette lecture')
para(716,'Ces exemples réunissent deux cas favorables et les trois plus faibles Dice PZ de V2. Ils illustrent des types d’erreurs sans en estimer la fréquence. Une coupe ne permet pas de conclure à l’absence d’une zone dans tout le volume. Cette revue porte sur les cinq montages fournis, sans nouvelle mesure des masques.',9.7)
p.save()
