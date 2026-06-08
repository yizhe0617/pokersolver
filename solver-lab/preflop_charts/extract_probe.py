import fitz, re, collections
LABELS=set()
R="AKQJT98765432"
for i,a in enumerate(R):
    for j,b in enumerate(R):
        if i==j: LABELS.add(a+b)
        elif i<j: LABELS.add(a+b+"s")
        else: LABELS.add(b+a+"o")
d=fitz.open('preflop_charts/pokercoaching_full.pdf')
pg=d[2]  # page 3 (RFI), 0-indexed
SC=3.0
pix=pg.get_pixmap(matrix=fitz.Matrix(SC,SC))
import struct
def px(x,y):
    x=max(0,min(pix.width-1,int(x))); y=max(0,min(pix.height-1,int(y)))
    o=(y*pix.width+x)*pix.n
    return (pix.samples[o],pix.samples[o+1],pix.samples[o+2])
spans=[]
for b in pg.get_text("dict")["blocks"]:
    for l in b.get("lines",[]):
        for s in l["spans"]:
            t=s["text"].strip()
            if t in LABELS:
                x=(s["bbox"][0]+s["bbox"][2])/2*SC
                y=(s["bbox"][1]+s["bbox"][3])/2*SC
                spans.append((t,x,y))
print("hand-label spans on page3:",len(spans),"(expect ~169 x 8 charts =",169*8,")")
# cluster into charts by coarse grid: 4 cols x 2 rows
xs=sorted(set(round(x/ (pix.width/4)) for _,x,y in spans))
# sample color at each label center, classify colored vs near-white by saturation
def sat(rgb):
    r,g,b=rgb; mx=max(rgb); mn=min(rgb); return 0 if mx==0 else (mx-mn)/mx
# pick the UTG chart = leftmost-topmost cluster
xmin=min(x for _,x,y in spans); ymin=min(y for _,x,y in spans)
utg=[(t,x,y) for t,x,y in spans if x<xmin+pix.width/4*0.9 and y<ymin+pix.height/2*0.85]
print("UTG-ish cell count:",len(utg))
# sample fill: median color of small box offset from text (text is dark; fill is around)
def cellcolor(x,y):
    cols=[px(x+dx,y+dy) for dx in (-9,-6,6,9) for dy in (-9,-6,6,9)]
    # mode by brightness bucket
    return tuple(sorted(c)[len(c)//2] for c in zip(*cols))
raise_hands=[]
for t,x,y in utg:
    c=cellcolor(x,y); s=sat(c); br=max(c)
    if s>0.18 or (br<200 and s>0.10):  # colored = raise
        raise_hands.append(t)
print("UTG RFI raise (sampled):",len(raise_hands),"hands")
print(sorted(raise_hands))
