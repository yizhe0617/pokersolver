import fitz, cv2, numpy as np
RANKS="AKQJT98765432"
def label(r,c):
    if r==c: return RANKS[r]*2
    if r<c: return RANKS[r]+RANKS[c]+"s"
    return RANKS[c]+RANKS[r]+"o"
def combos(l): return 6 if len(l)==2 else (4 if l.endswith("s") else 12)
# palette (RGB) calibrated from page-9 kmeans
PAL={"fold":(251,251,251),"call":(45,162,44),"4bet_value":(238,80,85),"4bet_bluff":(55,60,215)}
PNAMES=list(PAL); PCOL=np.array([PAL[k] for k in PNAMES],dtype=np.float32)
DOT={"fold":(220,220,220),"call":(0,180,0),"4bet_value":(255,0,0),"4bet_bluff":(0,0,255)}
d=fitz.open('preflop_charts/pokercoaching_full.pdf'); SC=3.0; pg=d[8]
pix=pg.get_pixmap(matrix=fitz.Matrix(SC,SC))
img=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3].copy()
gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
th=(gray<190).astype(np.uint8)*255
dil=cv2.dilate(th,cv2.getStructuringElement(cv2.MORPH_RECT,(9,9)),iterations=2)
cnts,_=cv2.findContours(dil,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
boxes=[cv2.boundingRect(c) for c in cnts]
boxes=[b for b in boxes if b[2]>180 and b[3]>180 and 0.5<b[2]/b[3]<1.4]
boxes.sort(key=lambda b:(0 if b[1]<650 else 1,b[0]))
names=["UTGvsUTG+1","UTGvsUTG+2","UTGvsLJ","UTGvsHJ","UTGvsCO/BTN","UTGvsSB/BB"]
vis=img.copy()
def classify(cellpx):
    p=cellpx.reshape(-1,3).astype(np.float32)
    keep=p.max(axis=1)>90          # drop dark text/border pixels
    p=p[keep] if keep.sum()>5 else p
    d2=((p[:,None,:]-PCOL[None,:,:])**2).sum(2)   # nearest palette per pixel
    votes=np.bincount(d2.argmin(1),minlength=len(PNAMES))
    return PNAMES[votes.argmax()]
for gi,(x,y,w,h) in enumerate(boxes):
    g=min(w,h); cs=g/13.0; agg={k:0 for k in PNAMES}
    for r in range(13):
        for c in range(13):
            x0=int(x+c*cs+cs*0.18);x1=int(x+(c+1)*cs-cs*0.18)
            y0=int(y+r*cs+cs*0.18);y1=int(y+(r+1)*cs-cs*0.18)
            act=classify(img[y0:y1,x0:x1]); agg[act]+=combos(label(r,c))
            cv2.circle(vis,(int(x+(c+0.5)*cs),int(y+(r+0.5)*cs)),5,DOT[act][::-1],-1)
    nm=names[gi] if gi<len(names) else f"g{gi}"
    tot=sum(agg.values())
    print(f"{nm:13s} "+" ".join(f"{k}={100*agg[k]/tot:4.1f}%" for k in PNAMES))
cv2.imwrite('preflop_charts/multi_overlay.png',cv2.cvtColor(vis,cv2.COLOR_RGB2BGR))
print("wrote multi_overlay.png")
