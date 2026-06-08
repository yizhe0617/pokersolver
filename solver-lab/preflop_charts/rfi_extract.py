import fitz, cv2, numpy as np
RANKS="AKQJT98765432"
def label(r,c):
    if r==c: return RANKS[r]*2
    if r<c: return RANKS[r]+RANKS[c]+"s"
    return RANKS[c]+RANKS[r]+"o"
def combos(l): return 6 if len(l)==2 else (4 if l.endswith("s") else 12)
d=fitz.open('preflop_charts/pokercoaching_full.pdf')
SC=3.0; pg=d[2]; pix=pg.get_pixmap(matrix=fitz.Matrix(SC,SC))
img=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3].copy()
gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
th=(gray<190).astype(np.uint8)*255
dil=cv2.dilate(th,cv2.getStructuringElement(cv2.MORPH_RECT,(9,9)),iterations=2)
cnts,_=cv2.findContours(dil,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
boxes=[]
for c in cnts:
    x,y,w,h=cv2.boundingRect(c)
    if w>180 and h>180 and 0.5<w/h<1.4: boxes.append((x,y,w,h))
boxes.sort(key=lambda b:(0 if b[1]<650 else 1, b[0]))
names=["UTG","UTG+1","UTG+2","LJ","HJ","CO","BTN","SB"]
hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
vis=img.copy()
for gi,(x,y,w,h) in enumerate(boxes):
    g=min(w,h); cs=g/13.0; rais=0; tot=0
    for r in range(13):
        for c in range(13):
            x0=int(x+c*cs+cs*0.22); x1=int(x+(c+1)*cs-cs*0.22)
            y0=int(y+r*cs+cs*0.22); y1=int(y+(r+1)*cs-cs*0.22)
            cell=hsv[y0:y1,x0:x1].reshape(-1,3)
            s=float(np.median(cell[:,1]))
            lab=label(r,c); n=combos(lab); tot+=n
            israise = s>55
            if israise:
                rais+=n
                cv2.circle(vis,(int(x+(c+0.5)*cs),int(y+(r+0.5)*cs)),5,(0,0,255),-1)
    nm=names[gi] if gi<len(names) else f"g{gi}"
    print(f"{nm:6s} raise={100*rais/tot:4.1f}%")
cv2.imwrite('preflop_charts/rfi_overlay.png',cv2.cvtColor(vis,cv2.COLOR_RGB2BGR))
print("wrote rfi_overlay.png (red dot = classified raise)")
