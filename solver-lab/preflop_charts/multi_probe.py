import fitz, cv2, numpy as np
d=fitz.open('preflop_charts/pokercoaching_full.pdf'); SC=3.0; pg=d[8] # page9
pix=pg.get_pixmap(matrix=fitz.Matrix(SC,SC))
img=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3].copy()
gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
th=(gray<190).astype(np.uint8)*255
dil=cv2.dilate(th,cv2.getStructuringElement(cv2.MORPH_RECT,(9,9)),iterations=2)
cnts,_=cv2.findContours(dil,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
boxes=[(cv2.boundingRect(c)) for c in cnts]
boxes=[b for b in boxes if b[2]>180 and b[3]>180 and 0.5<b[2]/b[3]<1.4]
boxes.sort(key=lambda b:(0 if b[1]<650 else 1, b[0]))
print("grids on page9:",len(boxes))
# collect all cell median colors (RGB) across all grids
cells=[]
for (x,y,w,h) in boxes:
    g=min(w,h); cs=g/13.0
    for r in range(13):
        for c in range(13):
            x0=int(x+c*cs+cs*0.25);x1=int(x+(c+1)*cs-cs*0.25)
            y0=int(y+r*cs+cs*0.25);y1=int(y+(r+1)*cs-cs*0.25)
            cell=img[y0:y1,x0:x1].reshape(-1,3)
            cells.append(np.median(cell,axis=0))
cells=np.array(cells,dtype=np.float32)
# k-means into 5 clusters to find palette
K=5
crit=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,20,1.0)
_,labels,centers=cv2.kmeans(cells,K,None,crit,5,cv2.KMEANS_PP_CENTERS)
counts=np.bincount(labels.flatten(),minlength=K)
print("palette clusters (RGB / count / %):")
for i in range(K):
    r,gg,b=centers[i]
    print(f"  c{i}: RGB({r:3.0f},{gg:3.0f},{b:3.0f})  n={counts[i]:4d} ({100*counts[i]/len(cells):4.1f}%)")
