import fitz, cv2, numpy as np, sys
PAGE=int(sys.argv[1]) if len(sys.argv)>1 else 3   # 1-indexed
SC=3.0
d=fitz.open('preflop_charts/pokercoaching_full.pdf')
pg=d[PAGE-1]; pix=pg.get_pixmap(matrix=fitz.Matrix(SC,SC))
img=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3].copy()
gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
# dark gridlines -> binary; dilate to fill each 13x13 block into one blob
th=(gray<180).astype(np.uint8)*255
k=cv2.getStructuringElement(cv2.MORPH_RECT,(9,9))
dil=cv2.dilate(th,k,iterations=2)
cnts,_=cv2.findContours(dil,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
boxes=[]
for c in cnts:
    x,y,w,h=cv2.boundingRect(c)
    if w>180 and h>180 and 0.75<w/h<1.3:
        boxes.append((x,y,w,h))
boxes.sort(key=lambda b:(round(b[1]/120),b[0]))  # row then col
print(f"page {PAGE}: detected {len(boxes)} square grids")
for i,(x,y,w,h) in enumerate(boxes): print(f"  grid{i}: x={x} y={y} w={w} h={h}")
vis=img.copy()
for i,(x,y,w,h) in enumerate(boxes):
    cv2.rectangle(vis,(x,y),(x+w,y+h),(255,0,0),4)
    cv2.putText(vis,str(i),(x+5,y+40),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,255),3)
cv2.imwrite(f'preflop_charts/detect_p{PAGE}.png',cv2.cvtColor(vis,cv2.COLOR_RGB2BGR))
print("wrote detect_p%d.png"%PAGE)
