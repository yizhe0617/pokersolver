import fitz, cv2, numpy as np, json, re
RANKS="AKQJT98765432"
def label(r,c):
    if r==c: return RANKS[r]*2
    if r<c: return RANKS[r]+RANKS[c]+"s"
    return RANKS[c]+RANKS[r]+"o"
PAL_NAMES=["fold","green","red","blue"]
PAL=np.array([(251,251,251),(45,162,44),(238,80,85),(55,60,215)],dtype=np.float32)
POS={"UTG","UTG+1","UTG+2","Lojack","Hijack","Cutoff","Button","Small Blind","Big Blind","LJ","HJ","CO","BTN","SB","BB"}
def spot_type(h):
    h=h.lower()
    if "raise first in" in h: return "RFI"
    if "facing rfi" in h: return "facing"
    if "vs 3bet" in h: return "vs3bet"
    return "other"
def act_name(cn, spot, sb):
    if cn=="fold": return "fold"
    if spot=="RFI":
        if sb: return {"green":"limp","red":"raise","blue":"raise_bluff"}[cn]
        return {"green":"limp","red":"raise","blue":"raise"}[cn]
    if spot=="facing": return {"green":"call","red":"3bet_value","blue":"3bet_bluff"}[cn]
    if spot=="vs3bet": return {"green":"call","red":"4bet_value","blue":"4bet_bluff"}[cn]
    return cn
def rowsort(items,ykey,xkey):  # cluster into rows by y gap then sort each row by x
    items=sorted(items,key=ykey); rows=[]
    for it in items:
        if rows and abs(ykey(it)-ykey(rows[-1][-1]))<120: rows[-1].append(it)
        else: rows.append([it])
    return [it for row in rows for it in sorted(row,key=xkey)]
def classify(cellpx):
    p=cellpx.reshape(-1,3).astype(np.float32)
    keep=p.max(axis=1)>90
    if keep.sum()>5: p=p[keep]
    d2=((p[:,None,:]-PAL[None,:,:])**2).sum(2)
    return PAL_NAMES[np.bincount(d2.argmin(1),minlength=4).argmax()]
TITLE_FIX={"p14_g41":"BTN vs SB/BB 3bet","p14_g619":"SB Limp vs BB Raise","p14_g1204":"SB RFI vs BB 3bet"}
d=fitz.open('preflop_charts/pokercoaching_full.pdf'); SC=3.0
out={"meta":{"source":"PokerCoaching free full-preflop-charts.pdf","table":"9-handed (full ring)","stack":"100bb + ante (適用 ~50bb+)","sizes":"IP: open 2.5bb / 3bet 3x / 4bet 2.5x ; OOP: open 3.5bb / 3bet 3.5x / 4bet 2.75x","note":"simplified single-action-per-hand (not mixed-frequency); CV auto-extracted"},"nodes":{}}
miss=0
for pi in range(2,14):
    pg=d[pi]; pix=pg.get_pixmap(matrix=fitz.Matrix(SC,SC))
    img=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)[:,:,:3].copy()
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY); th=(gray<190).astype(np.uint8)*255
    dil=cv2.dilate(th,cv2.getStructuringElement(cv2.MORPH_RECT,(9,9)),iterations=2)
    cnts,_=cv2.findContours(dil,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    bx=[cv2.boundingRect(c) for c in cnts]; bx=[b for b in bx if b[2]>150 and b[3]>150 and 0.5<b[2]/b[3]<1.5]
    grids=rowsort(bx,lambda b:b[1],lambda b:b[0])
    header=pg.get_text().strip().split("\n")[0]; spot=spot_type(header)
    # title spans
    tspans=[]
    for bl in pg.get_text("dict")["blocks"]:
        for ln in bl.get("lines",[]):
            t=" ".join(s["text"] for s in ln["spans"]).strip()
            x0,y0,x1,y1=[v*SC for v in ln["bbox"]]
            istitle = ("vs" in t.lower()) or (t in POS)
            if istitle and t!=header and "first in" not in t.lower() and "facing rfi" not in t.lower():
                tspans.append((t,(x0+x1)/2,(y0+y1)/2))
    titles=rowsort(tspans,lambda s:s[2],lambda s:s[1])
    use_zip = len(titles)==len(grids)
    for gi,(x,y,w,h) in enumerate(grids):
        if use_zip: title=titles[gi][0]
        else:
            cand=[(abs(tc-(x+w/2)),t) for (t,tc,tcy) in titles if abs(tcy-(y+h/2))<400 and (x-30)<tc<(x+w+30)]
            title=min(cand)[1] if cand else None
        if title is None: miss+=1; title=f"p{pi+1}_g{int(x)}"
        # p14(最末頁)三格標題與格線距離過遠 → spatial 配對失敗,以 fallback 鍵手動補正
        title=TITLE_FIX.get(title,title)
        sb = spot=="RFI" and ("Small Blind" in title or title=="SB")
        g=min(w,h); cs=g/13.0; cells={}
        for r in range(13):
            for c in range(13):
                x0=int(x+c*cs+cs*0.18);x1=int(x+(c+1)*cs-cs*0.18)
                y0=int(y+r*cs+cs*0.18);y1=int(y+(r+1)*cs-cs*0.18)
                cells[label(r,c)]=act_name(classify(img[y0:y1,x0:x1]),spot,sb)
        key=re.sub(r'[^A-Za-z0-9]+','_',title).strip('_')
        if spot=="RFI" and "vs" not in title: key+="_RFI"
        if key in out["nodes"]: key+=f"_{pi+1}_{gi}"
        out["nodes"][key]={"page":pi+1,"spot":spot,"title":title,"actions":cells}
# utf-8 + ensure_ascii=False:meta 含中文;Windows 預設 cp950 會寫壞(serde/瀏覽器都要 UTF-8)
json.dump(out,open('preflop_charts/charts.json','w',encoding='utf-8'),ensure_ascii=False,separators=(',',':'))
print("nodes:",len(out["nodes"]),"| title-miss:",miss)
