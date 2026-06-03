# weights/ — 放 YOLO 權重

把訓練好的 YOLO 權重檔放這裡命名為 **`best.pt`**,`python main.py --stream` 就會**自動載入**:

```
weights/best.pt
```

> `*.pt` 已被 `.gitignore` 忽略,所以權重檔不會進 git(只保留這個資料夾與說明)。

## 權重解析優先順序(高 → 低)

1. `--weights <路徑>`(指令參數,最高優先)
2. `config.yaml` 的 `yolo.weights`
3. **`weights/best.pt`(本資料夾,丟檔即用)**
4. `../runs/{n8real_cp,n8real,n8cards}/weights/best.pt`(訓練輸出,相對 repo)

## 用法

```bash
# 丟 best.pt 進本資料夾後直接跑
python main.py --stream

# 或指定任意路徑
python main.py --stream --weights D:/somewhere/best.pt
```

模型的類別名稱已烤進 `.pt`(`model.names`),**推論不需要額外的 classes.txt**。
偵測→solver 的完整介面規格見 [`../docs/detect_solver_interface.md`](../docs/detect_solver_interface.md)。
