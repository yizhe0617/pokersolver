/* ═══════════════════════════════════════════════════════════════════════════
   SLAB·LAB 唯讀展示版(GitHub Pages 等靜態主機用)
   沒有 slab serve 後端時,攔截 fetch("/api…"),改從 demo/*.json 讀預先解好的結果。
   - 啟用條件:網址不是 localhost / 127.0.0.1,或網址帶 ?demo。
   - 資料由 scripts/export_demo.py 產生:demo/spots.json(清單)+ demo/<id>.json(樹節點,
     發牌後子樹拆成 shards 按需載入)。
   - 必須在 app.js 之前載入(app.js 一載入就會 ping 引擎)。
   ═══════════════════════════════════════════════════════════════════════════ */
"use strict";
(() => {
  const qs = new URLSearchParams(location.search);
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  if (local && !qs.has("demo")) return;
  window.SLAB_DEMO = true;

  const realFetch = window.fetch.bind(window);
  const getJSON = async url => {
    const r = await realFetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
  };

  const D = {
    spots: null,        // demo/spots.json
    selected: null,     // 目前選中的 spot(展示版選單)
    data: null,         // 已載入的 spot:{result, hands, shards, nodes}
    dataId: null,
    loadedShards: new Set(),
    cur: [],            // 「引擎」游標(history)
  };
  const spotsReady = getJSON("demo/spots.json").then(s => (D.spots = s));

  async function loadSpot(sp) {
    if (D.dataId === sp.id) return;
    D.data = await getJSON(`demo/${sp.id}.json`);
    D.dataId = sp.id;
    D.loadedShards = new Set();
  }

  async function ensureNode(hist) {
    const nodes = D.data.nodes;
    // 發牌後子樹在 shard 檔:沿路徑找到所屬 shard 就載入
    for (let k = 1; k <= hist.length; k++) {
      const pre = hist.slice(0, k).join(",");
      const file = D.data.shards && D.data.shards[pre];
      if (file && !D.loadedShards.has(file)) {
        Object.assign(nodes, await getJSON(`demo/${file}`));
        D.loadedShards.add(file);
      }
    }
    const n = nodes[hist.join(",")];
    if (!n) throw new Error("展示版沒有收錄這個節點(只收錄部分發牌)");
    return n;
  }

  const ok = result => ({ ok: true, result });
  const err = error => ({ ok: false, error });
  const NO_LOCK = "展示版不支援鎖定重解;請在本機執行 slab serve 使用完整功能";

  async function handleApi(req) {
    switch (req.cmd) {
      case "ping": return ok("pong");
      case "estimate_gpu": return err("展示版沒有 GPU");
      case "lock": case "unlock": return err(NO_LOCK);
    }
    if (!D.data) return err("尚未載入牌局");
    switch (req.cmd) {
      case "reset": D.cur = []; return ok((await ensureNode([])).node);
      case "navigate": {
        const n = await ensureNode(req.history || []);
        D.cur = [...(req.history || [])];
        return ok(n.node);
      }
      case "node": return ok((await ensureNode(D.cur)).node);
      case "strategy": {
        const n = await ensureNode(D.cur);
        if (!n.strategy) return err("非決策節點");
        return ok({ ...n.strategy, hands: D.data.hands[n.strategy.player] });
      }
      case "values": {
        const n = await ensureNode(D.cur);
        const v = n.values && n.values[req.player];
        if (!v) return err("此節點無 values");
        return ok({ ...v, hands: D.data.hands[req.player] });
      }
    }
    return err(`展示版不支援指令 ${req.cmd}`);
  }

  const sameBoard = (a, b) => (a || "").toLowerCase() === (b || "").toLowerCase();
  async function handleSolve(body) {
    await spotsReady;
    const spot = body.spot || {};
    const sp = D.selected && sameBoard(D.selected.spot.flop, spot.flop) &&
      sameBoard(D.selected.spot.turn, spot.turn) && sameBoard(D.selected.spot.river, spot.river)
      ? D.selected
      : D.spots.find(s => sameBoard(s.spot.flop, spot.flop) &&
          sameBoard(s.spot.turn, spot.turn) && sameBoard(s.spot.river, spot.river));
    if (!sp) return err("展示版只能載入預先解好的牌局:請從左上「展示牌局」選一個。");
    await loadSpot(sp);
    D.cur = [];
    return ok("started");
  }

  const reply = obj => new Response(JSON.stringify(obj), {
    status: 200, headers: { "Content-Type": "application/json" },
  });

  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input.url;
    const path = url.replace(location.origin, "");
    if (!path.startsWith("/api")) return realFetch(input, init);
    const body = init && init.body ? JSON.parse(init.body) : {};
    try {
      if (path === "/api") return reply(await handleApi(body));
      if (path === "/api/solve") return reply(await handleSolve(body));
      if (path === "/api/resolve") return reply(err(NO_LOCK));
      if (path === "/api/status") {
        return reply(D.data
          ? { phase: "done", iter: 0, total: 0, gpu: false, result: D.data.result }
          : { phase: "idle" });
      }
      if (path === "/api/preflop") return realFetch("demo/charts.json");
    } catch (e) {
      return reply(err(e.message));
    }
    return reply(err("unknown endpoint"));
  };

  /* ── 展示牌局選單(插在左欄最上面)── */
  const LINES = {
    bb3bet: ["fold", "fold", "fold", "raise", "fold", "3bet", "call"],
  };

  function applySpot(sp) {
    D.selected = sp;
    const s = sp.spot;
    // 翻前行動 → 座位、OOP/IP 名稱(沿用 app.js 的狀態機)
    const line = (typeof QUICK_LINES !== "undefined" && QUICK_LINES[sp.quick]) || LINES[sp.quick];
    if (line) {
      S.pre = newPre();
      for (const act of line) {
        const opts = preActions();
        const pick = opts.find(o => o.act === act) || opts[0];
        preApply(pick, false);
        if (S.pre.done) break;
      }
      renderPre();
    }
    // 其餘欄位以匯出時的 spot 為準
    const set = (id, v) => { const e = document.getElementById(id); if (e) e.value = v ?? ""; };
    set("oopRange", s.oop_range); set("ipRange", s.ip_range);
    set("pot", s.pot); set("stack", s.stack);
    set("betSizes", s.bet_sizes); set("raiseSizes", s.raise_sizes);
    set("turnDonk", s.turn_donk); set("riverDonk", s.river_donk);
    set("iters", s.iterations);
    const bb = document.getElementById("bbReadout");
    if (bb) bb.textContent = `底池 ${(s.pot / 2).toFixed(1)}bb · 有效後手 ${(s.stack / 2).toFixed(1)}bb(1 籌碼 = 0.5bb)`;
    S.board = [s.flop.slice(0, 2), s.flop.slice(2, 4), s.flop.slice(4, 6), s.turn, s.river]
      .filter(Boolean).map(c => cardIdx(c[0].toUpperCase(), c[1].toLowerCase()));
    renderBoardPicker();
    document.querySelectorAll(".demo-spot").forEach(b =>
      b.classList.toggle("active", b.dataset.id === sp.id));
    document.getElementById("btnSolve").click(); // 直接載入結果
  }

  /* 發牌選單:只有收錄的牌可點,其餘反灰 */
  function patchRunoutModal() {
    window.openRunoutModal = function (n) {
      if (!n || !n.is_chance) return;
      $("runoutModalTitle").textContent =
        (n.board_idx.length === 3 ? "選擇轉牌 TURN" : "選擇河牌 RIVER") + " — 展示版只收錄亮著的牌";
      const used = new Set(n.board_idx);
      const have = i => {
        const k = [...n.history, i].join(",");
        return !!(D.data && ((D.data.shards && D.data.shards[k]) || D.data.nodes[k]));
      };
      buildCardGrid($("runoutModalGrid"), () => false, i => used.has(i) || !have(i), async i => {
        $("runoutModal").hidden = true;
        await gotoHistory([...n.history, i]);
      });
      $("runoutModal").hidden = false;
    };
  }

  function buildPicker() {
    document.body.classList.add("demo");
    patchRunoutModal();
    const rail = document.getElementById("spotRail");
    const panel = document.createElement("section");
    panel.className = "panel demo-panel";
    panel.innerHTML =
      '<h3 class="panel-label">展示牌局 <span class="en">DEMO</span></h3>' +
      '<div class="hint">這是唯讀展示版,結果是預先在本機解好的。可以點樹、看策略和 EV,' +
      '但不能改設定重解;完整功能請下載後執行 <code>slab serve</code>。</div>' +
      '<div class="demo-list" id="demoList">讀取中…</div>';
    rail.insertBefore(panel, rail.children[1]);
    const solveBtn = document.getElementById("btnSolve");
    solveBtn.textContent = "▶ 載入結果";
    spotsReady.then(spots => {
      const list = document.getElementById("demoList");
      list.innerHTML = "";
      spots.forEach(sp => {
        const b = document.createElement("button");
        b.className = "demo-spot";
        b.dataset.id = sp.id;
        b.innerHTML = `<b>${sp.name}</b><span>${sp.desc}</span>`;
        b.addEventListener("click", () => applySpot(sp));
        list.appendChild(b);
      });
      setEngine("idle", "展示版 · 選一個牌局");
      applySpot(spots[0]);
    }).catch(e => {
      document.getElementById("demoList").textContent = "讀取展示資料失敗:" + e.message;
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", buildPicker);
  else buildPicker();
})();
