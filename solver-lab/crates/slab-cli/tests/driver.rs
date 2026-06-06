//! M4-A 驗收:**測試 driver(模擬 pokersolver)** 以子進程啟動 `slab`,送 JSON spot、收 JSON 解,
//! 與 M1 oracle 解(E2 river spot,逐位元交叉驗證過的 ground truth)一致。
//!
//! 🔒 **隔離鐵律驗證**:本檔(模擬消費端)**全程不 import pokersolver**、不被 pokersolver import;
//! 僅以子進程 + stdin/stdout JSON 與 `slab` 互動 → 證明進程邊界乾淨。

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};

fn spawn() -> (Child, ChildStdin, BufReader<std::process::ChildStdout>) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_slab"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn slab binary");
    let stdin = child.stdin.take().unwrap();
    let reader = BufReader::new(child.stdout.take().unwrap());
    (child, stdin, reader)
}

fn req(
    stdin: &mut ChildStdin,
    reader: &mut BufReader<std::process::ChildStdout>,
    line: &str,
) -> serde_json::Value {
    writeln!(stdin, "{line}").unwrap();
    stdin.flush().unwrap();
    let mut resp = String::new();
    reader.read_line(&mut resp).expect("read response");
    serde_json::from_str(&resp).unwrap_or_else(|e| panic!("bad JSON response '{resp}': {e}"))
}

#[test]
fn driver_e2_river_oracle_roundtrip() {
    // E2 river spot(flop Td9d6h / turn Qc / river 2c;pot 200 / stack 900;bet 60%,e,a + raise 2.5x;river donk 50%)。
    // oracle ground truth(2000 迭代,逐位元交叉驗證過):exploitability 0.003013、EV_OOP −7.226583、167/246 手、
    //   root [Check, Bet(120), AllIn(900)]。
    let (mut child, mut si, mut ro) = spawn();

    // ping
    let p = req(&mut si, &mut ro, r#"{"cmd":"ping"}"#);
    assert_eq!(p["ok"], true);
    assert_eq!(p["result"], "pong");

    // solve
    let solve = r#"{"cmd":"solve",
        "oop_range":"66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s",
        "ip_range":"QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+",
        "flop":"Td9d6h","turn":"Qc","river":"2c","pot":200,"stack":900,
        "bet_sizes":"60%, e, a","raise_sizes":"2.5x","river_donk":"50%",
        "initial_state":"river","iterations":2000}"#;
    let r = req(&mut si, &mut ro, &solve.replace('\n', " "));
    assert_eq!(r["ok"], true, "solve failed: {r}");
    let res = &r["result"];
    assert_eq!(res["num_oop_hands"], 167, "OOP 手牌數");
    assert_eq!(res["num_ip_hands"], 246, "IP 手牌數");
    let expl = res["exploitability"].as_f64().unwrap();
    assert!(expl < 1.0, "exploitability {expl} 應 < pot*0.005=1.0");
    let ev_oop = res["game_value_oop"].as_f64().unwrap();
    let ev_ip = res["game_value_ip"].as_f64().unwrap();
    assert!((ev_oop - (-7.226583)).abs() < 1.0, "EV_OOP slab={ev_oop} oracle=-7.226583");
    assert!((ev_ip - 7.226583).abs() < 1.0, "EV_IP slab={ev_ip} oracle=7.226583");
    assert!((ev_oop + ev_ip).abs() < 0.05, "EV 應零和");
    let acts = res["root_actions"].as_array().unwrap();
    assert_eq!(acts.len(), 3, "root 動作數");
    assert_eq!(acts[0]["kind"], "check");
    assert_eq!(acts[1]["kind"], "bet");
    assert_eq!(acts[1]["amount"], 120);
    assert_eq!(acts[2]["kind"], "allin");

    // navigate root → Bet(120)(action index 1)→ IP 節點
    let n = req(&mut si, &mut ro, r#"{"cmd":"navigate","history":[1]}"#);
    assert_eq!(n["ok"], true, "navigate failed: {n}");
    assert_eq!(n["result"]["current_player"], 1, "Bet 後應 IP 行動");
    let nav_acts = n["result"]["available_actions"].as_array().unwrap();
    assert_eq!(nav_acts[0]["kind"], "fold", "IP 面對 bet 首動作應 fold");

    // values(IP)at this node — 逐手 EV + equity
    let v = req(&mut si, &mut ro, r#"{"cmd":"values","player":1}"#);
    assert_eq!(v["ok"], true, "values failed: {v}");
    assert_eq!(v["result"]["num_hands"], 246);
    let ev = v["result"]["ev"].as_array().unwrap();
    let eq = v["result"]["equity"].as_array().unwrap();
    assert_eq!(ev.len(), 246);
    assert_eq!(eq.len(), 246);
    // equity 在 [0,1]
    assert!(eq.iter().all(|x| {
        let e = x.as_f64().unwrap();
        (-0.001..=1.001).contains(&e)
    }));

    // strategy at IP node
    let s = req(&mut si, &mut ro, r#"{"cmd":"strategy"}"#);
    assert_eq!(s["ok"], true);
    assert_eq!(s["result"]["player"], 1);

    // reset 回 root
    let rst = req(&mut si, &mut ro, r#"{"cmd":"reset"}"#);
    assert_eq!(rst["ok"], true);
    assert_eq!(rst["result"]["current_player"], 0, "reset 後應回 OOP root");

    // 收尾
    writeln!(si, "quit").unwrap();
    drop(si);
    child.wait().unwrap();
}

#[test]
fn driver_error_handling() {
    // 錯誤指令不應殺掉常駐服務:送非法 JSON → 收 error;再送 ping → 仍正常。
    let (mut child, mut si, mut ro) = spawn();
    let bad = req(&mut si, &mut ro, r#"{"cmd":"navigate","history":[0]}"#); // 尚未 solve
    assert_eq!(bad["ok"], false, "未 solve 的 navigate 應回 error");
    let p = req(&mut si, &mut ro, r#"{"cmd":"ping"}"#);
    assert_eq!(p["ok"], true, "error 後服務應仍存活");
    let junk = req(&mut si, &mut ro, r#"not json"#);
    assert_eq!(junk["ok"], false, "非法 JSON 應回 error");
    let p2 = req(&mut si, &mut ro, r#"{"cmd":"ping"}"#);
    assert_eq!(p2["ok"], true);
    writeln!(si, "quit").unwrap();
    drop(si);
    child.wait().unwrap();
}
