<#
.SYNOPSIS
    跑全部(或篩選的)oracle harness,印出 ground-truth 黃金值,供更新 slab gate 的 const。
    (M1-H fixtures 收編;清單見 ../docs/oracle-gates.md)

.DESCRIPTION
    oracle = postflop-solver(AGPL 參考,clone 於 repo 外;harness 不入 repo)。
    本腳本逐一 `cargo run --example slab_<name>`(同 ../docs/oracle-gates.md §1 的共用環境),
    把每支 harness 的 stdout 收集後印出。要更新某 gate 的 golden:跑本腳本(或 -Filter 單跑)→
    把新值貼進對應 gate 的 const 區(game.rs)→ cargo test 確認。

    **不修改任何檔案**;只跑 oracle、印輸出。

.PARAMETER OracleManifest
    oracle crate 的 Cargo.toml 路徑。預設指向 _refs clone;若 clone 在他處,改這個。

.PARAMETER Filter
    只跑 example 名含此子字串者(如 'm4_4'、'bunching'、'e2')。預設全跑。

.PARAMETER Skip4Fold
    跳過 slab_m2a_4fold_flop_bunching(very heavy,joint C(49,8)≈3.6GB,需 ~4GB 空閒記憶體)。

.EXAMPLE
    ./regen-oracle-goldens.ps1 -Filter m4_4
    ./regen-oracle-goldens.ps1 -Skip4Fold
#>
param(
    [string]$OracleManifest = "C:\pokersolver\_refs\postflop-solver\Cargo.toml",
    [string]$Filter = "",
    [switch]$Skip4Fold
)

$ErrorActionPreference = "Stop"

# 全部 oracle harness(= _refs/postflop-solver/examples/slab_*.rs)。對應 gate 見 ../docs/oracle-gates.md §2。
$harnesses = @(
    "slab_e2_river",                  # #1  e2_oracle_river
    "slab_e2_turn",                   # #20 e2_oracle_turn
    "slab_e3_flop",                   # #15 e3_oracle_flop
    "slab_m2d_river_bunching",        # #7  m2d_oracle_river_bunching
    "slab_m2b2_turn_bunching",        # #8  m2b2_oracle_turn_bunching
    "slab_m2b2_flop_bunching",        # #9  m2b2_oracle_flop_bunching
    "slab_m2a_3fold_flop_bunching",   # #10 m2a_oracle_3fold
    "slab_m2a_4fold_flop_bunching",   # #11 m2a_oracle_4fold (VERY HEAVY ~4GB)
    "slab_eq_flop_nobunch",           #     eq 對照(無 bunching)
    "slab_eq_flop_bunching",          # #12 eq_oracle_flop_bunching
    "slab_eq_turn_bunching",          # #13 eq_oracle_turn_bunching
    "slab_eq_mono_flop_bunching",     # #14 eq_oracle_mono_flop_bunching
    "slab_x2_mono_flop",              # #16 x2_oracle_mono_flop
    "slab_x2_turn_river_iso",         # #19 x2_oracle_turn_river_iso
    "slab_m4_2_navigation",           # #2  m4_2_oracle_navigation
    "slab_m4_3_iso_navigation",       # #17 m4_3_oracle_iso_navigation
    "slab_m4_3b_bunching_iso",        # #18 m4_3b_oracle_bunching_iso
    "slab_m4_4_chance_ev",            # #3  m4_4_oracle_chance_ev
    "slab_m4_4_allin_chance_ip"       # #5  m4_4_oracle_allin_chain_ip
)

if (-not (Test-Path $OracleManifest)) {
    Write-Error "找不到 oracle manifest:$OracleManifest(改 -OracleManifest 指向你的 _refs clone)"
    exit 1
}

# 共用環境(見 ../docs/oracle-gates.md §1)。
$env:RUSTFLAGS = "-A dangerous_implicit_autorefs"

$toRun = $harnesses
if ($Filter -ne "") { $toRun = $toRun | Where-Object { $_ -like "*$Filter*" } }
if ($Skip4Fold)     { $toRun = $toRun | Where-Object { $_ -ne "slab_m2a_4fold_flop_bunching" } }

Write-Host "== regen oracle goldens ==" -ForegroundColor Cyan
Write-Host "manifest: $OracleManifest"
Write-Host ("harnesses: {0}" -f ($toRun -join ", "))
Write-Host ""

foreach ($ex in $toRun) {
    if ($ex -eq "slab_m2a_4fold_flop_bunching") {
        Write-Host "[$ex] VERY HEAVY(joint C(49,8)≈3.6GB,需 ~4GB 空閒記憶體)..." -ForegroundColor Yellow
    }
    Write-Host "----- $ex -----" -ForegroundColor Green
    cargo run --release --no-default-features --features rayon `
        --example $ex --manifest-path $OracleManifest
    if (-not $?) { Write-Warning "[$ex] 執行失敗(見上)" }
    Write-Host ""
}

Write-Host "== done。把上面各 harness 的黃金值更新進對應 gate 的 const(game.rs),見 ../docs/oracle-gates.md §4 ==" -ForegroundColor Cyan
