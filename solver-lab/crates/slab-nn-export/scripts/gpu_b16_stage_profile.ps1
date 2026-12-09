param(
    [string]$ArtifactRoot = (Join-Path $PSScriptRoot "..\..\..\data\scratch_gpu_b16_stage_profile_20260723"),
    [ValidateRange(16, 32)][int]$BatchSize = 16,
    [ValidateRange(1, 64)][int]$TopologyCount = 4,
    [ValidateRange(1, 4096)][int]$Records = 64,
    [ValidateRange(1, 30)][int]$HostSleepMs = 15,
    [ValidateSet("off", "on")][string]$WorkspaceReuseMode = "off",
    [ValidateRange(0, 100)][double]$MinimumImprovementPercent = 3.0,
    [ValidateRange(-100, 100)][double]$MaxCudaWaveRegressionPercent = 1.0,
    [switch]$SkipProfileOff,
    [string]$BaselineSummaryPath,
    [string]$ExpectedBaselineSha256,
    [ValidateRange(1, 30)][int]$ExpectedBaselineSleepMs,
    [string]$RebuildSummaryPath,
    [string]$RunPrefix = "scratch_gpu_b16_stage_profile",
    [string]$SummaryStem = "gpu_b16_stage_profile_20260723",
    [switch]$SelfTest
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$testName = "gpu_v2_b16_stage_profile"
$profilePrefixMarker = "scratch_gpu_b"
$canaryJson = Join-Path $repo "data\turn_train_forward_v2_gpu_canary256.json"

if ($BatchSize -notin @(16, 32)) {
    throw "Only B16 or B32 is allowed in this runner"
}
if ($ArtifactRoot.ToLowerInvariant().IndexOf("${profilePrefixMarker}${BatchSize}") -lt 0) {
    throw "ArtifactRoot must remain scratch-only and contain ${profilePrefixMarker}${BatchSize}"
}
if ($RunPrefix.ToLowerInvariant().IndexOf("${profilePrefixMarker}${BatchSize}") -lt 0) {
    throw "RunPrefix must contain ${profilePrefixMarker}${BatchSize}"
}
if ($Records -ne $BatchSize * $TopologyCount) { throw "Records must equal BatchSize * TopologyCount" }
if ($SkipProfileOff -and [string]::IsNullOrWhiteSpace($BaselineSummaryPath)) {
    throw "-BaselineSummaryPath is required when -SkipProfileOff is used"
}
if ($SkipProfileOff -and -not (Test-Path -LiteralPath $BaselineSummaryPath)) {
    throw "baseline summary not found: $BaselineSummaryPath"
}
New-Item -ItemType Directory -Force -Path $ArtifactRoot | Out-Null
$eventQueryProviders = @("Display", "nvlddmkm")
$eventQueryIds = @(4101)
$eventScanPatterns = @("CUDA error", "cudaError", "TDR", "nvlddmkm", "4101", "device[- ]lost", "timeout", "timed out")
$vramLimitMiB = 13042
$vramBaselineSamples = 5
$vramStableRangeMiB = 16

function Get-GpuMemoryUsedMiB {
    $rows = @(& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null)
    if ($LASTEXITCODE -ne 0 -or $rows.Count -ne 1) {
        throw "nvidia-smi memory.used query failed or returned $($rows.Count) GPU rows"
    }
    $value = 0
    if (-not [int]::TryParse(([string]$rows[0]).Trim(), [Globalization.NumberStyles]::Integer, [Globalization.CultureInfo]::InvariantCulture, [ref]$value)) {
        throw "nvidia-smi memory.used was not an integer: $rows"
    }
    return $value
}

function Get-VramBaseline {
    $samples = @()
    for ($i = 0; $i -lt $vramBaselineSamples; $i++) {
        $samples += Get-GpuMemoryUsedMiB
        if ($i + 1 -lt $vramBaselineSamples) { Start-Sleep -Milliseconds 100 }
    }
    $min = ($samples | Measure-Object -Minimum).Minimum
    $max = ($samples | Measure-Object -Maximum).Maximum
    if (($max - $min) -gt $vramStableRangeMiB) {
        throw "VRAM baseline was not stable: min=$min max=$max range=$($max - $min) MiB"
    }
    [ordered]@{
        samples_mib = @($samples)
        sample_count = $samples.Count
        min_mib = $min
        max_mib = $max
        mean_mib = ($samples | Measure-Object -Average).Average
        stable = $true
    }
}

function Stop-SpawnedProcessTree([System.Diagnostics.Process]$Process) {
    if ($null -ne $Process -and -not $Process.HasExited) {
        & taskkill.exe /PID $Process.Id /T /F 2>$null | Out-Null
        $Process.WaitForExit()
    }
}

function Find-TdrEvents($Events) {
    @($Events | ForEach-Object {
        $provider = [string]$_.ProviderName
        $id = [int]$_.Id
        $message = [string]$_.Message
        if ($provider -match "Display|nvlddmkm" -or $id -eq 4101 -or $message -match "(?i)TDR|device[- ]lost|timeout|timed out") {
            [ordered]@{
                time_created = $_.TimeCreated.ToUniversalTime().ToString("o")
                provider = $provider
                id = $id
                message = $message
            }
        }
    })
}

function Get-TdrEventEvidence([DateTime]$StartUtc, [DateTime]$EndUtc, [scriptblock]$EventSource) {
    $query = [ordered]@{
        log_name = "System"
        providers = $eventQueryProviders
        event_ids = $eventQueryIds
        start_utc = $StartUtc.ToString("o")
        end_utc = $EndUtc.ToString("o")
        condition = "ProviderName contains Display/nvlddmkm OR Id=4101 OR message contains TDR/device-lost/timeout"
    }
    try {
        $events = if ($null -ne $EventSource) {
            @(& $EventSource $StartUtc $EndUtc)
        } else {
            @(Get-WinEvent -FilterHashtable @{ LogName = "System"; StartTime = $StartUtc; EndTime = $EndUtc } -ErrorAction Stop)
        }
        $matches = @(Find-TdrEvents $events)
        [ordered]@{
            status = if ($matches.Count -eq 0) { "clean" } else { "hit" }
            query = $query
            queried_event_count = $events.Count
            matched_events = $matches
            error = $null
        }
    } catch {
        $errorMessage = $_.Exception.Message
        if ($errorMessage -match "(?i)No events were found that match the specified selection criteria") {
            return [ordered]@{
                status = "clean"
                query = $query
                queried_event_count = 0
                matched_events = @()
                error = $null
            }
        }
        [ordered]@{
            status = "unknown"
            query = $query
            queried_event_count = $null
            matched_events = @()
            error = $errorMessage
        }
    }
}

function Scan-RunnerLog([string]$Path) {
    $hits = @()
    $lineNumber = 0
    foreach ($line in @(Get-Content -LiteralPath $Path)) {
        $lineNumber += 1
        foreach ($pattern in $eventScanPatterns) {
            if ($line -match $pattern) {
                $hits += [ordered]@{ line = $lineNumber; pattern = $pattern; text = $line }
            }
        }
    }
    [ordered]@{ patterns = $eventScanPatterns; hits = $hits; clean = $hits.Count -eq 0 }
}

function Get-BinPathFromProfileJson([string]$ProfileJsonPath) {
    if ([string]::IsNullOrWhiteSpace($ProfileJsonPath)) { return $null }
    return $ProfileJsonPath -replace "\.profile\.json$", ".bin"
}

function Get-BinRecordHashes([string]$Path) {
    $recordBytes = 5572 * 4
    if ([string]::IsNullOrWhiteSpace($Path) -or -not (Test-Path -LiteralPath $Path)) {
        return [ordered]@{ status = "unknown"; reason = "bin path missing"; record_count = 0; record_hashes = @() }
    }
    try {
        $bytes = [IO.File]::ReadAllBytes($Path)
        if ($bytes.Length % $recordBytes -ne 0) {
            return [ordered]@{ status = "fail"; reason = "bin length is not a whole record count"; record_count = 0; record_hashes = @() }
        }
        $sha = [Security.Cryptography.SHA256]::Create()
        $hashes = @()
        for ($offset = 0; $offset -lt $bytes.Length; $offset += $recordBytes) {
            $record = New-Object byte[] $recordBytes
            [Array]::Copy($bytes, $offset, $record, 0, $recordBytes)
            $hashes += ([BitConverter]::ToString($sha.ComputeHash($record)).Replace("-", "").ToLowerInvariant())
        }
        return [ordered]@{ status = "pass"; reason = $null; record_count = $hashes.Count; record_hashes = $hashes }
    } catch {
        return [ordered]@{ status = "unknown"; reason = $_.Exception.Message; record_count = 0; record_hashes = @() }
    }
}

function Compare-HashArrays([object[]]$Left, [object[]]$Right) {
    if ($null -eq $Left -or $null -eq $Right -or $Left.Count -eq 0 -or $Right.Count -eq 0) {
        return [ordered]@{ status = "unknown"; equal = $false; reason = "hash data missing" }
    }
    if ($Left.Count -ne $Right.Count) {
        return [ordered]@{ status = "fail"; equal = $false; reason = "hash count mismatch" }
    }
    $equal = ((@($Left | ForEach-Object { [string]$_ }) -join "|") -eq (@($Right | ForEach-Object { [string]$_ }) -join "|"))
    [ordered]@{ status = if ($equal) { "pass" } else { "fail" }; equal = $equal; reason = if ($equal) { $null } else { "hash mismatch" } }
}

function Compare-FullBinHashes([object[]]$Baseline, [object[]]$Candidate, [string]$Expected) {
    if ($null -eq $Baseline -or $null -eq $Candidate -or $Baseline.Count -eq 0 -or $Candidate.Count -eq 0) {
        return [ordered]@{ status = "unknown"; equal = $false; reason = "full bin SHA data missing" }
    }
    $equal = (@($Baseline | ForEach-Object { [string]$_ } | Where-Object { $_ -ne $Expected }).Count -eq 0 -and
        @($Candidate | ForEach-Object { [string]$_ } | Where-Object { $_ -ne $Expected }).Count -eq 0)
    [ordered]@{ status = if ($equal) { "pass" } else { "fail" }; equal = $equal; reason = if ($equal) { $null } else { "full bin SHA mismatch" } }
}

function Get-TopologyRecordMap($ProfileJson, $BinRecordEvidence) {
    if ($null -eq $ProfileJson -or $null -eq $BinRecordEvidence -or $BinRecordEvidence.status -ne "pass") {
        return [ordered]@{ status = "unknown"; reason = "profile or bin record hashes missing"; map = [ordered]@{}; topologies = @() }
    }
    $batchSize = [int]$ProfileJson.profile_parameters.batch_size
    $map = [ordered]@{}
    foreach ($batch in @($ProfileJson.batches)) {
        $topology = [string]$batch.topology_hash
        $start = [int]$batch.batch * $batchSize
        if ([string]::IsNullOrWhiteSpace($topology) -or $map.Contains($topology) -or [int]$batch.actual_slots -ne $batchSize -or $start + $batchSize -gt $BinRecordEvidence.record_count) {
            return [ordered]@{ status = "unknown"; reason = "topology map or bin record range incomplete"; map = [ordered]@{}; topologies = @() }
        }
        $map[$topology] = @($BinRecordEvidence.record_hashes | Select-Object -Skip $start -First $batchSize)
    }
    [ordered]@{ status = "pass"; reason = $null; map = $map; topologies = @($map.Keys) }
}

function Compare-TopologyOverlap($BaselineMap, $CandidateMap, [int]$PrefixSize) {
    if ($null -eq $BaselineMap -or $null -eq $CandidateMap -or $BaselineMap.status -ne "pass" -or $CandidateMap.status -ne "pass") {
        return [ordered]@{ status = "unknown"; equal = $false; overlap_topologies = @(); overlap_count = 0; nonoverlap_baseline = @(); nonoverlap_candidate = @(); reason = "topology map missing" }
    }
    $overlap = @($BaselineMap.topologies | Where-Object { $CandidateMap.map.Contains([string]$_) })
    $nonoverlapBaseline = @($BaselineMap.topologies | Where-Object { -not $CandidateMap.map.Contains([string]$_) })
    $nonoverlapCandidate = @($CandidateMap.topologies | Where-Object { -not $BaselineMap.map.Contains([string]$_) })
    if ($overlap.Count -eq 0) {
        return [ordered]@{ status = "unknown"; equal = $false; overlap_topologies = @(); overlap_count = 0; nonoverlap_baseline = $nonoverlapBaseline; nonoverlap_candidate = $nonoverlapCandidate; reason = "no overlapping topology" }
    }
    $equal = $true
    foreach ($topology in $overlap) {
        $left = @($BaselineMap.map[[string]$topology] | Select-Object -First $PrefixSize)
        $right = @($CandidateMap.map[[string]$topology] | Select-Object -First $PrefixSize)
        $equal = $equal -and (Compare-HashArrays $left $right).equal
    }
    [ordered]@{ status = if ($equal) { "pass" } else { "fail" }; equal = $equal; overlap_topologies = @($overlap | Sort-Object); overlap_count = $overlap.Count; nonoverlap_baseline = @($nonoverlapBaseline | Sort-Object); nonoverlap_candidate = @($nonoverlapCandidate | Sort-Object); reason = if ($equal) { $null } else { "overlap topology prefix record hash mismatch" } }
}

function Get-ComparisonAxis([int]$BaselineBatchSize, [int]$CandidateBatchSize, [int]$BaselineSleepMs, [int]$CandidateSleepMs) {
    if ($BaselineBatchSize -eq $CandidateBatchSize -and $BaselineSleepMs -ne $CandidateSleepMs) { return "sleep_ms_only" }
    if ($BaselineSleepMs -eq $CandidateSleepMs -and $BaselineBatchSize -ne $CandidateBatchSize) { return "batch_size_only" }
    if ($BaselineBatchSize -eq $CandidateBatchSize -and $BaselineSleepMs -eq $CandidateSleepMs) { return "same_configuration" }
    return "batch_size_and_sleep_ms"
}

function Get-SleepBounds([int]$ConfiguredSleepMs) {
    if ($ConfiguredSleepMs -lt 1 -or $ConfiguredSleepMs -gt 30) {
        return [ordered]@{ status = "unknown"; reason = "configured sleep is outside validated 1..30ms bounds"; expected_per_call_s = $null; min_per_call_s = $null; max_per_call_s = $null }
    }
    $expected = $ConfiguredSleepMs / 1000.0
    [ordered]@{
        status = "pass"
        reason = $null
        expected_per_call_s = $expected
        min_per_call_s = $expected * 0.5
        max_per_call_s = $expected * 5.0
    }
}

function Test-BaselinePreflight(
    [string]$SummaryPath,
    [string]$ExpectedSha256,
    [int]$ExpectedSleepMs,
    [int]$CandidateBatchSize,
    [int]$CandidateTopologyCount,
    [int]$CandidateRecords,
    [int]$CandidateSleepMs
) {
    $fail = { param($reason) [ordered]@{ pass = $false; reason = $reason; summary = $null; summary_sha256 = $null; baseline_batch_size = $null; baseline_topology_count = $null; baseline_records = $null; baseline_sleep_ms = $null; comparison_axis = $null; runner_spawned = $false } }
    if ([string]::IsNullOrWhiteSpace($SummaryPath) -or -not (Test-Path -LiteralPath $SummaryPath)) { return & $fail "baseline summary path missing" }
    if ([string]::IsNullOrWhiteSpace($ExpectedSha256) -or $ExpectedSha256 -notmatch "^[0-9a-fA-F]{64}$") { return & $fail "expected baseline SHA-256 must be 64 hex characters" }
    if ($ExpectedSleepMs -lt 1 -or $ExpectedSleepMs -gt 30) { return & $fail "expected baseline sleep is outside validated 1..30ms bounds" }
    $actualSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $SummaryPath).Hash.ToLowerInvariant()
    if ($actualSha256 -ne $ExpectedSha256.ToLowerInvariant()) { return & $fail "baseline summary SHA-256 mismatch: expected=$($ExpectedSha256.ToLowerInvariant()) actual=$actualSha256" }
    try { $summary = Get-Content -Raw -LiteralPath $SummaryPath | ConvertFrom-Json } catch { return & $fail "baseline summary JSON parse failed: $($_.Exception.Message)" }
    $environment = $summary.environment
    if ($summary.status -ne "CANDIDATE_GO" -or $null -eq $environment) { return & $fail "baseline summary is not an approved candidate" }
    $baselineBatchSize = [int]$environment.batch_size
    $baselineTopologyCount = [int]$environment.topology_count
    $baselineRecords = [int]$environment.records
    $baselineSleepMs = [int]$environment.host_sleep_ms
    if ($baselineSleepMs -ne $ExpectedSleepMs) { return & $fail "baseline host_sleep_ms mismatch: expected=$ExpectedSleepMs actual=$baselineSleepMs" }
    if ($baselineBatchSize -lt 1 -or $baselineTopologyCount -lt 1 -or $baselineRecords -ne $baselineBatchSize * $baselineTopologyCount) { return & $fail "baseline batch/records/topology contract is invalid" }
    if ($CandidateRecords -ne $CandidateBatchSize * $CandidateTopologyCount) { return & $fail "candidate batch/records/topology contract is invalid" }
    $axis = Get-ComparisonAxis $baselineBatchSize $CandidateBatchSize $baselineSleepMs $CandidateSleepMs
    if ($axis -eq "sleep_ms_only" -and ($baselineTopologyCount -ne $CandidateTopologyCount -or $baselineRecords -ne $CandidateRecords)) { return & $fail "sleep-only comparison requires matching topology and records contract" }
    if ($axis -eq "batch_size_only" -and $baselineTopologyCount -ne $CandidateTopologyCount) { return & $fail "batch-only comparison requires matching topology count" }
    [ordered]@{
        pass = $true
        reason = $null
        summary = $summary
        summary_sha256 = $actualSha256
        baseline_batch_size = $baselineBatchSize
        baseline_topology_count = $baselineTopologyCount
        baseline_records = $baselineRecords
        baseline_sleep_ms = $baselineSleepMs
        comparison_axis = $axis
        runner_spawned = $false
    }
}

function Invoke-PreflightedWorkflow(
    [string]$SummaryPath,
    [string]$ExpectedSha256,
    [int]$ExpectedSleepMs,
    [int]$CandidateBatchSize,
    [int]$CandidateTopologyCount,
    [int]$CandidateRecords,
    [int]$CandidateSleepMs,
    [scriptblock]$RunCallback
) {
    $preflight = Test-BaselinePreflight $SummaryPath $ExpectedSha256 $ExpectedSleepMs $CandidateBatchSize $CandidateTopologyCount $CandidateRecords $CandidateSleepMs
    if (-not $preflight.pass) { throw "baseline preflight failed before workflow callback: $($preflight.reason)" }
    if ($null -eq $RunCallback) { throw "preflighted workflow callback is required" }
    [pscustomobject]@{ preflight = $preflight; result = & $RunCallback $preflight }
}

function Invoke-CandidateRuns([string]$CandidateRunRoot, [scriptblock]$ProfileRunCallback) {
    if ([string]::IsNullOrWhiteSpace($CandidateRunRoot)) { throw "candidate run root is required" }
    if ($null -eq $ProfileRunCallback) { throw "candidate profile-run callback is required" }
    $outputs = @()
    foreach ($run in 1..3) {
        $outputs += & $ProfileRunCallback "on" $run $CandidateRunRoot
    }
    [pscustomobject]@{ run_root = $CandidateRunRoot; count = $outputs.Count; outputs = @($outputs) }
}

if ($SelfTest) {
    $start = [DateTime]::UtcNow.AddSeconds(-1)
    $end = [DateTime]::UtcNow
    $empty = Get-TdrEventEvidence $start $end ([scriptblock] { param($s, $e) @() })
    $hit = Get-TdrEventEvidence $start $end ([scriptblock] { param($s, $e) [pscustomobject]@{ TimeCreated = [DateTime]::UtcNow; ProviderName = "Display"; Id = 4101; Message = "synthetic TDR" } })
    $failure = Get-TdrEventEvidence $start $end ([scriptblock] { param($s, $e) throw "synthetic event query failure" })
    $testLog = Join-Path $ArtifactRoot "scratch_gpu_b16_profile_selftest.log"
    "CUDA error synthetic" | Set-Content -LiteralPath $testLog
    $scan = Scan-RunnerLog $testLog
    $missing = Compare-HashArrays $null $null
    $binMismatch = Compare-FullBinHashes @("baseline") @("candidate") "baseline"
    $baselineSynthetic = [pscustomobject]@{ profile_parameters = [pscustomobject]@{ batch_size = 16 }; batches = @(
        [pscustomobject]@{ batch = 0; actual_slots = 16; topology_hash = "A" },
        [pscustomobject]@{ batch = 1; actual_slots = 16; topology_hash = "B" }
    ) }
    $candidateSynthetic = [pscustomobject]@{ profile_parameters = [pscustomobject]@{ batch_size = 16 }; batches = @(
        [pscustomobject]@{ batch = 0; actual_slots = 16; topology_hash = "B" },
        [pscustomobject]@{ batch = 1; actual_slots = 16; topology_hash = "A" },
        [pscustomobject]@{ batch = 2; actual_slots = 16; topology_hash = "C" }
    ) }
    $hashA = @((1..16 | ForEach-Object { "A$_" })); $hashB = @((1..16 | ForEach-Object { "B$_" })); $hashC = @((1..16 | ForEach-Object { "C$_" }))
    $baselineMap = Get-TopologyRecordMap $baselineSynthetic ([ordered]@{ status = "pass"; record_count = 32; record_hashes = @($hashA + $hashB) })
    $candidateMap = Get-TopologyRecordMap $candidateSynthetic ([ordered]@{ status = "pass"; record_count = 48; record_hashes = @($hashB + $hashA + $hashC) })
    $reordered = Compare-TopologyOverlap $baselineMap $candidateMap 16
    $nonoverlap = $reordered.nonoverlap_candidate.Count -eq 1 -and $reordered.overlap_count -eq 2
    $sleepAxis = Get-ComparisonAxis 16 16 10 5
    $batchAxis = Get-ComparisonAxis 16 32 10 10
    $sleep1Bounds = Get-SleepBounds 1
    $invalidBounds = Get-SleepBounds 0
    $selfTestFiveMsSummary = Join-Path $repo "data\scratch_gpu_b16_host_sleep_5ms_20260723\gpu_b16_host_sleep_5ms_candidate_20260723.json"
    $selfTestTenMsSummary = Join-Path $repo "data\scratch_gpu_b16_host_sleep_10ms_20260723\gpu_b16_host_sleep_10ms_candidate_20260723.json"
    $preflightSuccessCount = [ref]0
    $preflightPass = Invoke-PreflightedWorkflow $selfTestFiveMsSummary "7474eb52fdd98f832c1ce140fe4cd7e9c3c28d6023923d234fbed2c4903e6598" 5 16 4 64 1 ([scriptblock] { param($preflight) $preflightSuccessCount.Value += 1; "mock-run" })
    $preflightBaseline10Count = [ref]0
    $preflightBaseline10Thrown = $false
    try { [void](Invoke-PreflightedWorkflow $selfTestTenMsSummary "7474eb52fdd98f832c1ce140fe4cd7e9c3c28d6023923d234fbed2c4903e6598" 5 16 4 64 1 ([scriptblock] { param($preflight) $preflightBaseline10Count.Value += 1; "must-not-run" })) } catch { $preflightBaseline10Thrown = $true }
    $preflightWrongShaCount = [ref]0
    $preflightWrongShaThrown = $false
    try { [void](Invoke-PreflightedWorkflow $selfTestFiveMsSummary ("0" * 64) 5 16 4 64 1 ([scriptblock] { param($preflight) $preflightWrongShaCount.Value += 1; "must-not-run" })) } catch { $preflightWrongShaThrown = $true }
    $preflightWrongSleepCount = [ref]0
    $preflightWrongSleepThrown = $false
    try { [void](Invoke-PreflightedWorkflow $selfTestFiveMsSummary "7474eb52fdd98f832c1ce140fe4cd7e9c3c28d6023923d234fbed2c4903e6598" 10 16 4 64 1 ([scriptblock] { param($preflight) $preflightWrongSleepCount.Value += 1; "must-not-run" })) } catch { $preflightWrongSleepThrown = $true }
    $mockRunRoot = Join-Path $ArtifactRoot "mock-candidate-run-root"
    $mockCalls = [System.Collections.Generic.List[object]]::new()
    $mockRuns = Invoke-CandidateRuns $mockRunRoot ([scriptblock] { param($mode, $run, $candidateRunRoot) $mockCalls.Add([pscustomobject]@{ mode = $mode; run = $run; root = $candidateRunRoot; prefix = Join-Path $candidateRunRoot ("scratch_gpu_b16_mock_{0}_run{1}" -f $mode, $run) }); "mock-output-$run" })
    $mockRootsValid = @($mockCalls | Where-Object { [string]::IsNullOrWhiteSpace($_.root) -or $_.root -ne $mockRunRoot }).Count -eq 0
    $mockPrefixes = @($mockCalls | ForEach-Object { $_.prefix })
    $expectedMockPrefixes = @(1..3 | ForEach-Object { Join-Path $mockRunRoot ("scratch_gpu_b16_mock_on_run{0}" -f $_) })
    $mockPrefixesValid = $mockCalls.Count -eq 3 -and $mockRuns.count -eq 3 -and $mockRootsValid -and ((@($mockPrefixes) -join "|") -eq (@($expectedMockPrefixes) -join "|"))
    $scriptText = Get-Content -Raw -LiteralPath $PSCommandPath
    $oldHardcodedMetadata = $scriptText -match (("batch16_to_" + "batch32_only") + "|sleep_ms=" + "10; topology_count")
    $oldHardcodedSleepGate = $scriptText.Contains("HostSleepMs -eq " + [char]53) -or $scriptText.Contains("HostSleepMs -eq " + [char]49 + [char]48 + ")")
    if ($empty.status -ne "clean" -or $hit.status -ne "hit" -or $failure.status -ne "unknown" -or $scan.clean -or $scan.hits.Count -eq 0 -or $missing.equal -or $missing.status -ne "unknown" -or $binMismatch.equal -or $binMismatch.status -ne "fail" -or -not $reordered.equal -or -not $nonoverlap -or $sleepAxis -ne "sleep_ms_only" -or $batchAxis -ne "batch_size_only" -or $sleep1Bounds.status -ne "pass" -or $sleep1Bounds.expected_per_call_s -ne 0.001 -or $invalidBounds.status -ne "unknown" -or $oldHardcodedMetadata -or $oldHardcodedSleepGate -or -not $preflightPass.preflight.pass -or $preflightPass.preflight.comparison_axis -ne "sleep_ms_only" -or $preflightPass.result -ne "mock-run" -or $preflightSuccessCount.Value -ne 1 -or -not $preflightBaseline10Thrown -or $preflightBaseline10Count.Value -ne 0 -or -not $preflightWrongShaThrown -or $preflightWrongShaCount.Value -ne 0 -or -not $preflightWrongSleepThrown -or $preflightWrongSleepCount.Value -ne 0 -or -not $mockPrefixesValid) { throw "profile evidence self-test failed" }
    Write-Output "profile evidence/parity/preflight/runs self-test=PASS; preflight_success_callback_count=$($preflightSuccessCount.Value); failure_callback_counts=0,0,0; candidate_run_callback_count=$($mockCalls.Count)"
    return
}

$baselinePreflight = $null
$runRoot = $null

function Invoke-ProfileRun([string]$Mode, [int]$Run, [string]$ProfileRunRoot) {
    if ([string]::IsNullOrWhiteSpace($ProfileRunRoot)) { throw "profile run root is required" }
    $prefix = Join-Path $ProfileRunRoot ("{0}_{1}_run{2}" -f $RunPrefix, $Mode, $Run)
    $stdout = "$prefix.runner.log"
    $stderr = "$prefix.runner.stderr.log"
    $oldMode = $env:SLAB_GPU_B16_PROFILE_MODE
    $oldPrefix = $env:SLAB_GPU_B16_PROFILE_PREFIX
    $oldBatchSize = $env:SLAB_GPU_B16_PROFILE_BATCH_SIZE
    $oldTopologyCount = $env:SLAB_GPU_B16_PROFILE_TOPOLOGY_COUNT
    $oldRecords = $env:SLAB_GPU_B16_PROFILE_RECORDS
    $oldHostSleepMs = $env:SLAB_GPU_HOST_SLEEP_MS
    $oldWorkspaceReuse = $env:SLAB_GPU_REUSE_WAVE_WORKSPACE
    $runStartUtc = [DateTime]::UtcNow
    $cargoExit = $null
    $cargoProcess = $null
    $vramBaseline = $null
    $vramSamples = @()
    $vramFailure = $null
    try {
        $env:SLAB_GPU_B16_PROFILE_MODE = $Mode
        $env:SLAB_GPU_B16_PROFILE_PREFIX = $prefix
        $env:SLAB_GPU_B16_PROFILE_BATCH_SIZE = "$BatchSize"
        $env:SLAB_GPU_B16_PROFILE_TOPOLOGY_COUNT = "$TopologyCount"
        $env:SLAB_GPU_B16_PROFILE_RECORDS = "$Records"
        $env:SLAB_GPU_HOST_SLEEP_MS = "$HostSleepMs"
        $env:SLAB_GPU_REUSE_WAVE_WORKSPACE = if ($WorkspaceReuseMode -eq "on") { "1" } else { "0" }
        $vramBaseline = Get-VramBaseline
        $cargoProcess = Start-Process -FilePath "cargo" -ArgumentList @(
            "test", "--release", "-p", "slab-nn-export", "--features", "gpu", $testName,
            "--lib", "--", "--ignored", "--nocapture"
        ) -WorkingDirectory $repo -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru -WindowStyle Hidden
        while (-not $cargoProcess.HasExited) {
            try {
                $usedMiB = Get-GpuMemoryUsedMiB
            } catch {
                $vramFailure = "VRAM query failure: $($_.Exception.Message)"
                Stop-SpawnedProcessTree $cargoProcess
                break
            }
            $vramSamples += $usedMiB
            if ($usedMiB -ge $vramLimitMiB) {
                $vramFailure = "VRAM limit reached: used=$usedMiB MiB limit=$vramLimitMiB MiB"
                Stop-SpawnedProcessTree $cargoProcess
                break
            }
            Start-Sleep -Milliseconds 100
        }
        if ($null -ne $cargoProcess) {
            $cargoProcess.WaitForExit()
            $cargoProcess.Refresh()
            $cargoExit = [int]$cargoProcess.ExitCode
        }
    } catch {
        $vramFailure = if ($_.Exception.Message -match "VRAM|nvidia-smi") { $_.Exception.Message } else { "runner failure: $($_.Exception.Message)" }
        Stop-SpawnedProcessTree $cargoProcess
    }
    finally {
        $env:SLAB_GPU_B16_PROFILE_MODE = $oldMode
        $env:SLAB_GPU_B16_PROFILE_PREFIX = $oldPrefix
        $env:SLAB_GPU_B16_PROFILE_BATCH_SIZE = $oldBatchSize
        $env:SLAB_GPU_B16_PROFILE_TOPOLOGY_COUNT = $oldTopologyCount
        $env:SLAB_GPU_B16_PROFILE_RECORDS = $oldRecords
        $env:SLAB_GPU_HOST_SLEEP_MS = $oldHostSleepMs
        $env:SLAB_GPU_REUSE_WAVE_WORKSPACE = $oldWorkspaceReuse
    }
    $runEndUtc = [DateTime]::UtcNow
    if (-not (Test-Path -LiteralPath $stdout)) { "[VRAM_GUARD] $vramFailure" | Set-Content -LiteralPath $stdout }
    if (Test-Path -LiteralPath $stderr) { Get-Content -Raw -LiteralPath $stderr | Add-Content -NoNewline -LiteralPath $stdout }
    $runnerLogScan = Scan-RunnerLog $stdout
    $eventEvidence = Get-TdrEventEvidence $runStartUtc $runEndUtc $null
    $vramPeak = if ($vramSamples.Count -gt 0) { ($vramSamples | Measure-Object -Maximum).Maximum } else { $null }
    $vramGuard = [ordered]@{
        status = if ($null -eq $vramFailure -and $vramSamples.Count -gt 0) { "pass" } else { "NO_GO" }
        limit_mib = $vramLimitMiB
        baseline = $vramBaseline
        peak_mib = $vramPeak
        delta_mib = if ($null -ne $vramPeak -and $null -ne $vramBaseline) { $vramPeak - $vramBaseline.mean_mib } else { $null }
        sample_count = $vramSamples.Count
        samples_mib = @($vramSamples)
        error = $vramFailure
    }
    if ($null -ne $vramFailure -or $cargoExit -ne 0) {
        return [pscustomobject]@{
            run_status = "NO_GO"
            mode = $Mode
            run = $Run
            prefix = $prefix
            json = $null
            json_path = $null
            production_json_path = $null
            log_path = $null
            bin_path = $null
            exit_code = if ($null -eq $cargoExit) { -1 } else { $cargoExit }
            runner_log_path = $stdout
            runner_log_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $stdout).Hash.ToLowerInvariant()
            runner_log_scan = $runnerLogScan
            event_evidence = $eventEvidence
            json_sha256 = $null
            production_json_sha256 = $null
            log_sha256 = $null
            bin_sha256 = $null
            gpu_memory_peak = $vramGuard
            vram_guard = $vramGuard
            bin_record_hashes = [ordered]@{ status = "unknown"; reason = "run did not produce a complete bin"; record_count = 0; record_hashes = @() }
            run_error = if ($null -ne $vramFailure) { $vramFailure } else { "cargo exit=$cargoExit" }
        }
    }
    $productionJsonPath = "$prefix.json"
    $jsonPath = "$prefix.profile.json"
    $logPath = "$prefix.log"
    $binPath = "$prefix.bin"
    foreach ($path in @($productionJsonPath, $jsonPath, $logPath, $binPath)) {
        if (-not (Test-Path -LiteralPath $path)) { throw "missing profile artifact: $path" }
    }
    $binRecordHashes = Get-BinRecordHashes $binPath
    $json = Get-Content -Raw -LiteralPath $jsonPath | ConvertFrom-Json
    if ($json.status -ne "PROFILE_ONLY") { throw "unexpected profile status in ${jsonPath}: $($json.status)" }
    [pscustomobject]@{
        run_status = "COMPLETE"
        mode = $Mode
        run = $Run
        prefix = $prefix
        json = $json
        json_path = $jsonPath
        production_json_path = $productionJsonPath
        log_path = $logPath
        bin_path = $binPath
        exit_code = $cargoExit
        runner_log_path = $stdout
        runner_log_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $stdout).Hash.ToLowerInvariant()
        runner_log_scan = $runnerLogScan
        event_evidence = $eventEvidence
        json_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $jsonPath).Hash.ToLowerInvariant()
        production_json_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $productionJsonPath).Hash.ToLowerInvariant()
        log_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $logPath).Hash.ToLowerInvariant()
        bin_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $binPath).Hash.ToLowerInvariant()
        gpu_memory_peak = $vramGuard
        vram_guard = $vramGuard
        bin_record_hashes = $binRecordHashes
        run_error = $null
    }
}

$raw = @()
$sourceSummary = $null
$workflow = $null
if ($SkipProfileOff) {
    $workflow = Invoke-PreflightedWorkflow $BaselineSummaryPath $ExpectedBaselineSha256 $ExpectedBaselineSleepMs $BatchSize $TopologyCount $Records $HostSleepMs ([scriptblock] {
        param($preflight)
        $callbackRaw = @()
        $callbackSourceSummary = $null
        if (-not [string]::IsNullOrWhiteSpace($RebuildSummaryPath)) {
            if (-not (Test-Path -LiteralPath $RebuildSummaryPath)) { throw "rebuild source summary not found: $RebuildSummaryPath" }
            $callbackSourceSummary = Get-Content -Raw -LiteralPath $RebuildSummaryPath | ConvertFrom-Json
            $callbackRunRoot = [string]$callbackSourceSummary.artifacts.artifact_root
            foreach ($sourceRun in @($callbackSourceSummary.raw_runs)) {
                $jsonPath = [string]$sourceRun.json_path
                $productionJsonPath = if (-not [string]::IsNullOrWhiteSpace($jsonPath)) { $jsonPath -replace "\.profile\.json$", ".json" } else { $null }
                $logPath = [string]$sourceRun.log_path
                $json = if (-not [string]::IsNullOrWhiteSpace($jsonPath) -and (Test-Path -LiteralPath $jsonPath)) { Get-Content -Raw -LiteralPath $jsonPath | ConvertFrom-Json } else { $null }
                $binPath = if ($null -ne $json) { Get-BinPathFromProfileJson $jsonPath } else { $null }
                $runnerScan = if (-not [string]::IsNullOrWhiteSpace([string]$sourceRun.runner_log_path) -and (Test-Path -LiteralPath $sourceRun.runner_log_path)) { Scan-RunnerLog $sourceRun.runner_log_path } else { $sourceRun.runner_log_scan }
                $callbackRaw += [pscustomobject]@{
                    run_status = $sourceRun.run_status
                    mode = $sourceRun.mode
                    run = $sourceRun.run
                    prefix = Split-Path -Parent $sourceRun.json_path
                    json = $json
                    json_path = $jsonPath
                    production_json_path = $productionJsonPath
                    log_path = $logPath
                    bin_path = $binPath
                    exit_code = $sourceRun.exit_code
                    runner_log_path = $sourceRun.runner_log_path
                    runner_log_sha256 = if (Test-Path -LiteralPath $sourceRun.runner_log_path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $sourceRun.runner_log_path).Hash.ToLowerInvariant() } else { $sourceRun.runner_log_sha256 }
                    runner_log_scan = $runnerScan
                    event_evidence = $sourceRun.event_evidence
                    json_sha256 = if (-not [string]::IsNullOrWhiteSpace($jsonPath) -and (Test-Path -LiteralPath $jsonPath)) { (Get-FileHash -Algorithm SHA256 -LiteralPath $jsonPath).Hash.ToLowerInvariant() } else { $sourceRun.json_sha256 }
                    production_json_sha256 = if (-not [string]::IsNullOrWhiteSpace($productionJsonPath) -and (Test-Path -LiteralPath $productionJsonPath)) { (Get-FileHash -Algorithm SHA256 -LiteralPath $productionJsonPath).Hash.ToLowerInvariant() } else { $sourceRun.production_json_sha256 }
                    log_sha256 = if (-not [string]::IsNullOrWhiteSpace($logPath) -and (Test-Path -LiteralPath $logPath)) { (Get-FileHash -Algorithm SHA256 -LiteralPath $logPath).Hash.ToLowerInvariant() } else { $sourceRun.log_sha256 }
                    bin_sha256 = if (-not [string]::IsNullOrWhiteSpace($binPath) -and (Test-Path -LiteralPath $binPath)) { (Get-FileHash -Algorithm SHA256 -LiteralPath $binPath).Hash.ToLowerInvariant() } else { $sourceRun.bin_sha256 }
                    gpu_memory_peak = $sourceRun.gpu_memory_peak
                    vram_guard = $sourceRun.vram_guard
                    bin_record_hashes = if (Test-Path -LiteralPath $binPath) { Get-BinRecordHashes $binPath } else { $sourceRun.bin_record_hashes }
                    run_error = $sourceRun.run_error
                }
            }
        } else {
            $callbackRunRoot = Join-Path $ArtifactRoot (Get-Date -Format "run_yyyyMMdd_HHmmss")
            New-Item -ItemType Directory -Force -Path $callbackRunRoot | Out-Null
            $candidateRuns = Invoke-CandidateRuns $callbackRunRoot ([scriptblock] { param($mode, $run, $candidateRunRoot) Invoke-ProfileRun $mode $run $candidateRunRoot })
            $callbackRaw = @($candidateRuns.outputs)
        }
        [pscustomobject]@{ raw = $callbackRaw; source_summary = $callbackSourceSummary; run_root = $callbackRunRoot }
    })
    $baselinePreflight = $workflow.preflight
    $sourceSummary = $workflow.result.source_summary
    $runRoot = $workflow.result.run_root
    $raw = @($workflow.result.raw)
} else {
    $runRoot = Join-Path $ArtifactRoot (Get-Date -Format "run_yyyyMMdd_HHmmss")
    New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
    $raw += Invoke-ProfileRun "off" 0 $runRoot
    foreach ($run in 1..3) {
        $raw += Invoke-ProfileRun "on" $run $runRoot
    }
}

function Get-CvPercent([double[]]$values) {
    if ($values.Count -eq 0) { return $null }
    $mean = ($values | Measure-Object -Average).Average
    if ($mean -eq 0) { return 0.0 }
    $variance = (($values | ForEach-Object { ($_ - $mean) * ($_ - $mean) } | Measure-Object -Average).Average)
    return 100.0 * [math]::Sqrt($variance) / $mean
}

function Get-Percentile([double[]]$values, [double]$p) {
    $sorted = @($values | Sort-Object)
    $index = [math]::Ceiling($sorted.Count * $p) - 1
    if ($index -lt 0) { $index = 0 }
    if ($index -ge $sorted.Count) { $index = $sorted.Count - 1 }
    return [double]$sorted[$index]
}

$profileRuns = @($raw | Where-Object { $_.mode -eq "on" -and $_.run_status -eq "COMPLETE" })
$failedRuns = @($raw | Where-Object { $_.run_status -ne "COMPLETE" })
$offRun = @($raw | Where-Object { $_.mode -eq "off" })[0]
$baselineExpectedBinSha256 = "63941036ef3b74cf664ca87208fb9e560a5edac20360de424c8b8b365460081f"
$baselineSummary = if ($null -ne $baselinePreflight) { $baselinePreflight.summary } else { $null }
$baselineBatchSize = if ($null -ne $baselineSummary) { [int]$baselineSummary.environment.batch_size } else { $BatchSize }
$baselineTopologyCount = if ($null -ne $baselineSummary) { [int]$baselineSummary.environment.topology_count } else { $TopologyCount }
$baselineRecords = if ($null -ne $baselineSummary) { [int]$baselineSummary.environment.records } else { $Records }
$baselineSleepMs = if ($null -ne $baselineSummary) { [int]$baselineSummary.environment.host_sleep_ms } else { $HostSleepMs }
$comparisonAxis = if ($null -ne $baselineSummary) { Get-ComparisonAxis $baselineBatchSize $BatchSize $baselineSleepMs $HostSleepMs } else { $null }
$totalValues = @($profileRuns | ForEach-Object { [double]$_.json.timing.gpu_end_to_end_wall_s })
$secRecordValues = @($profileRuns | ForEach-Object { [double]$_.json.timing.gpu_end_to_end_sec_per_record })
$offTotal = if ($null -ne $offRun) { [double]$offRun.json.timing.gpu_end_to_end_wall_s } else { $null }
$onMedianTotal = Get-Percentile $totalValues 0.50
$overheadPercent = if ($null -ne $offTotal -and $offTotal -gt 0) { 100.0 * ($onMedianTotal - $offTotal) / $offTotal } else { $null }
$baselineWall = if ($null -ne $baselineSummary) { [double]$baselineSummary.production_core.wall_s.median } else { $offTotal }
$baselineSecRecord = if ($null -ne $baselineSummary) { [double]$baselineSummary.production_core.sec_per_record.median } else { $null }
$baselineRunCount = if ($null -ne $baselineSummary) { @($baselineSummary.raw_runs | Where-Object { $_.mode -eq "on" }).Count } else { 0 }
$baselineCudaWaveSum = if ($null -ne $baselineSummary) {
    [double]$baselineSummary.stage_profile.solve_orchestration_breakdown.aggregate.cuda_wave_call_wall.sum_s
} else { $null }
$baselineCudaWaveSecRecord = if ($baselineRunCount -gt 0 -and $baselineRecords -gt 0 -and $null -ne $baselineCudaWaveSum) {
    $baselineCudaWaveSum / ($baselineRunCount * $baselineRecords)
} else { $null }
$baselineProfileJson = if ($null -ne $baselineSummary) {
    Get-Content -Raw -LiteralPath ((@($baselineSummary.raw_runs | Where-Object { $_.mode -eq "on" })[0]).json_path) | ConvertFrom-Json
} else { $null }
$baselineBinHashes = if ($null -ne $baselineSummary) { @($baselineSummary.raw_runs | Where-Object { $_.mode -eq "on" } | ForEach-Object { $_.bin_sha256 }) } else { @() }
$baselineXHashes = if ($null -ne $baselineProfileJson) { @($baselineProfileJson.x_hashes) } else { @() }
$baselineTopologyHashes = if ($null -ne $baselineProfileJson) { @($baselineProfileJson.topology_hashes) } else { @() }
$baselineBinRecordEvidence = if ($null -ne $baselineSummary) {
    Get-BinRecordHashes (Get-BinPathFromProfileJson ((@($baselineSummary.raw_runs | Where-Object { $_.mode -eq "on" })[0]).json_path))
} else { $null }

$stageNames = @(
    "A_sampler_retry_range_union_topology_game_build",
    "B_host_prep",
    "B_gpu_init_upload",
    "B_solve_orchestration_wall",
    "B_gpu_download",
    "C_cpu_label",
    "D_validation_hash_metadata_qa",
    "E_binary_write_flush_atomic_rename"
)
$stageProperties = @(
    "stage_a_sampler_topology_s",
    "stage_b_host_prep_s",
    "stage_b_gpu_init_upload_s",
    "stage_b_solve_orchestration_wall_s",
    "stage_b_gpu_download_s",
    "stage_c_cpu_label_s",
    "stage_d_validation_hash_metadata_qa_s",
    "stage_e_write_flush_rename_s"
)
$stageAggregates = [ordered]@{}
$stageCv = [ordered]@{}
$allStageRows = @()
foreach ($profileRun in $profileRuns) {
    $allStageRows += @($profileRun.json.stage_profile.batch_wall)
}
$productionFullWallSum = ($profileRuns | ForEach-Object { [double]$_.json.timing.gpu_end_to_end_wall_s } | Measure-Object -Sum).Sum
$allStageSum = 0.0
for ($stageIndex = 0; $stageIndex -lt $stageNames.Count; $stageIndex++) {
    $stageName = $stageNames[$stageIndex]
    $stageProperty = $stageProperties[$stageIndex]
    $values = @($allStageRows | ForEach-Object { [double]$_.$stageProperty })
    $sum = ($values | Measure-Object -Sum).Sum
    $allStageSum += $sum
    $stageAggregates[$stageName] = [ordered]@{
        sum_s = $sum
        mean_s = ($values | Measure-Object -Average).Average
        p50_s = Get-Percentile $values 0.50
        p95_s = Get-Percentile $values 0.95
        percent_of_total = if ($productionFullWallSum -gt 0) { 100.0 * $sum / $productionFullWallSum } else { 0.0 }
    }
    $runSums = @($profileRuns | ForEach-Object { [double]($_.json.stage_profile.aggregate.$stageName.sum_s) })
    $stageCv[$stageName] = Get-CvPercent $runSums
}
$productionStageSum = $allStageSum
$productionFullWallGapS = $productionFullWallSum - $productionStageSum
$productionFullWallGapPercent = if ($productionFullWallSum -gt 0) {
    100.0 * $productionFullWallGapS / $productionFullWallSum
} else { $null }
$productionFullWallAccountingOk = $null -ne $productionFullWallGapPercent -and [math]::Abs($productionFullWallGapPercent) -le 5.0
$batchRowTotal = ($profileRuns | ForEach-Object { [double]$_.json.stage_profile.batch_row_reconciliation.total_s } | Measure-Object -Sum).Sum
$batchRowGapS = $batchRowTotal - $allStageSum
$batchRowGapPercent = if ($batchRowTotal -gt 0) { 100.0 * $batchRowGapS / $batchRowTotal } else { $null }
$largestStage = $stageAggregates.GetEnumerator() | Sort-Object { $_.Value.sum_s } -Descending | Select-Object -First 1

$solveSubstages = [ordered]@{}
foreach ($substage in @(
    @{ name = "discount_prep_wall"; property = "solve_discount_prep_wall_s" },
    @{ name = "cuda_wave_call_wall"; property = "solve_cuda_wave_call_wall_s" },
    @{ name = "host_sleep_wall"; property = "solve_host_sleep_wall_s" },
    @{ name = "control_wall"; property = "solve_control_wall_s" }
)) {
    $values = @($allStageRows | ForEach-Object { [double]$_.$($substage.property) })
    $sum = ($values | Measure-Object -Sum).Sum
    $solveSubstages[$substage.name] = [ordered]@{
        sum_s = $sum
        mean_s = ($values | Measure-Object -Average).Average
        p50_s = Get-Percentile $values 0.50
        p95_s = Get-Percentile $values 0.95
    }
}
$solveOrchestrationSum = $stageAggregates["B_solve_orchestration_wall"].sum_s
$solveComponentsSum = ($solveSubstages.Values | ForEach-Object { [double]$_.sum_s } | Measure-Object -Sum).Sum
$solveBreakdownDifferencePercent = if ($solveOrchestrationSum -gt 0) {
    100.0 * [math]::Abs($solveComponentsSum - $solveOrchestrationSum) / $solveOrchestrationSum
} else { $null }
$wddmSleepCount = ($allStageRows | ForEach-Object { [int]$_.solve_wddm_sleep_count } | Measure-Object -Sum).Sum
$qaValues = @($profileRuns | ForEach-Object { [double]$_.json.qa.wall_s })
$qaAggregate = [ordered]@{
    stage = "Q_cpu_paired_qa"
    sum_s = ($qaValues | Measure-Object -Sum).Sum
    mean_s = ($qaValues | Measure-Object -Average).Average
    p50_s = Get-Percentile $qaValues 0.50
    p95_s = Get-Percentile $qaValues 0.95
}
$workspaceRunStats = @($profileRuns | ForEach-Object { $_.json.workspace_reuse })
$workspaceStats = [ordered]@{
    mode = $WorkspaceReuseMode
    enabled = @($workspaceRunStats | Where-Object { $_.enabled -eq $true }).Count -eq $profileRuns.Count -and $profileRuns.Count -gt 0
    allocation_count = ($workspaceRunStats | ForEach-Object { [uint64]$_.allocation_count } | Measure-Object -Sum).Sum
    grow_count = ($workspaceRunStats | ForEach-Object { [uint64]$_.grow_count } | Measure-Object -Sum).Sum
    reuse_count = ($workspaceRunStats | ForEach-Object { [uint64]$_.reuse_count } | Measure-Object -Sum).Sum
    peak_bytes = ($workspaceRunStats | ForEach-Object { [uint64]$_.peak_bytes } | Measure-Object -Maximum).Maximum
    wave_count = ($workspaceRunStats | ForEach-Object { [uint64]$_.wave_count } | Measure-Object -Sum).Sum
    showdown_scratch_enabled = @($workspaceRunStats | Where-Object { $_.showdown_scratch_enabled -eq $true }).Count -gt 0
    per_run = $workspaceRunStats
}

$correctness = @($profileRuns | ForEach-Object {
    $c = $_.json.correctness
    [bool]($c.records -and $c.unique_x -and $c.full_batches -and $c.topology_count -eq $TopologyCount -and $c.fractional -and $c.finite -and $c.unreachable_y_bit_exact_zero -and $c.zero_sum_gap_max_le_1e5 -and $c.paired_y_le_2e4)
})
$totalCv = Get-CvPercent $totalValues
$secRecordCv = Get-CvPercent $secRecordValues
$correct = @($correctness | Where-Object { -not $_ }).Count -eq 0
$candidateCudaWaveSecRecord = if ($Records -gt 0 -and $profileRuns.Count -gt 0) {
    $solveSubstages.cuda_wave_call_wall.sum_s / ($Records * $profileRuns.Count)
} else { $null }
$baselineCudaWaveMean = if ($null -ne $baselineCudaWaveSecRecord) { $baselineCudaWaveSecRecord } else { $null }
$cudaWaveRegressionPercent = if ($null -ne $baselineCudaWaveMean -and $baselineCudaWaveMean -gt 0 -and $null -ne $candidateCudaWaveSecRecord) {
    100.0 * ($candidateCudaWaveSecRecord - $baselineCudaWaveMean) / $baselineCudaWaveMean
} else { $null }
$sleepWall = @($profileRuns | ForEach-Object { ($_.json.stage_profile.batch_wall | ForEach-Object { [double]$_.solve_host_sleep_wall_s } | Measure-Object -Sum).Sum })
$sleepCounts = @($profileRuns | ForEach-Object { ($_.json.stage_profile.batch_wall | ForEach-Object { [int]$_.solve_wddm_sleep_count } | Measure-Object -Sum).Sum })
$sleepBounds = Get-SleepBounds $HostSleepMs
$sleepReasonable = $sleepBounds.status -eq "pass"
$sleepReason = if ($sleepReasonable) { $null } else { $sleepBounds.reason }
for ($i = 0; $i -lt $sleepCounts.Count; $i++) {
    if (-not $sleepReasonable) { break }
    if ($sleepCounts[$i] -le 0 -or $sleepWall[$i] -le 0) {
        $sleepReasonable = $false
        $sleepReason = "sleep count or measured wall is missing"
        break
    }
    $observedPerCall = $sleepWall[$i] / $sleepCounts[$i]
    if ([double]::IsNaN($observedPerCall) -or [double]::IsInfinity($observedPerCall) -or
        $observedPerCall -lt $sleepBounds.min_per_call_s -or $observedPerCall -gt $sleepBounds.max_per_call_s) {
        $sleepReasonable = $false
        $sleepReason = "measured sleep wall is outside configured bounds"
        break
    }
}
$runCountOk = $profileRuns.Count -eq 3 -and $failedRuns.Count -eq 0
$vramGate = $runCountOk -and @($raw | Where-Object { $_.vram_guard.status -ne "pass" }).Count -eq 0
$improvementFactor = 1.0 - ($MinimumImprovementPercent / 100.0)
$secRecordThreshold = if ($null -ne $baselineSecRecord -and $improvementFactor -ge 0) { $baselineSecRecord * $improvementFactor } else { $null }
$wallThreshold = if ($null -ne $secRecordThreshold) { $secRecordThreshold * $Records } else { $null }
$cudaWaveSecRecordThreshold = if ($null -ne $baselineCudaWaveSecRecord) { $baselineCudaWaveSecRecord * (1.0 + ($MaxCudaWaveRegressionPercent / 100.0)) } else { $null }
$hashStable = $true
$topologyOrderedEqual = $null
$topologySetEqual = $null
$topologyPrefixHashesEqual = $null
$fullBinHashEqual = $null
$fullRecordHashEqual = $null
$topologyParityResults = @()
$overlapTopologyHashes = @()
$overlapTopologyCount = 0
if ($SkipProfileOff) {
    $baselineMap = Get-TopologyRecordMap $baselineProfileJson $baselineBinRecordEvidence
    $topologyPrefixHashesEqual = $true
    foreach ($profileRun in $profileRuns) {
        $candidateMap = Get-TopologyRecordMap $profileRun.json $profileRun.bin_record_hashes
        $parity = Compare-TopologyOverlap $baselineMap $candidateMap 16
        $topologyParityResults += $parity
        $topologyPrefixHashesEqual = $topologyPrefixHashesEqual -and $parity.equal
    }
    if ($topologyParityResults.Count -gt 0) {
        $overlapTopologyHashes = @($topologyParityResults[0].overlap_topologies)
        $overlapTopologyCount = [int]$topologyParityResults[0].overlap_count
        $topologySetEqual = $false
        if ($baselineMap.status -eq "pass" -and $topologyParityResults[0].status -ne "unknown") {
            $candidateMap = Get-TopologyRecordMap $profileRuns[0].json $profileRuns[0].bin_record_hashes
            $topologySetEqual = (Compare-HashArrays (@($baselineMap.topologies | Sort-Object)) (@($candidateMap.topologies | Sort-Object))).equal
        }
    }
    $fullBinHashParity = if ($BatchSize -eq 16) { Compare-FullBinHashes $baselineBinHashes @($profileRuns | ForEach-Object { $_.bin_sha256 }) $baselineExpectedBinSha256 } else { [ordered]@{ status = "not_applicable"; equal = $null; reason = "different batch sizes; compare overlapping topology record hashes" } }
    $fullBinHashEqual = $fullBinHashParity.equal
    if ($BatchSize -eq 16) {
        $candidateRecordEvidence = if ($profileRuns.Count -gt 0) { $profileRuns[0].bin_record_hashes } else { $null }
        $fullRecordHashEqual = (Compare-HashArrays $baselineBinRecordEvidence.record_hashes $candidateRecordEvidence.record_hashes).equal
        $hashStable = $fullBinHashParity.equal -and $fullRecordHashEqual -and $topologyPrefixHashesEqual
    } else {
        $hashStable = $topologyPrefixHashesEqual
    }
}
$exitCodesOk = @($raw | Where-Object { $_.exit_code -ne 0 }).Count -eq 0
$runnerLogsClean = @($raw | Where-Object { -not $_.runner_log_scan.clean }).Count -eq 0
$eventWindowsClean = @($raw | Where-Object { $_.event_evidence.status -ne "clean" }).Count -eq 0
$noCudaTdrTimeout = $exitCodesOk -and $runnerLogsClean -and $eventWindowsClean
$stableGate = if ($SkipProfileOff) { 5.0 } else { 15.0 }
$stable = if ($SkipProfileOff) {
    $totalCv -le $stableGate -and $secRecordCv -le $stableGate
} else {
    $totalCv -le $stableGate -and $secRecordCv -le $stableGate -and @($stageCv.Values | Where-Object { $_ -gt $stableGate }).Count -eq 0
}
$overheadOk = if ($SkipProfileOff) { $true } else { $null -ne $overheadPercent -and $overheadPercent -le 5.0 }
$speedGate = -not $SkipProfileOff -or ($null -ne $wallThreshold -and $null -ne $secRecordThreshold -and $onMedianTotal -le $wallThreshold -and (Get-Percentile $secRecordValues 0.50) -le $secRecordThreshold)
$cudaWaveGate = -not $SkipProfileOff -or ($null -ne $candidateCudaWaveSecRecord -and $null -ne $cudaWaveSecRecordThreshold -and $candidateCudaWaveSecRecord -le $cudaWaveSecRecordThreshold)
$sleepGate = -not $SkipProfileOff -or $sleepReasonable
$workspaceGate = -not $SkipProfileOff -or ($WorkspaceReuseMode -eq "on" -and $workspaceStats.enabled -and $workspaceStats.wave_count -gt 0 -and $workspaceStats.reuse_count -gt 0)
$status = if ($SkipProfileOff) {
    if ($correct -and $stable -and $speedGate -and $cudaWaveGate -and $sleepGate -and $workspaceGate -and $hashStable -and $noCudaTdrTimeout -and $vramGate -and $productionFullWallAccountingOk) { "CANDIDATE_GO" } else { "NO_GO" }
} elseif ($correct -and $stable -and $overheadOk -and $productionFullWallAccountingOk) {
    "PROFILE_ONLY"
} else {
    "NO_GO"
}
$reasons = @()
if (-not $correct) { $reasons += "correctness failed" }
if (-not $stable) { $reasons += "run-to-run CV exceeded $stableGate percent" }
if (-not $overheadOk) { $reasons += "timer overhead exceeded 5 percent or was unavailable" }
if (-not $productionFullWallAccountingOk) { $reasons += "three-run full production wall versus stage sum exceeded 5 percent" }
if (-not $speedGate) { $reasons += "candidate production wall or sec/record exceeded derived threshold" }
if (-not $cudaWaveGate) { $reasons += "CUDA wave-call sec/record exceeded derived threshold or baseline is unavailable" }
if (-not $sleepGate) { $reasons += "${HostSleepMs}ms sleep count or measured sleep wall was not reasonable: $sleepReason" }
if (-not $workspaceGate) { $reasons += "workspace reuse was not explicitly ON with reusable wave stats" }
if (-not $hashStable) { $reasons += "candidate topology-prefix X/Y hashes or topology set differ from B16-10ms baseline" }
if (-not $noCudaTdrTimeout) { $reasons += "exit/log/System event evidence did not prove no CUDA/TDR/timeout" }
if (-not $vramGate) { $reasons += "VRAM baseline/peak/query guard failed" }

$inputHash = if (Test-Path -LiteralPath $canaryJson) { (Get-FileHash -Algorithm SHA256 -LiteralPath $canaryJson).Hash.ToLowerInvariant() } else { $null }
$summary = [ordered]@{
    schema = if ($SkipProfileOff) { "slab-nn-export/gpu-b$BatchSize-host-sleep-candidate-v1" } else { "slab-nn-export/gpu-b$BatchSize-stage-profile-v1" }
    status = $status
    decision_reason = if ($reasons.Count -eq 0) { if ($SkipProfileOff) { "$HostSleepMs ms B$BatchSize candidate passed candidate gates on $comparisonAxis" } else { "profile-only measurements passed stability, overhead, accounting, and correctness gates" } } else { $reasons -join "; " }
    profile_only = $true
    valid_dataset = $false
    command = "powershell -NoProfile -File crates/slab-nn-export/scripts/gpu_b16_stage_profile.ps1"
    environment = [ordered]@{
        os = [System.Environment]::OSVersion.VersionString
        processor_count = [Environment]::ProcessorCount
        gpu = if ($null -ne $sourceSummary) { $sourceSummary.environment.gpu } else { (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null) -join "; " }
        input_canary_json = $canaryJson
        input_canary_sha256 = $inputHash
        source = if ($null -ne $sourceSummary) { $sourceSummary.environment.source } else { "shared deterministic turn_sampler_tree_config; seed=20260723; first $TopologyCount topologies; B$BatchSize; $Records records" }
        iterations = 2000
        batch_size = $BatchSize
        topology_count = $TopologyCount
        records = $Records
        host_sleep_ms = $HostSleepMs
        host_sleep_env = "SLAB_GPU_HOST_SLEEP_MS"
        workspace_reuse_mode = $WorkspaceReuseMode
        workspace_reuse_env = "SLAB_GPU_REUSE_WAVE_WORKSPACE"
        candidate_mode = [bool]$SkipProfileOff
        parallel_runs = $false
        b32 = $BatchSize -eq 32
        b64 = $false
        formal_generation = $false
        training = $false
        e3 = $false
        rebuild_from_existing_raw = $null -ne $sourceSummary
        rebuild_source_summary = $RebuildSummaryPath
    }
    timer_definition = "A sampler/retry/range-union/topology/game build; B_host_prep; B_gpu_init_upload; B_solve_orchestration_wall with mutually exclusive discount_prep_wall, cuda_wave_call_wall (alloc/H2D/launch/sync/free), host_sleep_wall, and control_wall; B_gpu_download; C CPU label; D production validation/hash/metadata preparation and serialization; E production binary plus manifest write/flush/atomic rename; production total stops after the single final manifest rename; Q_cpu_paired_qa and reporting are outside production; host sleep is validated SLAB_GPU_HOST_SLEEP_MS=$HostSleepMs ms"
    timer_overhead = [ordered]@{
        profile_off_total_s = $offTotal
        profile_on_median_total_s = $onMedianTotal
        overhead_percent = $overheadPercent
        gate_percent = 5.0
        pass = $overheadOk
    }
    run_stability = [ordered]@{
        total_wall_s = [ordered]@{ sum = ($totalValues | Measure-Object -Sum).Sum; mean = ($totalValues | Measure-Object -Average).Average; p50 = Get-Percentile $totalValues 0.50; p95 = Get-Percentile $totalValues 0.95; cv_percent = $totalCv }
        sec_per_record = [ordered]@{ sum = ($secRecordValues | Measure-Object -Sum).Sum; mean = ($secRecordValues | Measure-Object -Average).Average; p50 = Get-Percentile $secRecordValues 0.50; p95 = Get-Percentile $secRecordValues 0.95; cv_percent = $secRecordCv }
        gate_cv_percent = $stableGate
        pass = $stable
    }
    production_core = [ordered]@{
        wall_s = [ordered]@{ sum = ($totalValues | Measure-Object -Sum).Sum; mean = ($totalValues | Measure-Object -Average).Average; median = Get-Percentile $totalValues 0.50; p95 = Get-Percentile $totalValues 0.95; cv_percent = $totalCv }
        sec_per_record = [ordered]@{ sum = ($secRecordValues | Measure-Object -Sum).Sum; mean = ($secRecordValues | Measure-Object -Average).Average; median = Get-Percentile $secRecordValues 0.50; p95 = Get-Percentile $secRecordValues 0.95; cv_percent = $secRecordCv }
    }
    stage_profile = [ordered]@{
        batch_count = $allStageRows.Count
        aggregate = $stageAggregates
        run_sum_cv_percent = $stageCv
        largest_stage = $largestStage.Name
        largest_stage_percent = if ($productionFullWallSum -gt 0) { 100.0 * $stageAggregates[$largestStage.Name].sum_s / $productionFullWallSum } else { 0.0 }
            solve_orchestration_breakdown = [ordered]@{
                aggregate = $solveSubstages
                wddm_sleep_count = $wddmSleepCount
                component_sum_s = $solveComponentsSum
                orchestration_sum_s = $solveOrchestrationSum
                difference_percent = $solveBreakdownDifferencePercent
            }
        }
    batch_row_reconciliation = [ordered]@{
        total_s = $batchRowTotal
        stage_sum_s = $allStageSum
        gap_s = $batchRowGapS
        gap_percent = $batchRowGapPercent
    }
    production_full_wall = [ordered]@{
        full_wall_sum_s = $productionFullWallSum
        stage_sum_s = $productionStageSum
        gap_s = $productionFullWallGapS
        gap_percent = $productionFullWallGapPercent
        accounting_gate_percent = 5.0
        accounting_pass = $productionFullWallAccountingOk
    }
    qa = $qaAggregate
    workspace_reuse = $workspaceStats
    candidate_gates = [ordered]@{
        production_wall_threshold_s = $wallThreshold
        production_sec_per_record_threshold_s = $secRecordThreshold
        minimum_improvement_percent = $MinimumImprovementPercent
        max_cuda_wave_regression_percent = $MaxCudaWaveRegressionPercent
        threshold_derivation = "baseline summary medians and configured improvement/regression parameters"
        production_wall_pass = $speedGate
        cuda_wave_call_regression_percent = $cudaWaveRegressionPercent
        cuda_wave_call_regression_gate_percent = $MaxCudaWaveRegressionPercent
        cuda_wave_call_sec_per_record = $candidateCudaWaveSecRecord
        cuda_wave_call_sec_per_record_threshold_s = $cudaWaveSecRecordThreshold
        cuda_wave_call_pass = $cudaWaveGate
        sleep_count = $wddmSleepCount
        sleep_wall_s = ($sleepWall | Measure-Object -Sum).Sum
        sleep_expected_per_call_s = $sleepBounds.expected_per_call_s
        sleep_min_per_call_s = $sleepBounds.min_per_call_s
        sleep_max_per_call_s = $sleepBounds.max_per_call_s
        sleep_reason = $sleepReason
        sleep_wall_reasonable = $sleepReasonable
        hash_match_baseline = $hashStable
        topology_hashes_ordered_equal = $topologyOrderedEqual
        topology_hashes_set_equal = $topologySetEqual
        full_bin_hash_equal = $fullBinHashEqual
        full_record_hash_equal = $fullRecordHashEqual
        topology_overlap_hashes = $overlapTopologyHashes
        topology_overlap_count = $overlapTopologyCount
        topology_overlap_prefix_hashes_equal = $topologyPrefixHashesEqual
        exit_codes_ok = $exitCodesOk
        runner_logs_clean = $runnerLogsClean
        system_event_windows_clean = $eventWindowsClean
        no_cuda_tdr_timeout = $noCudaTdrTimeout
        event_query = [ordered]@{
            log_name = "System"
            providers = $eventQueryProviders
            event_ids = $eventQueryIds
            condition = "ProviderName contains Display/nvlddmkm OR Id=4101 OR message contains TDR/device-lost/timeout"
            failure_status = "unknown and candidate NO_GO"
        }
        runner_log_scan_patterns = $eventScanPatterns
        topology_prefix_hashes_equal = $topologyPrefixHashesEqual
        run_count_ok = $runCountOk
        vram_guard_pass = $vramGate
        workspace_reuse_pass = $workspaceGate
        pass = if ($SkipProfileOff) { $correct -and $stable -and $speedGate -and $cudaWaveGate -and $sleepGate -and $workspaceGate -and $hashStable -and $noCudaTdrTimeout -and $vramGate -and $productionFullWallAccountingOk } else { $null }
    }
    baseline_reference = if ($null -ne $baselineSummary) {
        [ordered]@{
            summary_path = $BaselineSummaryPath
            summary_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $BaselineSummaryPath).Hash.ToLowerInvariant()
            production_median_wall_s = $baselineWall
            production_median_sec_per_record = $baselineSecRecord
            cuda_wave_call_sum_s = $baselineCudaWaveSum
            cuda_wave_call_sec_per_record = $baselineCudaWaveSecRecord
            batch_size = $baselineBatchSize
            topology_count = $baselineTopologyCount
            records = $baselineRecords
            host_sleep_ms = $baselineSleepMs
            summary_sha256_locked = $ExpectedBaselineSha256
            candidate_wall_threshold_s = $wallThreshold
            candidate_sec_per_record_threshold_s = $secRecordThreshold
            minimum_improvement_percent = $MinimumImprovementPercent
            max_cuda_wave_regression_percent = $MaxCudaWaveRegressionPercent
            expected_bin_sha256 = $baselineExpectedBinSha256
            baseline_bin_sha256 = @($baselineBinHashes | Select-Object -Unique)
            full_bin_hash_equal = $fullBinHashEqual
            full_record_hash_equal = $fullRecordHashEqual
            topology_overlap_hashes = $overlapTopologyHashes
            topology_overlap_count = $overlapTopologyCount
            topology_overlap_prefix_hashes_equal = $topologyPrefixHashesEqual
        }
    } else { $null }
    comparison_axis = $comparisonAxis
    comparison = if ($null -ne $baselineSummary) {
        [ordered]@{
            axis = $comparisonAxis
            baseline_batch_size = $baselineBatchSize
            candidate_batch_size = $BatchSize
            baseline_topology_count = $baselineTopologyCount
            candidate_topology_count = $TopologyCount
            baseline_records = $baselineRecords
            candidate_records = $Records
            baseline_sleep_ms = $baselineSleepMs
            candidate_sleep_ms = $HostSleepMs
            baseline_median_wall_s = $baselineWall
            candidate_median_wall_s = $onMedianTotal
            wall_ratio_candidate_over_baseline = if ($baselineWall -gt 0) { $onMedianTotal / $baselineWall } else { $null }
            baseline_median_sec_per_record = $baselineSecRecord
            candidate_median_sec_per_record = Get-Percentile $secRecordValues 0.50
            minimum_improvement_percent = $MinimumImprovementPercent
            max_cuda_wave_regression_percent = $MaxCudaWaveRegressionPercent
        }
    } else { $null }
    correctness = [ordered]@{
        all_profile_runs = $correct
        each_run_parameterized_records_and_batches = $correct
        batch_size = $BatchSize
        topology_count = $TopologyCount
        records = $Records
        full_batches = $correct
        unique_x = $correct
        finite = $correct
        unreachable_y_bit_exact_zero = $correct
        fractional = $correct
        zero_sum_le_1e5 = $correct
        paired_y_le_2e4 = $correct
    }
    raw_runs = @($raw | ForEach-Object {
        [ordered]@{
            run_status = $_.run_status
            mode = $_.mode
            run = $_.run
            status = if ($null -ne $_.json) { $_.json.status } else { $_.run_status }
            wall_s = if ($null -ne $_.json) { $_.json.timing.gpu_end_to_end_wall_s } else { $null }
            sec_per_record = if ($null -ne $_.json) { $_.json.timing.gpu_end_to_end_sec_per_record } else { $null }
            correctness = if ($null -ne $_.json) { $_.json.correctness } else { $null }
            json_path = $_.json_path
            log_path = $_.log_path
            exit_code = $_.exit_code
            runner_log_path = $_.runner_log_path
            runner_log_sha256 = $_.runner_log_sha256
            runner_log_scan = $_.runner_log_scan
            event_evidence = $_.event_evidence
            bin_sha256 = $_.bin_sha256
            json_sha256 = $_.json_sha256
            production_json_sha256 = $_.production_json_sha256
            log_sha256 = $_.log_sha256
            gpu_memory_peak = $_.gpu_memory_peak
            vram_guard = $_.vram_guard
            bin_record_hashes = $_.bin_record_hashes
            run_error = $_.run_error
            stage_profile = if ($null -ne $_.json) { $_.json.stage_profile } else { $null }
        }
    })
    artifacts = [ordered]@{
        artifact_root = $runRoot
        final_json = (Join-Path $ArtifactRoot "$SummaryStem.json")
        final_log = (Join-Path $ArtifactRoot "$SummaryStem.log")
    }
}
$jsonPath = Join-Path $ArtifactRoot "$SummaryStem.json"
$logPath = Join-Path $ArtifactRoot "$SummaryStem.log"
$summary | ConvertTo-Json -Depth 30 | Set-Content -Encoding UTF8 -LiteralPath $jsonPath
$summaryHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $jsonPath).Hash.ToLowerInvariant()
$log = @(
    "status=$status"
    "command=$($summary.command)"
    "records=$Records batches=$TopologyCount batch_size=$BatchSize iterations=2000 seed=20260723 sleep_ms=$HostSleepMs candidate_mode=$SkipProfileOff"
    "baseline_summary_sha256=$($summary.baseline_reference.summary_sha256) comparison_axis=$comparisonAxis baseline_batch_size=$baselineBatchSize baseline_topology_count=$baselineTopologyCount baseline_records=$baselineRecords baseline_sleep_ms=$baselineSleepMs candidate_batch_size=$BatchSize candidate_topology_count=$TopologyCount candidate_records=$Records candidate_sleep_ms=$HostSleepMs"
    "profile_off_total_s=$offTotal profile_on_median_total_s=$onMedianTotal overhead_percent=$overheadPercent overhead_gate_pass=$overheadOk"
    "total_cv_percent=$totalCv sec_per_record_cv_percent=$secRecordCv stable=$stable stable_gate_percent=$stableGate"
    "production_full_wall_sum_s=$productionFullWallSum production_stage_sum_s=$productionStageSum production_full_wall_gap_s=$productionFullWallGapS production_full_wall_gap_percent=$productionFullWallGapPercent accounting_pass=$productionFullWallAccountingOk"
    "batch_row_reconciliation_total_s=$batchRowTotal batch_row_reconciliation_gap_s=$batchRowGapS batch_row_reconciliation_gap_percent=$batchRowGapPercent"
    "candidate_wall_pass=$speedGate wall_threshold_s=$wallThreshold sec_record_threshold_s=$secRecordThreshold minimum_improvement_percent=$MinimumImprovementPercent candidate_cuda_wave_sec_record=$candidateCudaWaveSecRecord cuda_wave_threshold_s=$cudaWaveSecRecordThreshold max_cuda_wave_regression_percent=$MaxCudaWaveRegressionPercent candidate_cuda_wave_pass=$cudaWaveGate sleep_reasonable=$sleepReasonable sleep_reason=$sleepReason sleep_expected_per_call_s=$($sleepBounds.expected_per_call_s) sleep_bounds_s=$($sleepBounds.min_per_call_s)-$($sleepBounds.max_per_call_s) hash_match_baseline=$hashStable full_bin_hash_equal=$fullBinHashEqual full_record_hash_equal=$fullRecordHashEqual topology_overlap_prefix_hashes_equal=$topologyPrefixHashesEqual topology_overlap_count=$overlapTopologyCount topology_overlap_hashes=$((@($overlapTopologyHashes) -join ',') ) topology_ordered_equal=$topologyOrderedEqual topology_set_equal=$topologySetEqual"
    "exit_codes_ok=$exitCodesOk runner_logs_clean=$runnerLogsClean system_event_windows_clean=$eventWindowsClean no_cuda_tdr_timeout=$noCudaTdrTimeout"
    "run_count_ok=$runCountOk vram_guard_pass=$vramGate vram_limit_mib=$vramLimitMiB vram_peak_mib=$((@($raw | ForEach-Object { $_.vram_guard.peak_mib }) -join ',') ) vram_delta_mib=$((@($raw | ForEach-Object { $_.vram_guard.delta_mib }) -join ',') ) vram_sample_count=$((@($raw | ForEach-Object { $_.vram_guard.sample_count }) -join ',') )"
    "runner_log_sha256=$((@($raw | ForEach-Object { $_.runner_log_sha256 }) -join ',') )"
    "event_status=$((@($raw | ForEach-Object { $_.event_evidence.status }) -join ',') )"
    "largest_stage=$($largestStage.Name) largest_stage_percent=$($stageAggregates[$largestStage.Name].percent_of_total)"
    "raw_log_sha256=$((@($raw | ForEach-Object { $_.log_sha256 }) -join ',') )"
    "gpu_memory_peak_mib=$((@($raw | ForEach-Object { $_.gpu_memory_peak.peak_mib }) -join ',') )"
    "decision_reason=$($summary.decision_reason)"
    "json_sha256=$summaryHash"
    "artifact_root=$runRoot"
)
$log | Set-Content -Encoding UTF8 -LiteralPath $logPath
Write-Output ($summary | ConvertTo-Json -Depth 8)
