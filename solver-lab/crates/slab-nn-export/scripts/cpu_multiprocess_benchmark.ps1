param(
    [string]$Worker = (Join-Path $PSScriptRoot "..\..\..\target\release\cpu_multiprocess_bench_worker.exe"),
    [string]$InputManifest = (Join-Path $PSScriptRoot "..\..\..\data\turn_train_forward_v2_gpu_canary256.json"),
    [string]$BaselineRoot = (Join-Path $PSScriptRoot "..\..\..\data\scratch_cpu_multiprocess_v2_64_20260723\run_20260723_021417"),
    [string]$BaselineLog = (Join-Path $PSScriptRoot "..\..\..\data\scratch_cpu_multiprocess_v2_64_20260723\run_20260723_021417\cpu_multiprocess_e2e_20260723_abort.log"),
    [string]$ArtifactRoot = (Join-Path $PSScriptRoot "..\..\..\data\scratch_cpu_multiprocess_v2_64_20260723_resume"),
    [int[]]$ProcessCounts = @(2, 4, 8),
    [int]$Runs = 3,
    [int]$HardRunTimeoutSeconds = 240
)

$ErrorActionPreference = "Stop"

function Write-JsonFile([string]$Path, $Value) {
    $Value | ConvertTo-Json -Depth 16 | Set-Content -Encoding UTF8 -LiteralPath $Path
}

function Get-Median([double[]]$Values) {
    $sorted = @($Values | Sort-Object)
    if ($sorted.Count -eq 0) { return $null }
    if ($sorted.Count % 2 -eq 1) {
        return [double]$sorted[[int][math]::Floor($sorted.Count / 2.0)]
    }
    return ([double]$sorted[($sorted.Count / 2) - 1] + [double]$sorted[$sorted.Count / 2]) / 2.0
}

function Read-RecordMap([string]$Path) {
    $json = Get-Content -Raw -LiteralPath $Path | ConvertFrom-Json
    $x = @{}
    $y = @{}
    $records = @($json.records)
    foreach ($record in $records) {
        if ([string]::IsNullOrWhiteSpace([string]$record.x_hash) -or [string]::IsNullOrWhiteSpace([string]$record.y_hash)) {
            throw "record hash missing: $Path"
        }
        if ($x.ContainsKey($record.x_hash)) { throw "duplicate X hash in ${Path}: $($record.x_hash)" }
        $x[$record.x_hash] = $true
        $y[$record.x_hash] = [string]$record.y_hash
    }
    [pscustomobject]@{ Json = $json; X = $x; Y = $y; Records = $records }
}

function Get-ProcessTreeIds([int[]]$RootIds, [string]$WorkerPath) {
    $all = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
    $workerLeaf = [IO.Path]::GetFileName($WorkerPath).ToLowerInvariant()
    $workerLower = $WorkerPath.ToLowerInvariant()
    $owned = New-Object 'System.Collections.Generic.HashSet[int]'
    foreach ($process in $all) {
        $rootMatch = $RootIds -contains [int]$process.ProcessId
        $identityMatch = $process.Name.ToLowerInvariant() -eq $workerLeaf -and
            $process.CommandLine -and $process.CommandLine.ToLowerInvariant().Contains($workerLower)
        if ($rootMatch -and $identityMatch) { [void]$owned.Add([int]$process.ProcessId) }
    }
    do {
        $changed = $false
        foreach ($process in $all) {
            if ($owned.Contains([int]$process.ParentProcessId) -and $owned.Add([int]$process.ProcessId)) {
                $changed = $true
            }
        }
    } while ($changed)
    @($owned)
}

function Stop-OwnProcessTree([int[]]$RootIds, [string]$WorkerPath) {
    $ids = @(Get-ProcessTreeIds $RootIds $WorkerPath)
    $stopped = @()
    foreach ($processId in @($ids | Sort-Object -Descending)) {
        try {
            Stop-Process -Id $processId -Force -ErrorAction Stop
            $stopped += [int]$processId
        }
        catch { }
    }
    $stopped
}

function Get-SystemSample {
    $sample = [ordered]@{
        reliable = $true
        error = $null
        ram_used_fraction = $null
        pages_per_sec = $null
        page_reads_per_sec = $null
        pages_output_per_sec = $null
        paging_file_used_percent = $null
        cpu_percent = $null
    }
    try {
        $os = Get-CimInstance Win32_OperatingSystem
        $totalKb = [double]$os.TotalVisibleMemorySize
        $freeKb = [double]$os.FreePhysicalMemory
        if ($totalKb -le 0) { throw "total visible memory is unavailable" }
        $sample.ram_used_fraction = 1.0 - ($freeKb / $totalKb)
        $counters = Get-Counter -Counter @(
            '\Memory\Pages/sec',
            '\Memory\Page Reads/sec',
            '\Memory\Pages Output/sec',
            '\Paging File(_Total)\% Usage',
            '\Processor(_Total)\% Processor Time'
        ) -ErrorAction Stop
        foreach ($counter in $counters.CounterSamples) {
            $path = $counter.Path.ToLowerInvariant()
            if ($path -like '*\memory\pages/sec') { $sample.pages_per_sec = [double]$counter.CookedValue }
            elseif ($path -like '*\memory\page reads/sec') { $sample.page_reads_per_sec = [double]$counter.CookedValue }
            elseif ($path -like '*\memory\pages output/sec') { $sample.pages_output_per_sec = [double]$counter.CookedValue }
            elseif ($path -like '*\paging file(_total)\% usage') { $sample.paging_file_used_percent = [double]$counter.CookedValue }
            elseif ($path -like '*\processor(_total)\% processor time') { $sample.cpu_percent = [double]$counter.CookedValue }
        }
        if ($null -eq $sample.page_reads_per_sec -or $null -eq $sample.pages_output_per_sec) {
            throw "required paging counters are unavailable"
        }
    }
    catch {
        $sample.reliable = $false
        $sample.error = $_.Exception.Message
    }
    [pscustomobject]$sample
}

function Get-WorkerSample([int[]]$ProcessIds) {
    $workingSet = [int64]0
    $privateBytes = [int64]0
    $pageFaults = [double]0
    try {
        $rows = @(Get-CimInstance Win32_PerfFormattedData_PerfProc_Process -ErrorAction Stop |
            Where-Object { $ProcessIds -contains [int]$_.IDProcess })
        foreach ($row in $rows) {
            $workingSet += [int64]$row.WorkingSetPrivate
            $privateBytes += [int64]$row.PrivateBytes
            $pageFaults += [double]$row.PageFaultsPerSec
        }
    }
    catch { }
    [pscustomobject]@{
        working_set_private_bytes = $workingSet
        private_bytes = $privateBytes
        page_faults_per_sec = $pageFaults
    }
}

function Read-WorkerProgress([string]$Prefix) {
    $path = "$Prefix.progress.json"
    if (-not (Test-Path -LiteralPath $path)) {
        return [pscustomobject]@{ path = $path; state = "missing" }
    }
    try {
        $value = Get-Content -Raw -LiteralPath $path | ConvertFrom-Json
        return [pscustomobject]@{ path = $path; state = "ok"; progress = $value }
    }
    catch {
        return [pscustomobject]@{ path = $path; state = "unreadable"; error = $_.Exception.Message }
    }
}

function Write-RunProgress(
    [string]$Path,
    [int]$ProcessCount,
    [int]$Run,
    [double]$ElapsedSeconds,
    [string]$State,
    [int[]]$ProcessIds,
    [string[]]$Prefixes,
    [string]$Reason
) {
    $states = @()
    foreach ($prefix in @($Prefixes)) { $states += Read-WorkerProgress $prefix }
    $processStates = @()
    foreach ($processId in @($ProcessIds)) {
        $alive = $null -ne (Get-Process -Id $processId -ErrorAction SilentlyContinue)
        $processStates += [pscustomobject]@{ pid = $processId; alive = $alive }
    }
    Write-JsonFile $Path ([ordered]@{
        schema = "slab-nn-export/cpu-multiprocess-run-progress-v2"
        processes = $ProcessCount
        run = $Run
        elapsed_s = $ElapsedSeconds
        state = $State
        reason = $Reason
        process_states = $processStates
        workers = $states
    })
}

$workerPath = (Resolve-Path $Worker).Path
$inputPath = (Resolve-Path $InputManifest).Path
$baselineRoot = (Resolve-Path $BaselineRoot).Path
$baselineLog = (Resolve-Path $BaselineLog).Path
$inputObject = Get-Content -Raw -LiteralPath $inputPath | ConvertFrom-Json
if ($inputObject.status -ne "NO_GO") { throw "input canary must remain the existing NO_GO artifact" }
if (@($inputObject.batches).Count -lt 4) { throw "input canary has fewer than four batches" }
if (@($ProcessCounts | Where-Object { $_ -eq 1 }).Count -gt 0) { throw "P1 rerun is disabled" }
if (@($ProcessCounts).Count -ne 3 -or @($ProcessCounts | Where-Object { $_ -notin @(2, 4, 8) }).Count -gt 0) { throw "continuation requires exactly process counts 2, 4, and 8" }
if ($Runs -ne 3) { throw "this continuation requires exactly three runs per process count" }
if ($HardRunTimeoutSeconds -ne 240) { throw "this continuation requires a 240 second hard run timeout" }

$expectedX = @()
foreach ($batch in @($inputObject.batches)[0..3]) {
    if (@($batch.x_hashes).Count -ne 16) { throw "input batch does not contain 16 X hashes" }
    $expectedX += @($batch.x_hashes)
}
$inputSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $inputPath).Hash.ToLowerInvariant()

$p1Dirs = @(Get-ChildItem -LiteralPath $baselineRoot -Directory -Filter 'p1_run*' | Sort-Object Name)
if ($p1Dirs.Count -lt 3) { throw "three completed P1 baseline directories are required" }
$baselineFiles = @()
$baselineMaps = @()
foreach ($p1Dir in @($p1Dirs | Select-Object -First 3)) {
    $path = Join-Path $p1Dir.FullName 'worker_0.json'
    if (-not (Test-Path -LiteralPath $path)) { throw "P1 baseline JSON missing: $path" }
    $map = Read-RecordMap $path
    if ($map.Records.Count -ne 64) { throw "P1 baseline must contain 64 records: $path" }
    $baselineFiles += $path
    $baselineMaps += $map
}
$baseline = $baselineMaps[0]
foreach ($map in @($baselineMaps | Select-Object -Skip 1)) {
    if ($map.X.Count -ne $baseline.X.Count) { throw "P1 baseline X cardinality mismatch" }
    foreach ($xHash in $baseline.X.Keys) {
        if (-not $map.X.ContainsKey($xHash) -or $map.Y[$xHash] -ne $baseline.Y[$xHash]) {
            throw "P1 baseline run is not bit-exact at X hash $xHash"
        }
    }
}
if ($baseline.X.Count -ne 64) { throw "P1 baseline X cardinality must be 64" }
foreach ($xHash in $expectedX) {
    if (-not $baseline.X.ContainsKey($xHash)) { throw "P1 baseline does not cover input X hash $xHash" }
}

$baselineLine = Select-String -LiteralPath $baselineLog -Pattern '^p1_median_sec_per_record=' | Select-Object -First 1
if ($null -eq $baselineLine) { throw "P1 baseline timing line missing: $baselineLog" }
$baselineSecPerRecord = [double](($baselineLine.Line -replace '^p1_median_sec_per_record=', ''))
$baselineJsonSha256 = @($baselineFiles | ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath $_).Hash.ToLowerInvariant() })
$runRoot = Join-Path $ArtifactRoot (Get-Date -Format 'run_yyyyMMdd_HHmmss')
New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

$runResults = @()
$abortReason = $null
$stopReason = $null
$stopHigher = $false
$secPerRecordGate = 0.54295

foreach ($processCount in $ProcessCounts) {
    for ($run = 1; $run -le $Runs; $run++) {
        $runDir = Join-Path $runRoot ("p{0}_run{1}" -f $processCount, $run)
        New-Item -ItemType Directory -Force -Path $runDir | Out-Null
        $runProgressPath = Join-Path $runDir 'run.progress.json'
        $processIds = @()
        $prefixes = @()
        $plannedStarts = @()
        $plannedCounts = @()
        $samples = @()
        $workerSamples = @()
        $timer = [System.Diagnostics.Stopwatch]::StartNew()
        $current = [ordered]@{
            processes = $processCount
            run = $run
            status = 'RUNNING'
            wall_s = $null
            sec_per_record = $null
            records = 0
            correctness = $false
            x_hash_unique = $false
            y_hash_matches_p1 = $false
            zero_sum_all_below_1e5 = $false
            finite_all = $false
            unreachable_y_bit_zero_all = $false
            shards_disjoint_and_cover = $false
            system_metrics_known = $false
            paging_status = 'unknown'
            no_paging = $false
            page_reads_per_sec_peak = $null
            pages_output_per_sec_peak = $null
            paging_file_used_percent_peak = $null
            process_page_faults_per_sec_peak = $null
            system_ram_peak_fraction = $null
            peak_working_set_private_bytes = $null
            process_ids = @()
            timeout_s = $HardRunTimeoutSeconds
            error = $null
            cleanup_process_ids = @()
        }
        try {
            $nextBatch = 0
            $base = [math]::Floor(4 / $processCount)
            $remainder = 4 % $processCount
            for ($workerIndex = 0; $workerIndex -lt $processCount; $workerIndex++) {
                $count = [int]$base + $(if ($workerIndex -lt $remainder) { 1 } else { 0 })
                $prefix = Join-Path $runDir ("worker_{0}" -f $workerIndex)
                $stdout = "$prefix.stdout.log"
                $stderr = "$prefix.stderr.log"
                $arguments = @('--input', $inputPath, '--output', $prefix, '--batch-start', $nextBatch, '--batch-count', $count)
                $process = Start-Process -FilePath $workerPath -ArgumentList $arguments -PassThru -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr
                $processIds += [int]$process.Id
                $prefixes += $prefix
                $plannedStarts += $nextBatch
                $plannedCounts += $count
                $nextBatch += $count
            }
            $current.process_ids = @($processIds)
            $lastProgress = Get-Date
            Write-RunProgress $runProgressPath $processCount $run 0.0 'running' $processIds $prefixes $null
            while ($true) {
                $samples += Get-SystemSample
                $workerSamples += Get-WorkerSample $processIds
                if (((Get-Date) - $lastProgress).TotalSeconds -ge 1.0) {
                    Write-RunProgress $runProgressPath $processCount $run $timer.Elapsed.TotalSeconds 'running' $processIds $prefixes $null
                    $lastProgress = Get-Date
                }
                if ($timer.Elapsed.TotalSeconds -ge $HardRunTimeoutSeconds) {
                    throw "run timeout: p$processCount run$run exceeded ${HardRunTimeoutSeconds}s"
                }
                $alive = @($processIds | Where-Object { $null -ne (Get-Process -Id $_ -ErrorAction SilentlyContinue) })
                if ($alive.Count -eq 0) { break }
                Start-Sleep -Milliseconds 200
            }
            $timer.Stop()
            $workerMeta = @()
            $records = @()
            $shardRanges = @()
            for ($workerIndex = 0; $workerIndex -lt $prefixes.Count; $workerIndex++) {
                $prefix = $prefixes[$workerIndex]
                $jsonPath = "$prefix.json"
                $binPath = "$prefix.bin"
                $stderrPath = "$prefix.stderr.log"
                $stderrText = if (Test-Path -LiteralPath $stderrPath) { Get-Content -Raw -LiteralPath $stderrPath } else { 'stderr artifact missing' }
                if ($null -eq $stderrText) { $stderrText = '' }
                if ($stderrText.Trim().Length -gt 0 -or -not (Test-Path -LiteralPath $jsonPath) -or -not (Test-Path -LiteralPath $binPath)) {
                    throw "worker completion/output gate failed for p$processCount run$run worker$workerIndex"
                }
                $meta = Get-Content -Raw -LiteralPath $jsonPath | ConvertFrom-Json
                if ([int]$meta.batch_start -ne [int]$plannedStarts[$workerIndex] -or [int]$meta.batch_count -ne [int]$plannedCounts[$workerIndex]) {
                    throw "worker shard metadata mismatch for p$processCount run$run worker$workerIndex"
                }
                $workerRecords = @($meta.records)
                if ($workerRecords.Count -ne ([int]$plannedCounts[$workerIndex] * 16)) {
                    throw "worker shard record count mismatch for p$processCount run$run worker$workerIndex"
                }
                $records += $workerRecords
                $shardRanges += [pscustomobject]@{ start = [int]$plannedStarts[$workerIndex]; count = [int]$plannedCounts[$workerIndex] }
                $workerMeta += [ordered]@{
                    worker = $workerIndex
                    pid = [int]$processIds[$workerIndex]
                    batch_start = [int]$plannedStarts[$workerIndex]
                    batch_count = [int]$plannedCounts[$workerIndex]
                    records = $workerRecords.Count
                    bin_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $binPath).Hash.ToLowerInvariant()
                    json_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $jsonPath).Hash.ToLowerInvariant()
                    progress = Read-WorkerProgress $prefix
                }
            }
            $covered = New-Object bool[] 4
            $shardsOk = $true
            foreach ($range in $shardRanges) {
                for ($batchIndex = $range.start; $batchIndex -lt ($range.start + $range.count); $batchIndex++) {
                    if ($batchIndex -lt 0 -or $batchIndex -ge 4 -or $covered[$batchIndex]) { $shardsOk = $false } else { $covered[$batchIndex] = $true }
                }
            }
            if (@($covered | Where-Object { -not $_ }).Count -ne 0) { $shardsOk = $false }
            $xMap = @{}
            $yMatches = 0
            $finite = $true
            $unreachableZero = $true
            $zeroSum = $true
            $maxGap = 0.0
            foreach ($record in $records) {
                $xHash = [string]$record.x_hash
                if ($xMap.ContainsKey($xHash)) { $xMap[$xHash] = $false } else { $xMap[$xHash] = $true }
                if (-not $record.finite) { $finite = $false }
                if (-not $record.unreachable_y_bit_zero) { $unreachableZero = $false }
                $gap = [double]$record.zero_sum_gap
                if ($gap -gt $maxGap) { $maxGap = $gap }
                if ($gap -gt 1e-5) { $zeroSum = $false }
                if ($baseline.Y.ContainsKey($xHash) -and $baseline.Y[$xHash] -eq [string]$record.y_hash) { $yMatches++ }
            }
            $expectedSet = @{}
            foreach ($xHash in $expectedX) { $expectedSet[[string]$xHash] = $true }
            $xUnique = $records.Count -eq 64 -and $xMap.Count -eq 64 -and @($xMap.Values | Where-Object { -not $_ }).Count -eq 0
            foreach ($xHash in $expectedSet.Keys) { if (-not $xMap.ContainsKey($xHash)) { $xUnique = $false } }
            $yMatch = $records.Count -eq 64 -and $yMatches -eq 64
            $systemReliable = @($samples | Where-Object { -not $_.reliable }).Count -eq 0 -and $samples.Count -gt 0
            $ramPeak = if ($samples.Count -gt 0) { ($samples | Measure-Object ram_used_fraction -Maximum).Maximum } else { $null }
            $pageReadsPeak = if ($samples.Count -gt 0) { ($samples | Measure-Object page_reads_per_sec -Maximum).Maximum } else { $null }
            $pagesOutputPeak = if ($samples.Count -gt 0) { ($samples | Measure-Object pages_output_per_sec -Maximum).Maximum } else { $null }
            $pagingFilePeak = if ($samples.Count -gt 0) { ($samples | Measure-Object paging_file_used_percent -Maximum).Maximum } else { $null }
            $processFaultPeak = if ($workerSamples.Count -gt 0) { ($workerSamples | Measure-Object page_faults_per_sec -Maximum).Maximum } else { $null }
            $wsPeak = if ($workerSamples.Count -gt 0) { ($workerSamples | Measure-Object working_set_private_bytes -Maximum).Maximum } else { $null }
            $pagingStatus = if (-not $systemReliable) { 'unknown' } elseif ($pageReadsPeak -gt 0 -or $pagesOutputPeak -gt 0) { 'observed' } else { 'clear' }
            $correct = $records.Count -eq 64 -and $shardsOk -and $xUnique -and $yMatch -and $finite -and $unreachableZero -and $zeroSum
            $current.status = if ($correct) { 'PASS' } else { 'NO_GO' }
            $current.wall_s = $timer.Elapsed.TotalSeconds
            $current.sec_per_record = $timer.Elapsed.TotalSeconds / 64.0
            $current.records = $records.Count
            $current.correctness = $correct
            $current.x_hash_unique = $xUnique
            $current.y_hash_matches_p1 = $yMatch
            $current.zero_sum_all_below_1e5 = $zeroSum
            $current.finite_all = $finite
            $current.unreachable_y_bit_zero_all = $unreachableZero
            $current.shards_disjoint_and_cover = $shardsOk
            $current.system_metrics_known = $systemReliable
            $current.paging_status = $pagingStatus
            $current.no_paging = $pagingStatus -eq 'clear'
            $current.page_reads_per_sec_peak = $pageReadsPeak
            $current.pages_output_per_sec_peak = $pagesOutputPeak
            $current.paging_file_used_percent_peak = $pagingFilePeak
            $current.process_page_faults_per_sec_peak = $processFaultPeak
            $current.system_ram_peak_fraction = $ramPeak
            $current.peak_working_set_private_bytes = $wsPeak
            $current.worker_outputs = $workerMeta
            $current.max_zero_sum_gap = $maxGap
            $current.process_ids = @($processIds)
            $runResults += [pscustomobject]$current
            $progressReason = if ($correct) { $null } else { 'correctness gate failed' }
            Write-RunProgress $runProgressPath $processCount $run $timer.Elapsed.TotalSeconds $current.status $processIds $prefixes $progressReason
            if (-not $correct) { $stopReason = "correctness failed at p$processCount run$run"; $stopHigher = $true }
        }
        catch {
            $timer.Stop()
            $current.status = 'INCOMPLETE'
            $current.wall_s = $timer.Elapsed.TotalSeconds
            $current.sec_per_record = $null
            $current.error = $_.Exception.Message
            $current.process_ids = @($processIds)
            $stopped = @(Stop-OwnProcessTree $processIds $workerPath)
            $current.cleanup_process_ids = $stopped
            $runResults += [pscustomobject]$current
            $abortReason = $_.Exception.Message
            Write-RunProgress $runProgressPath $processCount $run $timer.Elapsed.TotalSeconds 'INCOMPLETE' $processIds $prefixes $abortReason
            $stopHigher = $true
        }
        if ($stopHigher) { break }
    }
    if ($stopHigher) { break }
}

$summaries = @()
foreach ($processCount in $ProcessCounts) {
    $group = @($runResults | Where-Object { $_.processes -eq $processCount -and $null -ne $_.sec_per_record })
    if ($group.Count -eq 0) { continue }
    $median = Get-Median @($group | ForEach-Object { [double]$_.sec_per_record })
    $summaries += [ordered]@{
        processes = $processCount
        runs = $group.Count
        statuses = @($group | ForEach-Object { $_.status })
        median_sec_per_record = $median
        median_wall_s = $median * 64.0
        speedup_vs_p1 = $baselineSecPerRecord / $median
        parallel_efficiency_percent = 100.0 * ($baselineSecPerRecord / $median) / $processCount
        correctness_all = @($group | Where-Object { -not $_.correctness }).Count -eq 0
        y_bit_exact_all = @($group | Where-Object { -not $_.y_hash_matches_p1 }).Count -eq 0
        ram_all_below_80_percent = @($group | Where-Object { $null -ne $_.system_ram_peak_fraction -and $_.system_ram_peak_fraction -ge 0.8 }).Count -eq 0
        paging_all_clear = @($group | Where-Object { -not $_.no_paging }).Count -eq 0
    }
}
$best = $summaries | Sort-Object median_sec_per_record | Select-Object -First 1
$allRequested = @($summaries | Where-Object { $_.runs -eq 3 }).Count -eq @($ProcessCounts).Count
$systemMetricsKnown = @($runResults | Where-Object { $_.status -ne 'INCOMPLETE' -and -not $_.system_metrics_known }).Count -eq 0 -and $runResults.Count -gt 0
$allCorrect = @($runResults | Where-Object { $_.status -ne 'INCOMPLETE' -and -not $_.correctness }).Count -eq 0
$allPagingClear = @($runResults | Where-Object { $_.status -ne 'INCOMPLETE' -and -not $_.no_paging }).Count -eq 0
$ramOk = @($runResults | Where-Object { $null -ne $_.system_ram_peak_fraction -and $_.system_ram_peak_fraction -ge 0.8 }).Count -eq 0
$go = $null -eq $abortReason -and $null -eq $stopReason -and $allRequested -and $allCorrect -and $systemMetricsKnown -and $allPagingClear -and $ramOk -and $null -ne $best -and $best.median_sec_per_record -le $secPerRecordGate
$decision = if ($go) { 'GO' } elseif ($null -ne $abortReason) { 'INCOMPLETE' } else { 'NO_GO' }
$decisionReason = if ($go) { 'all requested gates passed' } elseif ($null -ne $abortReason) { 'a run timed out or failed before the requested sweep completed' } elseif ($null -ne $stopReason) { $stopReason } elseif (-not $allRequested) { 'higher-risk configurations were not started after an earlier stop' } elseif (-not $systemMetricsKnown) { 'paging counters were unknown' } elseif (-not $allPagingClear) { 'system paging counters observed activity' } elseif ($null -eq $best -or $best.median_sec_per_record -gt $secPerRecordGate) { 'throughput gate failed' } else { 'at least one correctness or resource gate failed' }
$artifact = [ordered]@{
    schema = 'slab-nn-export/cpu-multiprocess-e2e-microbench-v2'
    status = $decision
    valid_dataset = $false
    command_scope = 'scratch canary input and scratch output only; P1 was not rerun'
    environment = [ordered]@{
        os = [System.Environment]::OSVersion.VersionString
        processor_count = [Environment]::ProcessorCount
        worker = $workerPath
        input = $inputPath
        input_sha256 = $inputSha256
        baseline_root = $baselineRoot
        baseline_json_sha256 = $baselineJsonSha256
        baseline_sec_per_record = $baselineSecPerRecord
    }
    input = [ordered]@{ source = 'existing canary first four B16 batches'; records = 64; x_hashes = $expectedX }
    timer_boundaries = 'parent stopwatch starts before worker spawn and stops after all owned workers exit; worker includes load/reconstruct/build/solve/extract/validate/write/flush/sync'
    run_timeout_policy = 'every requested P2/P4/P8 run has a 240 second hard timeout; timeout stops only the spawned worker process tree and preserves progress/partial artifacts'
    paging_policy = 'Windows system Memory\Page Reads/sec and Pages Output/sec are the paging signal; process PageFaultsPerSec is recorded separately and is not treated as paging capacity; pagefile percent is context only'
    runs = $runResults
    summaries = $summaries
    best = $best
    gates = [ordered]@{
        sec_per_record_max = $secPerRecordGate
        parallel_efficiency_min_percent = 60.0
        system_metrics_known = $systemMetricsKnown
        correctness = $allCorrect
        y_bit_exact = @($runResults | Where-Object { $_.status -ne 'INCOMPLETE' -and -not $_.y_hash_matches_p1 }).Count -eq 0
        no_paging = $allPagingClear
        ram_under_80_percent = $ramOk
    }
    stop_reason = $stopReason
    abort_reason = $abortReason
    decision_reason = $decisionReason
    artifact_root = $runRoot
}
$jsonPath = Join-Path $ArtifactRoot 'cpu_multiprocess_e2e_resume_20260723.json'
$logPath = Join-Path $ArtifactRoot 'cpu_multiprocess_e2e_resume_20260723.log'
Write-JsonFile $jsonPath $artifact
$log = @(
    "status=$decision"
    "input_sha256=$inputSha256"
    "baseline_sec_per_record=$baselineSecPerRecord"
    "baseline_runs=3; p1_not_rerun=true"
    "timeout_seconds=$HardRunTimeoutSeconds"
    "paging_policy=Memory Page Reads/sec and Pages Output/sec; process PageFaultsPerSec recorded separately; pagefile percent context only"
    ($summaries | ForEach-Object { "p$($_.processes) runs=$($_.runs) median_sec_per_record=$($_.median_sec_per_record) speedup=$($_.speedup_vs_p1) efficiency_percent=$($_.parallel_efficiency_percent) correctness=$($_.correctness_all) y_bit_exact=$($_.y_bit_exact_all) paging_clear=$($_.paging_all_clear)" })
    "stop_reason=$stopReason"
    "abort_reason=$abortReason"
    "decision=$decision"
    "artifact_root=$runRoot"
    "json_sha256=$((Get-FileHash -Algorithm SHA256 -LiteralPath $jsonPath).Hash.ToLowerInvariant())"
)
$log | Set-Content -Encoding UTF8 -LiteralPath $logPath
Write-Output ($artifact | ConvertTo-Json -Depth 4)
