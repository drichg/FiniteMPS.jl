param(
    [string[]]$Cases = @(
        "spinless_real_half_c1_L20",
        "spinless_complex_full_c1_L16",
        "su2_spin_c1_L20"
    ),
    [string[]]$Versions = @("previous", "current")
)

$ErrorActionPreference = "Stop"

function Run-Case {
    param(
        [string]$CaseName,
        [string]$Version
    )

    $proc = Start-Process julia `
        -ArgumentList @("--project=.", "test/bench_peak_automata_mpo_compare.jl", $CaseName, $Version) `
        -WorkingDirectory (Get-Location) `
        -NoNewWindow `
        -RedirectStandardOutput ".tmp\peak_$($CaseName)_$($Version).out" `
        -PassThru

    $peak = 0L
    while (-not $proc.HasExited) {
        try {
            $p = Get-Process -Id $proc.Id -ErrorAction Stop
            if ($p.PeakWorkingSet64 -gt $peak) {
                $peak = $p.PeakWorkingSet64
            }
        } catch {
        }
        Start-Sleep -Milliseconds 50
    }

    $proc.WaitForExit()
    $output = Get-Content ".tmp\peak_$($CaseName)_$($Version).out"
    [PSCustomObject]@{
        case = $CaseName
        version = $Version
        peak_bytes = $peak
        peak_mb = [math]::Round($peak / 1MB, 3)
        output = ($output -join "`n")
    }
}

if (-not (Test-Path ".tmp")) {
    New-Item -ItemType Directory -Path ".tmp" | Out-Null
}

$results = @()
foreach ($caseName in $Cases) {
    foreach ($version in $Versions) {
        $results += Run-Case -CaseName $caseName -Version $version
    }
}

foreach ($caseName in $Cases) {
    Write-Output "case=$caseName"
    foreach ($version in $Versions) {
        $entry = $results | Where-Object { $_.case -eq $caseName -and $_.version -eq $version }
        Write-Output "  ${version}_peak_mb=$($entry.peak_mb)"
    }
    if ($Versions.Count -eq 2) {
        $a = $results | Where-Object { $_.case -eq $caseName -and $_.version -eq $Versions[0] }
        $b = $results | Where-Object { $_.case -eq $caseName -and $_.version -eq $Versions[1] }
        $delta = [math]::Round($b.peak_mb - $a.peak_mb, 3)
        Write-Output "  delta_mb=$delta"
    }
}
