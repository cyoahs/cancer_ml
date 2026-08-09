param(
    [string]$Repository = "F:\repository\cancer_ml",
    [int]$MaximumWaitHours = 8
)

$ErrorActionPreference = "Stop"
$repositoryPath = (Resolve-Path -LiteralPath $Repository).Path
$pythonExe = (Get-Command python).Source
$trainArchive = Join-Path $repositoryPath "data\raw\TRAIN.zip"
$testArchive = Join-Path $repositoryPath "data\raw\TEST.zip"
$deadline = (Get-Date).AddHours($MaximumWaitHours)

Set-Location -LiteralPath $repositoryPath
$env:PYTHONUNBUFFERED = "1"

Write-Output "WAITING_FOR_ARCHIVES"
while ($true) {
    $trainReady = (Test-Path -LiteralPath $trainArchive) -and
        ((Get-Item -LiteralPath $trainArchive).Length -eq 1279103781)
    $testReady = (Test-Path -LiteralPath $testArchive) -and
        ((Get-Item -LiteralPath $testArchive).Length -eq 2084051578)
    if ($trainReady -and $testReady) {
        break
    }
    if ((Get-Date) -gt $deadline) {
        throw "Timed out waiting for verified-size archives"
    }
    Start-Sleep -Seconds 15
}

Write-Output "STEP=extract START=$(Get-Date -Format o)"
& $pythonExe -m crc_msi extract
if ($LASTEXITCODE -ne 0) {
    throw "Archive verification/extraction failed with exit code $LASTEXITCODE"
}
Write-Output "STEP=extract END=$(Get-Date -Format o)"

Write-Output "STEP=index START=$(Get-Date -Format o)"
& $pythonExe -m crc_msi index
if ($LASTEXITCODE -ne 0) {
    throw "Dataset indexing failed with exit code $LASTEXITCODE"
}
Write-Output "STEP=index END=$(Get-Date -Format o)"

Write-Output "STEP=features START=$(Get-Date -Format o)"
& $pythonExe -m crc_msi features --device cuda --batch-size 32 --workers 4
if ($LASTEXITCODE -ne 0) {
    throw "Feature extraction failed with exit code $LASTEXITCODE"
}
Write-Output "STEP=features END=$(Get-Date -Format o)"

Write-Output "STEP=train START=$(Get-Date -Format o)"
& $pythonExe -m crc_msi train --device cuda --folds 5 --bootstrap 2000
if ($LASTEXITCODE -ne 0) {
    throw "Model training failed with exit code $LASTEXITCODE"
}
Write-Output "STEP=train END=$(Get-Date -Format o)"
Write-Output "PIPELINE_COMPLETE"
