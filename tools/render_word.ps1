param(
    [Parameter(Mandatory = $true)]
    [string]$InputPath,
    [Parameter(Mandatory = $true)]
    [string]$OutputPath
)

$ErrorActionPreference = "Stop"

$resolvedInput = (Resolve-Path -LiteralPath $InputPath).Path
$resolvedOutput = [System.IO.Path]::GetFullPath($OutputPath)
$outputDirectory = [System.IO.Path]::GetDirectoryName($resolvedOutput)
[System.IO.Directory]::CreateDirectory($outputDirectory) | Out-Null

$word = $null
$document = $null

try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.ScreenUpdating = $false
    $word.Options.SaveNormalPrompt = $false
    $word.AutomationSecurity = 3

    $document = $word.Documents.Open($resolvedInput, $false, $true)
    $document.TrackRevisions = $false
    $document.ShowRevisions = $false
    $document.Repaginate()

    $pageCount = $document.ComputeStatistics(2)
    Write-Output "PAGES_BEFORE_EXPORT=$pageCount"

    # 17 = wdFormatPDF. SaveAs2 is more reliable than ExportAsFixedFormat
    # for documents containing legacy floating images and compatibility content.
    $document.SaveAs2($resolvedOutput, 17)
    Write-Output "PDF=$resolvedOutput"
}
finally {
    if ($null -ne $document) {
        $document.Close(0)
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($document)
    }
    if ($null -ne $word) {
        $word.Quit(0)
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($word)
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
