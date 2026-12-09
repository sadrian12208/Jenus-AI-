<#
.SYNOPSIS
    Jenus AI - Safe Cleanup Utility
.DESCRIPTION
    Shows exact disk usage of Jenus-related external repos, caches, and any logged C: drive artifacts,
    and lets the user clean specific scopes safely in one click.
#>

param(
    [ValidateSet("menu", "c_only", "repos", "cache", "all_extras")]
    [string]$Mode = "menu",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ResearchRepoDir = "E:\jenus training repo"
$ECacheDir = Join-Path $ProjectRoot ".cache"
$EVenvDir = Join-Path $ProjectRoot ".venv"

# Only explicit Jenus-created paths on C: drive (kept empty unless Jenus installs something on C:)
$CDriveTargets = @(
    # Add explicit Jenus-only C: paths here if ever created
)

function Get-DirSizeMB {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return 0 }
    $bytes = (Get-ChildItem -LiteralPath $Path -Recurse -Force -File -ErrorAction SilentlyContinue |
              Measure-Object -Property Length -Sum).Sum
    if ($null -eq $bytes) { return 0 }
    return [math]::Round($bytes / 1MB, 2)
}

function Remove-SafeTarget {
    param([string]$TargetPath, [string]$Label)
    if (Test-Path -LiteralPath $TargetPath) {
        $sizeMB = Get-DirSizeMB $TargetPath
        Write-Host "Removing $Label ($TargetPath, $sizeMB MB)..." -ForegroundColor Yellow
        Remove-Item -LiteralPath $TargetPath -Recurse -Force
        Write-Host "Deleted: $TargetPath" -ForegroundColor Green
    } else {
        Write-Host "Not present (nothing to delete): $TargetPath" -ForegroundColor DarkGray
    }
}

Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "  Jenus AI - Cleanup & Storage Status" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host ("1. E:\jenus training repo : {0} MB" -f (Get-DirSizeMB $ResearchRepoDir))
Write-Host ("2. E:\jenus Ai\.cache     : {0} MB" -f (Get-DirSizeMB $ECacheDir))
Write-Host ("3. E:\jenus Ai\.venv      : {0} MB" -f (Get-DirSizeMB $EVenvDir))

$cTotal = 0
foreach ($p in $CDriveTargets) { $cTotal += Get-DirSizeMB $p }
Write-Host ("4. Logged C: Drive items  : {0} MB ({1} paths)" -f $cTotal, $CDriveTargets.Count)
Write-Host ""

if ($Mode -eq "menu" -and -not $Force) {
    Write-Host "Choose cleanup action:"
    Write-Host "  [1] Delete C: Drive Jenus-logged items only"
    Write-Host "  [2] Delete E:\jenus training repo (5 reference repos)"
    Write-Host "  [3] Delete E:\jenus Ai\.cache"
    Write-Host "  [4] Delete ALL extras (repos + .cache + C: logged items; keeps source code)"
    Write-Host "  [5] Exit without deleting anything"
    $choice = Read-Host "Enter choice (1-5)"
    switch ($choice) {
        "1" { $Mode = "c_only" }
        "2" { $Mode = "repos" }
        "3" { $Mode = "cache" }
        "4" { $Mode = "all_extras" }
        default { Write-Host "Cancelled. Nothing deleted."; exit 0 }
    }
}

switch ($Mode) {
    "c_only" {
        if ($CDriveTargets.Count -eq 0) {
            Write-Host "No Jenus-specific artifacts were placed on C: drive." -ForegroundColor Green
        } else {
            foreach ($p in $CDriveTargets) { Remove-SafeTarget $p "C: drive Jenus artifact" }
        }
    }
    "repos" {
        Remove-SafeTarget $ResearchRepoDir "5 reference training repos"
    }
    "cache" {
        Remove-SafeTarget $ECacheDir "Local E: drive cache"
    }
    "all_extras" {
        foreach ($p in $CDriveTargets) { Remove-SafeTarget $p "C: drive Jenus artifact" }
        Remove-SafeTarget $ResearchRepoDir "5 reference training repos"
        Remove-SafeTarget $ECacheDir "Local E: drive cache"
    }
}

Write-Host "`nDone." -ForegroundColor Cyan
