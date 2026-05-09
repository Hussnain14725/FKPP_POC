# Script: setup_fisher_kpp_poc.ps1
# Run this script in the desired parent directory (e.g., C:\Users\YourName\Projects\)

$Root = "fisher_kpp_poc"

Write-Host "Creating project structure: $Root" -ForegroundColor Cyan

# Create directories
New-Item -ItemType Directory -Force -Path "$Root\data" | Out-Null
New-Item -ItemType Directory -Force -Path "$Root\src" | Out-Null
New-Item -ItemType Directory -Force -Path "$Root\results\figures" | Out-Null
New-Item -ItemType Directory -Force -Path "$Root\results\tables" | Out-Null

# Create Python files (empty)
$files = @(
    "$Root\src\__init__.py",
    "$Root\src\data_loader.py",
    "$Root\src\baseline.py",
    "$Root\src\diffusion_tensor.py",
    "$Root\src\solver.py",
    "$Root\src\evaluation.py",
    "$Root\check_day1.py",
    "$Root\test_single_patient.py",
    "$Root\run_poc.py"
)

foreach ($file in $files) {
    New-Item -ItemType File -Force -Path $file | Out-Null
    Write-Host "  Created: $file" -ForegroundColor Gray
}

# Create junction/symlink for data\isles2017 -> ..\..\archive\ISLES2017_Training
$linkPath = "$Root\data\isles2017"
$targetPath = "..\..\archive\ISLES2017_Training"   # relative path from the link location

# Resolve absolute target path from the link's perspective
$absoluteTarget = Resolve-Path -Path $targetPath -ErrorAction SilentlyContinue
if (-not $absoluteTarget) {
    Write-Host "Warning: Target folder '$targetPath' does not exist (relative to $linkPath). The link will be created but may be broken." -ForegroundColor Yellow
    $absoluteTarget = $targetPath
}

# Remove existing item if it's a file/directory (not a junction) to avoid conflict
if (Test-Path $linkPath) {
    $item = Get-Item $linkPath -Force
    if ($item.LinkType -ne "Junction" -and $item.LinkType -ne "SymbolicLink") {
        Remove-Item -Path $linkPath -Recurse -Force
        Write-Host "Removed existing non-link item: $linkPath" -ForegroundColor DarkYellow
    }
}

# Create junction (requires admin rights? Actually junctions work without admin on local drives, but might need elevation on some systems)
try {
    New-Item -ItemType Junction -Path $linkPath -Target $absoluteTarget -Force | Out-Null
    Write-Host "Created junction: $linkPath -> $absoluteTarget" -ForegroundColor Green
}
catch {
    Write-Host "Failed to create junction. Trying symbolic link..." -ForegroundColor Yellow
    try {
        # Symbolic links usually require Developer Mode or admin rights.
        New-Item -ItemType SymbolicLink -Path $linkPath -Target $absoluteTarget -Force | Out-Null
        Write-Host "Created symbolic link: $linkPath -> $absoluteTarget" -ForegroundColor Green
    }
    catch {
        Write-Host "Error: Could not create link. Please run PowerShell as Administrator or enable Developer Mode." -ForegroundColor Red
        Write-Host "Alternatively, create the folder manually: $linkPath and copy the data." -ForegroundColor Yellow
    }
}

# Final tree view
Write-Host "`nProject structure:" -ForegroundColor Cyan
if (Get-Command tree -ErrorAction SilentlyContinue) {
    tree $Root /F
} else {
    Get-ChildItem $Root -Recurse | Select-Object FullName
}