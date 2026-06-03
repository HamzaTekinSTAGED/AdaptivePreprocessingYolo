param(
    [int]$Seed = 42,
    [int]$SamplesPerSplit = 3
)

$ErrorActionPreference = "Stop"

$ScriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptPath "..")
$DataRoot = Join-Path $ProjectRoot "data\raw"
$ResultsRoot = Join-Path $ProjectRoot "results"
$SamplesDir = Join-Path $ResultsRoot "samples"
$FiguresDir = Join-Path $ResultsRoot "figures"
$CsvDir = Join-Path $ResultsRoot "csv"
$ManifestPath = Join-Path $CsvDir "dataset_split_manifest.csv"
$SampleManifestPath = Join-Path $CsvDir "stage3_sample_manifest.csv"
$SampleGridPath = Join-Path $SamplesDir "annotated_sample_grid.png"
$FigureGridPath = Join-Path $FiguresDir "dataset_samples_with_annotations.png"

if (-not (Test-Path -LiteralPath $ManifestPath)) {
    throw "Stage 2 manifest is missing: $ManifestPath"
}

New-Item -ItemType Directory -Force -Path $SamplesDir | Out-Null
New-Item -ItemType Directory -Force -Path $FiguresDir | Out-Null
New-Item -ItemType Directory -Force -Path $CsvDir | Out-Null

Add-Type -AssemblyName System.Drawing

function Get-ClassNames {
    $yamlPath = Join-Path $DataRoot "data.yaml"
    $line = Get-Content -LiteralPath $yamlPath | Where-Object { $_ -match "^\s*names:" } | Select-Object -First 1
    if (-not $line) {
        throw "Class names are missing from data.yaml"
    }
    $matches = [regex]::Matches($line, "'([^']+)'")
    $names = @()
    foreach ($match in $matches) {
        $names += $match.Groups[1].Value
    }
    if ($names.Count -eq 0) {
        throw "Could not parse class names from data.yaml"
    }
    return $names
}

function Get-StableHash {
    param([string]$Value)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Value)
        $hash = $sha.ComputeHash($bytes)
        return [System.BitConverter]::ToString($hash).Replace("-", "")
    }
    finally {
        $sha.Dispose()
    }
}

function Get-LabelRows {
    param(
        [string]$Split,
        [string]$LabelName,
        [string[]]$ClassNames
    )
    $labelPath = Join-Path $DataRoot (Join-Path $Split (Join-Path "labels" $LabelName))
    if (-not (Test-Path -LiteralPath $labelPath)) {
        throw "Missing label file: $labelPath"
    }
    $rows = @()
    $lineNumber = 0
    foreach ($line in Get-Content -LiteralPath $labelPath) {
        $lineNumber += 1
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        $parts = $line -split "\s+"
        if ($parts.Count -ne 5) {
            throw "Non-bbox label found in $labelPath at line $lineNumber"
        }
        $classId = [int]$parts[0]
        if ($classId -lt 0 -or $classId -ge $ClassNames.Count) {
            throw "Class id out of range in $labelPath at line $lineNumber"
        }
        $rows += [pscustomobject]@{
            ClassId = $classId
            ClassName = $ClassNames[$classId]
            XCenter = [double]$parts[1]
            YCenter = [double]$parts[2]
            Width = [double]$parts[3]
            Height = [double]$parts[4]
        }
    }
    return $rows
}

function Draw-Label {
    param(
        [System.Drawing.Graphics]$Graphics,
        [string]$Text,
        [float]$X,
        [float]$Y,
        [System.Drawing.Brush]$BackgroundBrush,
        [System.Drawing.Brush]$TextBrush,
        [System.Drawing.Font]$Font
    )
    $textSize = $Graphics.MeasureString($Text, $Font)
    $labelX = [Math]::Max(0, $X)
    $labelY = [Math]::Max(0, $Y - $textSize.Height - 4)
    $Graphics.FillRectangle($BackgroundBrush, $labelX, $labelY, $textSize.Width + 6, $textSize.Height + 4)
    $Graphics.DrawString($Text, $Font, $TextBrush, $labelX + 3, $labelY + 2)
}

$classNames = Get-ClassNames
$manifestRows = Import-Csv -LiteralPath $ManifestPath
$splits = @("train", "valid", "test")
$selectedRows = @()
foreach ($split in $splits) {
    $splitRows = @($manifestRows | Where-Object { $_.split -eq $split })
    if ($splitRows.Count -lt $SamplesPerSplit) {
        throw "Not enough rows in split $split for $SamplesPerSplit samples"
    }
    $selectedRows += $splitRows |
        Sort-Object @{ Expression = { Get-StableHash "$Seed|$split|$($_.image)" } } |
        Select-Object -First $SamplesPerSplit
}

$gridColumns = 3
$gridRows = 3
$tileWidth = 620
$tileHeight = 470
$headerHeight = 42
$padding = 16
$canvasWidth = $gridColumns * $tileWidth
$canvasHeight = $gridRows * $tileHeight

$colors = @(
    [System.Drawing.Color]::FromArgb(65, 105, 225),
    [System.Drawing.Color]::FromArgb(230, 126, 34),
    [System.Drawing.Color]::FromArgb(88, 164, 91),
    [System.Drawing.Color]::FromArgb(206, 80, 65),
    [System.Drawing.Color]::FromArgb(155, 89, 182),
    [System.Drawing.Color]::FromArgb(26, 188, 156),
    [System.Drawing.Color]::FromArgb(205, 133, 25),
    [System.Drawing.Color]::FromArgb(90, 90, 90),
    [System.Drawing.Color]::FromArgb(241, 196, 15),
    [System.Drawing.Color]::FromArgb(180, 100, 150)
)

$canvas = New-Object System.Drawing.Bitmap $canvasWidth, $canvasHeight
$graphics = [System.Drawing.Graphics]::FromImage($canvas)
$graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
$graphics.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality

$backgroundBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::White)
$tileBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(248, 248, 248))
$textBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(25, 25, 25))
$labelTextBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::White)
$font = New-Object System.Drawing.Font "Arial", 10, ([System.Drawing.FontStyle]::Regular)
$headerFont = New-Object System.Drawing.Font "Arial", 12, ([System.Drawing.FontStyle]::Bold)
$smallFont = New-Object System.Drawing.Font "Arial", 8, ([System.Drawing.FontStyle]::Regular)
$gridPen = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(210, 210, 210)), 1

try {
    $graphics.FillRectangle($backgroundBrush, 0, 0, $canvasWidth, $canvasHeight)

    for ($index = 0; $index -lt $selectedRows.Count; $index++) {
        $row = $selectedRows[$index]
        $gridX = ($index % $gridColumns) * $tileWidth
        $gridY = [Math]::Floor($index / $gridColumns) * $tileHeight
        $graphics.FillRectangle($tileBrush, $gridX, $gridY, $tileWidth, $tileHeight)
        $graphics.DrawRectangle($gridPen, $gridX, $gridY, $tileWidth - 1, $tileHeight - 1)

        $header = "$($row.split.ToUpper())  $($row.image)"
        if ($header.Length -gt 54) {
            $header = $header.Substring(0, 51) + "..."
        }
        $graphics.DrawString($header, $headerFont, $textBrush, $gridX + $padding, $gridY + 12)

        $imagePath = Join-Path $DataRoot (Join-Path $row.split (Join-Path "images" $row.image))
        $image = [System.Drawing.Image]::FromFile($imagePath)
        try {
            $imageAreaX = $gridX + $padding
            $imageAreaY = $gridY + $headerHeight + $padding
            $imageAreaWidth = $tileWidth - ($padding * 2)
            $imageAreaHeight = $tileHeight - $headerHeight - ($padding * 2)
            $scale = [Math]::Min($imageAreaWidth / $image.Width, $imageAreaHeight / $image.Height)
            $drawWidth = [int]($image.Width * $scale)
            $drawHeight = [int]($image.Height * $scale)
            $drawX = [int]($imageAreaX + (($imageAreaWidth - $drawWidth) / 2))
            $drawY = [int]($imageAreaY + (($imageAreaHeight - $drawHeight) / 2))
            $graphics.DrawImage($image, $drawX, $drawY, $drawWidth, $drawHeight)

            $labelRows = Get-LabelRows -Split $row.split -LabelName $row.label -ClassNames $classNames
            foreach ($label in $labelRows) {
                $color = $colors[$label.ClassId % $colors.Count]
                $pen = New-Object System.Drawing.Pen $color, 3
                $brush = New-Object System.Drawing.SolidBrush $color
                try {
                    $boxX = [float]($drawX + (($label.XCenter - ($label.Width / 2)) * $drawWidth))
                    $boxY = [float]($drawY + (($label.YCenter - ($label.Height / 2)) * $drawHeight))
                    $boxW = [float]($label.Width * $drawWidth)
                    $boxH = [float]($label.Height * $drawHeight)
                    $graphics.DrawRectangle($pen, $boxX, $boxY, $boxW, $boxH)
                    Draw-Label -Graphics $graphics -Text $label.ClassName -X $boxX -Y $boxY -BackgroundBrush $brush -TextBrush $labelTextBrush -Font $smallFont
                }
                finally {
                    $pen.Dispose()
                    $brush.Dispose()
                }
            }
        }
        finally {
            $image.Dispose()
        }
    }

    $canvas.Save($SampleGridPath, [System.Drawing.Imaging.ImageFormat]::Png)
    Copy-Item -LiteralPath $SampleGridPath -Destination $FigureGridPath -Force
}
finally {
    $graphics.Dispose()
    $canvas.Dispose()
    $backgroundBrush.Dispose()
    $tileBrush.Dispose()
    $textBrush.Dispose()
    $labelTextBrush.Dispose()
    $font.Dispose()
    $headerFont.Dispose()
    $smallFont.Dispose()
    $gridPen.Dispose()
}

$selectedRows |
    Select-Object split, image, label, width, height, extension, annotation_count |
    Export-Csv -LiteralPath $SampleManifestPath -NoTypeInformation -Encoding UTF8

Write-Host "Stage 3 visual sample check completed."
Write-Host "Sample grid: $SampleGridPath"
Write-Host "Figure copy: $FigureGridPath"
Write-Host "Sample manifest: $SampleManifestPath"
