param(
    [int]$AnalysisMaxSide = 256
)

$ErrorActionPreference = "Stop"

$ScriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptPath "..")
$DataRoot = Join-Path $ProjectRoot "data\raw"
$ResultsRoot = Join-Path $ProjectRoot "results"
$CsvDir = Join-Path $ResultsRoot "csv"
$FiguresDir = Join-Path $ResultsRoot "figures"
$ManifestPath = Join-Path $CsvDir "dataset_split_manifest.csv"
$OutputCsvPath = Join-Path $CsvDir "image_condition_features.csv"

if (-not (Test-Path -LiteralPath $ManifestPath)) {
    throw "Stage 2 manifest is missing: $ManifestPath"
}

New-Item -ItemType Directory -Force -Path $CsvDir | Out-Null
New-Item -ItemType Directory -Force -Path $FiguresDir | Out-Null

Add-Type -AssemblyName System.Drawing

Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @"
using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

public sealed class ImageConditionMetrics
{
    public int OriginalWidth { get; set; }
    public int OriginalHeight { get; set; }
    public int AnalysisWidth { get; set; }
    public int AnalysisHeight { get; set; }
    public double BrightnessMean { get; set; }
    public double ContrastStd { get; set; }
    public double BlurLaplacianVar { get; set; }
    public double NoiseEstimate { get; set; }
    public double SaturationMean { get; set; }
    public double SharpnessMean { get; set; }
}

public static class ImageConditionAnalyzer
{
    public static ImageConditionMetrics Analyze(string path, int maxSide)
    {
        using (Image source = Image.FromFile(path))
        {
            int originalWidth = source.Width;
            int originalHeight = source.Height;
            double scale = Math.Min((double)maxSide / originalWidth, (double)maxSide / originalHeight);
            scale = Math.Min(1.0, scale);
            int width = Math.Max(3, (int)Math.Round(originalWidth * scale));
            int height = Math.Max(3, (int)Math.Round(originalHeight * scale));

            using (Bitmap bitmap = new Bitmap(width, height, PixelFormat.Format24bppRgb))
            {
                using (Graphics graphics = Graphics.FromImage(bitmap))
                {
                    graphics.InterpolationMode = InterpolationMode.HighQualityBicubic;
                    graphics.SmoothingMode = SmoothingMode.HighQuality;
                    graphics.PixelOffsetMode = PixelOffsetMode.HighQuality;
                    graphics.DrawImage(source, 0, 0, width, height);
                }

                Rectangle rect = new Rectangle(0, 0, width, height);
                BitmapData data = bitmap.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
                int stride = Math.Abs(data.Stride);
                byte[] pixels = new byte[stride * height];
                Marshal.Copy(data.Scan0, pixels, 0, pixels.Length);
                bitmap.UnlockBits(data);

                int total = width * height;
                double[] gray = new double[total];
                double brightnessSum = 0.0;
                double saturationSum = 0.0;

                for (int y = 0; y < height; y++)
                {
                    int row = y * stride;
                    for (int x = 0; x < width; x++)
                    {
                        int offset = row + x * 3;
                        double b = pixels[offset];
                        double g = pixels[offset + 1];
                        double r = pixels[offset + 2];
                        double luminance = 0.299 * r + 0.587 * g + 0.114 * b;
                        gray[y * width + x] = luminance;
                        brightnessSum += luminance;

                        double max = Math.Max(r, Math.Max(g, b));
                        double min = Math.Min(r, Math.Min(g, b));
                        saturationSum += max <= 0.0 ? 0.0 : (max - min) / max;
                    }
                }

                double brightnessMean = brightnessSum / total;
                double varianceSum = 0.0;
                for (int i = 0; i < gray.Length; i++)
                {
                    double diff = gray[i] - brightnessMean;
                    varianceSum += diff * diff;
                }
                double contrastStd = Math.Sqrt(varianceSum / total);

                double laplacianSum = 0.0;
                double laplacianSqSum = 0.0;
                double residualSum = 0.0;
                double sharpnessSum = 0.0;
                int innerCount = 0;

                for (int y = 1; y < height - 1; y++)
                {
                    for (int x = 1; x < width - 1; x++)
                    {
                        int i = y * width + x;
                        double center = gray[i];
                        double left = gray[i - 1];
                        double right = gray[i + 1];
                        double up = gray[i - width];
                        double down = gray[i + width];

                        double laplacian = -4.0 * center + left + right + up + down;
                        laplacianSum += laplacian;
                        laplacianSqSum += laplacian * laplacian;

                        double localMean = (
                            gray[i - width - 1] + gray[i - width] + gray[i - width + 1] +
                            gray[i - 1] + center + gray[i + 1] +
                            gray[i + width - 1] + gray[i + width] + gray[i + width + 1]
                        ) / 9.0;
                        residualSum += Math.Abs(center - localMean);

                        double gx =
                            -gray[i - width - 1] + gray[i - width + 1] -
                            2.0 * gray[i - 1] + 2.0 * gray[i + 1] -
                            gray[i + width - 1] + gray[i + width + 1];
                        double gy =
                            -gray[i - width - 1] - 2.0 * gray[i - width] - gray[i - width + 1] +
                            gray[i + width - 1] + 2.0 * gray[i + width] + gray[i + width + 1];
                        sharpnessSum += Math.Sqrt(gx * gx + gy * gy);
                        innerCount++;
                    }
                }

                double laplacianMean = laplacianSum / innerCount;
                double blurScore = (laplacianSqSum / innerCount) - (laplacianMean * laplacianMean);

                return new ImageConditionMetrics
                {
                    OriginalWidth = originalWidth,
                    OriginalHeight = originalHeight,
                    AnalysisWidth = width,
                    AnalysisHeight = height,
                    BrightnessMean = brightnessMean,
                    ContrastStd = contrastStd,
                    BlurLaplacianVar = blurScore,
                    NoiseEstimate = residualSum / innerCount,
                    SaturationMean = saturationSum / total,
                    SharpnessMean = sharpnessSum / innerCount
                };
            }
        }
    }
}
"@

function Format-Number {
    param([double]$Value)
    return ([Math]::Round($Value, 6)).ToString("0.######", [System.Globalization.CultureInfo]::InvariantCulture)
}

function New-Pen {
    param(
        [int]$R,
        [int]$G,
        [int]$B,
        [float]$Width = 1
    )
    return New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb($R, $G, $B)), $Width
}

function New-Brush {
    param(
        [int]$R,
        [int]$G,
        [int]$B
    )
    return New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb($R, $G, $B))
}

function Draw-Histogram {
    param(
        [double[]]$Values,
        [string]$Title,
        [string]$XLabel,
        [string]$Path,
        [int]$Bins = 30
    )
    if ($Values.Count -eq 0) {
        throw "No values available for histogram: $Title"
    }

    $sorted = @($Values | Sort-Object)
    $min = [double]$sorted[0]
    $max = [double]$sorted[$sorted.Count - 1]
    if ($max -eq $min) {
        $max = $min + 1
    }

    $counts = New-Object int[] $Bins
    foreach ($value in $Values) {
        $index = [int][Math]::Floor((($value - $min) / ($max - $min)) * $Bins)
        if ($index -ge $Bins) { $index = $Bins - 1 }
        if ($index -lt 0) { $index = 0 }
        $counts[$index] += 1
    }
    $maxCount = [Math]::Max(1, ($counts | Measure-Object -Maximum).Maximum)

    $bitmap = New-Object System.Drawing.Bitmap 1100, 720
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $fontTitle = New-Object System.Drawing.Font "Arial", 20, ([System.Drawing.FontStyle]::Bold)
    $font = New-Object System.Drawing.Font "Arial", 10, ([System.Drawing.FontStyle]::Regular)
    $fontSmall = New-Object System.Drawing.Font "Arial", 8, ([System.Drawing.FontStyle]::Regular)
    $white = New-Brush 255 255 255
    $text = New-Brush 25 25 25
    $bar = New-Brush 63 125 186
    $gridPen = New-Pen 220 220 220
    $axisPen = New-Pen 40 40 40 1.5

    try {
        $graphics.FillRectangle($white, 0, 0, 1100, 720)
        $graphics.DrawString($Title, $fontTitle, $text, 80, 25)

        $left = 85
        $top = 90
        $right = 1030
        $bottom = 585
        for ($step = 0; $step -le 5; $step++) {
            $y = $bottom - (($bottom - $top) * $step / 5)
            $graphics.DrawLine($gridPen, $left, $y, $right, $y)
            $label = [string][int]($maxCount * $step / 5)
            $graphics.DrawString($label, $fontSmall, $text, 20, $y - 8)
        }
        $graphics.DrawLine($axisPen, $left, $top, $left, $bottom)
        $graphics.DrawLine($axisPen, $left, $bottom, $right, $bottom)

        $slot = ($right - $left) / $Bins
        for ($i = 0; $i -lt $Bins; $i++) {
            $barHeight = ($bottom - $top) * $counts[$i] / $maxCount
            $x = $left + ($i * $slot) + 1
            $y = $bottom - $barHeight
            $graphics.FillRectangle($bar, $x, $y, [Math]::Max(1, $slot - 2), $barHeight)
        }

        $graphics.DrawString((Format-Number $min), $font, $text, $left - 10, $bottom + 14)
        $graphics.DrawString((Format-Number $max), $font, $text, $right - 80, $bottom + 14)
        $graphics.DrawString($XLabel, $font, $text, 460, $bottom + 54)
        $graphics.DrawString("image count", $font, $text, 20, 65)
        $bitmap.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png)
    }
    finally {
        $graphics.Dispose()
        $bitmap.Dispose()
        $fontTitle.Dispose()
        $font.Dispose()
        $fontSmall.Dispose()
        $white.Dispose()
        $text.Dispose()
        $bar.Dispose()
        $gridPen.Dispose()
        $axisPen.Dispose()
    }
}

function Get-Correlation {
    param(
        [double[]]$X,
        [double[]]$Y
    )
    $n = $X.Count
    $meanX = ($X | Measure-Object -Average).Average
    $meanY = ($Y | Measure-Object -Average).Average
    $sumXY = 0.0
    $sumXX = 0.0
    $sumYY = 0.0
    for ($i = 0; $i -lt $n; $i++) {
        $dx = $X[$i] - $meanX
        $dy = $Y[$i] - $meanY
        $sumXY += $dx * $dy
        $sumXX += $dx * $dx
        $sumYY += $dy * $dy
    }
    if ($sumXX -eq 0 -or $sumYY -eq 0) {
        return 0.0
    }
    return $sumXY / [Math]::Sqrt($sumXX * $sumYY)
}

function Get-HeatColor {
    param([double]$Correlation)
    $correlation = [Math]::Max(-1.0, [Math]::Min(1.0, $Correlation))
    if ($correlation -ge 0) {
        $r = [int](255 - (130 * $correlation))
        $g = [int](255 - (95 * $correlation))
        $b = 255
    }
    else {
        $strength = [Math]::Abs($correlation)
        $r = 255
        $g = [int](255 - (120 * $strength))
        $b = [int](255 - (120 * $strength))
    }
    return [System.Drawing.Color]::FromArgb($r, $g, $b)
}

function Draw-CorrelationHeatmap {
    param(
        [object[]]$Rows,
        [string]$Path
    )
    $featureMap = @(
        @{ Key = "brightness_mean"; Label = "brightness" },
        @{ Key = "contrast_std"; Label = "contrast" },
        @{ Key = "blur_laplacian_var"; Label = "blur" },
        @{ Key = "noise_estimate"; Label = "noise" },
        @{ Key = "saturation_mean"; Label = "saturation" },
        @{ Key = "sharpness_mean"; Label = "sharpness" }
    )
    $valuesByKey = @{}
    foreach ($feature in $featureMap) {
        $valuesByKey[$feature.Key] = [double[]]@($Rows | ForEach-Object { [double]($_.($feature.Key)) })
    }

    $bitmap = New-Object System.Drawing.Bitmap 950, 820
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $fontTitle = New-Object System.Drawing.Font "Arial", 20, ([System.Drawing.FontStyle]::Bold)
    $font = New-Object System.Drawing.Font "Arial", 10, ([System.Drawing.FontStyle]::Regular)
    $fontBold = New-Object System.Drawing.Font "Arial", 10, ([System.Drawing.FontStyle]::Bold)
    $white = New-Brush 255 255 255
    $text = New-Brush 25 25 25
    $borderPen = New-Pen 245 245 245

    try {
        $graphics.FillRectangle($white, 0, 0, 950, 820)
        $graphics.DrawString("IMAGE CONDITION CORRELATION HEATMAP", $fontTitle, $text, 70, 30)
        $left = 185
        $top = 145
        $cell = 92

        for ($i = 0; $i -lt $featureMap.Count; $i++) {
            $graphics.DrawString($featureMap[$i].Label, $fontBold, $text, $left + ($i * $cell) + 8, 112)
            $graphics.DrawString($featureMap[$i].Label, $fontBold, $text, 70, $top + ($i * $cell) + 35)
        }

        for ($row = 0; $row -lt $featureMap.Count; $row++) {
            for ($col = 0; $col -lt $featureMap.Count; $col++) {
                $corr = Get-Correlation $valuesByKey[$featureMap[$row].Key] $valuesByKey[$featureMap[$col].Key]
                $brush = New-Object System.Drawing.SolidBrush (Get-HeatColor $corr)
                try {
                    $x = $left + ($col * $cell)
                    $y = $top + ($row * $cell)
                    $graphics.FillRectangle($brush, $x, $y, $cell, $cell)
                    $graphics.DrawRectangle($borderPen, $x, $y, $cell, $cell)
                    $graphics.DrawString(([Math]::Round($corr, 2)).ToString("0.00", [System.Globalization.CultureInfo]::InvariantCulture), $font, $text, $x + 27, $y + 36)
                }
                finally {
                    $brush.Dispose()
                }
            }
        }
        $graphics.DrawString("blue: positive correlation   red: negative correlation", $font, $text, 250, 735)
        $bitmap.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png)
    }
    finally {
        $graphics.Dispose()
        $bitmap.Dispose()
        $fontTitle.Dispose()
        $font.Dispose()
        $fontBold.Dispose()
        $white.Dispose()
        $text.Dispose()
        $borderPen.Dispose()
    }
}

$manifestRows = Import-Csv -LiteralPath $ManifestPath
$featureRows = New-Object System.Collections.Generic.List[object]
$counter = 0
foreach ($row in $manifestRows) {
    $counter += 1
    $imagePath = Join-Path $DataRoot (Join-Path $row.split (Join-Path "images" $row.image))
    if (-not (Test-Path -LiteralPath $imagePath)) {
        throw "Missing image: $imagePath"
    }
    $metrics = [ImageConditionAnalyzer]::Analyze($imagePath, $AnalysisMaxSide)
    $featureRows.Add([pscustomobject]@{
        split = $row.split
        image = $row.image
        label = $row.label
        width = $metrics.OriginalWidth
        height = $metrics.OriginalHeight
        analysis_width = $metrics.AnalysisWidth
        analysis_height = $metrics.AnalysisHeight
        annotation_count = $row.annotation_count
        brightness_mean = Format-Number $metrics.BrightnessMean
        contrast_std = Format-Number $metrics.ContrastStd
        blur_laplacian_var = Format-Number $metrics.BlurLaplacianVar
        noise_estimate = Format-Number $metrics.NoiseEstimate
        saturation_mean = Format-Number $metrics.SaturationMean
        sharpness_mean = Format-Number $metrics.SharpnessMean
    }) | Out-Null

    if ($counter % 50 -eq 0) {
        Write-Host "Analyzed $counter / $($manifestRows.Count) images..."
    }
}

$featureRows | Export-Csv -LiteralPath $OutputCsvPath -NoTypeInformation -Encoding UTF8

$brightness = [double[]]@($featureRows | ForEach-Object { [double]$_.brightness_mean })
$contrast = [double[]]@($featureRows | ForEach-Object { [double]$_.contrast_std })
$blur = [double[]]@($featureRows | ForEach-Object { [double]$_.blur_laplacian_var })
$noise = [double[]]@($featureRows | ForEach-Object { [double]$_.noise_estimate })

Draw-Histogram -Values $brightness -Title "BRIGHTNESS DISTRIBUTION" -XLabel "mean grayscale intensity" -Path (Join-Path $FiguresDir "brightness_distribution.png")
Draw-Histogram -Values $contrast -Title "CONTRAST DISTRIBUTION" -XLabel "grayscale standard deviation" -Path (Join-Path $FiguresDir "contrast_distribution.png")
Draw-Histogram -Values $blur -Title "BLUR SCORE DISTRIBUTION" -XLabel "Laplacian variance" -Path (Join-Path $FiguresDir "blur_score_distribution.png")
Draw-Histogram -Values $noise -Title "NOISE ESTIMATE DISTRIBUTION" -XLabel "mean absolute local residual" -Path (Join-Path $FiguresDir "noise_estimate_distribution.png")
Draw-CorrelationHeatmap -Rows $featureRows -Path (Join-Path $FiguresDir "image_condition_correlation_heatmap.png")

$expectedFigures = @(
    "brightness_distribution.png",
    "contrast_distribution.png",
    "blur_score_distribution.png",
    "noise_estimate_distribution.png",
    "image_condition_correlation_heatmap.png"
)
foreach ($figure in $expectedFigures) {
    $figurePath = Join-Path $FiguresDir $figure
    if (-not (Test-Path -LiteralPath $figurePath) -or (Get-Item -LiteralPath $figurePath).Length -eq 0) {
        throw "Missing or empty Stage 4 figure: $figurePath"
    }
}

if ($featureRows.Count -ne 320) {
    throw "Expected 320 image condition rows, found $($featureRows.Count)"
}

Write-Host "Stage 4 image condition analysis completed."
Write-Host "Feature CSV: $OutputCsvPath"
Write-Host "Rows: $($featureRows.Count)"
Write-Host "Figures: $($expectedFigures -join ', ')"
