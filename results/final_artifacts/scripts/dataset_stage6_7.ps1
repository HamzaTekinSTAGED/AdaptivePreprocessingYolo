param(
    [int]$SampleSeed = 42
)

$ErrorActionPreference = "Stop"

$ScriptPath = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptPath "..")
$DataRoot = Join-Path $ProjectRoot "data"
$RawRoot = Join-Path $DataRoot "raw"
$ResultsRoot = Join-Path $ProjectRoot "results"
$CsvDir = Join-Path $ResultsRoot "csv"
$FiguresDir = Join-Path $ResultsRoot "figures"
$ManifestPath = Join-Path $CsvDir "dataset_split_manifest.csv"
$FeaturePath = Join-Path $CsvDir "image_condition_features.csv"
$DatasetManifestPath = Join-Path $CsvDir "preprocessed_dataset_manifest.csv"
$AdaptiveSelectionPath = Join-Path $CsvDir "adaptive_preprocessing_selection.csv"
$ComparisonGridPath = Join-Path $FiguresDir "preprocessing_comparison_grid.png"
$HistogramComparisonPath = Join-Path $FiguresDir "preprocessing_histogram_comparison.png"

if (-not (Test-Path -LiteralPath $ManifestPath)) {
    throw "Stage 2 manifest is missing: $ManifestPath"
}
if (-not (Test-Path -LiteralPath $FeaturePath)) {
    throw "Stage 4 image condition feature CSV is missing: $FeaturePath"
}

New-Item -ItemType Directory -Force -Path $CsvDir | Out-Null
New-Item -ItemType Directory -Force -Path $FiguresDir | Out-Null

Add-Type -AssemblyName System.Drawing

Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @"
using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;

public static class Stage67Preprocessor
{
    public static void SaveDatasetsForImage(
        string inputPath,
        string clahePath,
        string denoisePath,
        string sharpenPath,
        string gammaPath,
        string adaptivePath,
        string adaptiveBranch)
    {
        using (Bitmap source = Load24(inputPath))
        {
            Bitmap adaptive = null;
            try
            {
                using (Bitmap clahe = ApplyClahe(source))
                {
                    SaveBitmap(clahe, clahePath);
                    if (adaptiveBranch == "clahe") adaptive = Clone24(clahe);
                }
                using (Bitmap denoise = ApplyDenoise(source))
                {
                    SaveBitmap(denoise, denoisePath);
                    if (adaptiveBranch == "denoise") adaptive = Clone24(denoise);
                }
                using (Bitmap sharpen = ApplySharpen(source))
                {
                    SaveBitmap(sharpen, sharpenPath);
                    if (adaptiveBranch == "sharpen") adaptive = Clone24(sharpen);
                }
                using (Bitmap gamma = ApplyGamma(source, 0.75))
                {
                    SaveBitmap(gamma, gammaPath);
                    if (adaptiveBranch == "gamma") adaptive = Clone24(gamma);
                }
                if (adaptive == null)
                {
                    adaptive = Clone24(source);
                }
                SaveBitmap(adaptive, adaptivePath);
            }
            finally
            {
                if (adaptive != null) adaptive.Dispose();
            }
        }
    }

    public static void SaveVisualization(string inputPath, string gridPath, string histogramPath, string adaptiveBranch)
    {
        string[] branches = new string[] { "raw", "clahe", "denoise", "sharpen", "gamma", "adaptive" };
        string[] labels = new string[] { "raw", "CLAHE", "denoise", "sharpen", "gamma", "adaptive (" + adaptiveBranch + ")" };
        Color[] colors = new Color[] {
            Color.FromArgb(45, 45, 45),
            Color.FromArgb(65, 105, 225),
            Color.FromArgb(40, 150, 115),
            Color.FromArgb(204, 80, 62),
            Color.FromArgb(230, 126, 34),
            Color.FromArgb(155, 89, 182)
        };
        int[][] histograms = new int[branches.Length][];

        using (Bitmap source = Load24(inputPath))
        using (Bitmap canvas = new Bitmap(1500, 920, PixelFormat.Format24bppRgb))
        using (Graphics graphics = Graphics.FromImage(canvas))
        using (Brush white = new SolidBrush(Color.White))
        using (Brush titleBrush = new SolidBrush(Color.FromArgb(20, 20, 20)))
        using (Font titleFont = new Font("Arial", 18, FontStyle.Bold))
        using (Font labelFont = new Font("Arial", 12, FontStyle.Bold))
        using (Pen borderPen = new Pen(Color.FromArgb(210, 210, 210), 1))
        {
            graphics.SmoothingMode = SmoothingMode.HighQuality;
            graphics.InterpolationMode = InterpolationMode.HighQualityBicubic;
            graphics.PixelOffsetMode = PixelOffsetMode.HighQuality;
            graphics.FillRectangle(white, 0, 0, canvas.Width, canvas.Height);
            graphics.DrawString("Visual comparison of preprocessing branches", titleFont, titleBrush, 35, 25);

            for (int i = 0; i < branches.Length; i++)
            {
                using (Bitmap processed = ProcessBranch(source, branches[i] == "adaptive" ? adaptiveBranch : branches[i]))
                {
                    histograms[i] = Histogram(processed);
                    int col = i % 3;
                    int row = i / 3;
                    int tileX = 35 + col * 485;
                    int tileY = 78 + row * 410;
                    graphics.DrawRectangle(borderPen, tileX, tileY, 450, 375);
                    graphics.DrawString(labels[i], labelFont, titleBrush, tileX + 12, tileY + 10);
                    DrawContained(graphics, processed, new Rectangle(tileX + 12, tileY + 42, 426, 318));
                }
            }
            EnsureParent(gridPath);
            SaveBitmap(canvas, gridPath);
        }

        SaveHistogram(histograms, labels, colors, histogramPath);
    }

    private static Bitmap ProcessBranch(Bitmap source, string branch)
    {
        switch (branch)
        {
            case "raw": return Clone24(source);
            case "clahe": return ApplyClahe(source);
            case "denoise": return ApplyDenoise(source);
            case "sharpen": return ApplySharpen(source);
            case "gamma": return ApplyGamma(source, 0.75);
            default: return Clone24(source);
        }
    }

    private static Bitmap Load24(string path)
    {
        using (Image image = Image.FromFile(path))
        {
            Bitmap bitmap = new Bitmap(image.Width, image.Height, PixelFormat.Format24bppRgb);
            using (Graphics graphics = Graphics.FromImage(bitmap))
            {
                graphics.InterpolationMode = InterpolationMode.HighQualityBicubic;
                graphics.DrawImage(image, 0, 0, image.Width, image.Height);
            }
            return bitmap;
        }
    }

    private static Bitmap Clone24(Bitmap source)
    {
        Bitmap clone = new Bitmap(source.Width, source.Height, PixelFormat.Format24bppRgb);
        using (Graphics graphics = Graphics.FromImage(clone))
        {
            graphics.DrawImage(source, 0, 0, source.Width, source.Height);
        }
        return clone;
    }

    private static byte[] ReadBytes(Bitmap bitmap, out int stride)
    {
        Rectangle rect = new Rectangle(0, 0, bitmap.Width, bitmap.Height);
        BitmapData data = bitmap.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        stride = Math.Abs(data.Stride);
        byte[] bytes = new byte[stride * bitmap.Height];
        Marshal.Copy(data.Scan0, bytes, 0, bytes.Length);
        bitmap.UnlockBits(data);
        return bytes;
    }

    private static Bitmap FromBytes(byte[] bytes, int width, int height, int stride)
    {
        Bitmap bitmap = new Bitmap(width, height, PixelFormat.Format24bppRgb);
        Rectangle rect = new Rectangle(0, 0, width, height);
        BitmapData data = bitmap.LockBits(rect, ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        int targetStride = Math.Abs(data.Stride);
        if (targetStride == stride)
        {
            Marshal.Copy(bytes, 0, data.Scan0, bytes.Length);
        }
        else
        {
            byte[] packed = new byte[targetStride * height];
            for (int y = 0; y < height; y++)
            {
                Buffer.BlockCopy(bytes, y * stride, packed, y * targetStride, Math.Min(stride, targetStride));
            }
            Marshal.Copy(packed, 0, data.Scan0, packed.Length);
        }
        bitmap.UnlockBits(data);
        return bitmap;
    }

    private static Bitmap ApplyGamma(Bitmap source, double gamma)
    {
        int stride;
        byte[] src = ReadBytes(source, out stride);
        byte[] dst = new byte[src.Length];
        byte[] table = new byte[256];
        for (int i = 0; i < 256; i++)
        {
            table[i] = ClipByte(Math.Pow(i / 255.0, gamma) * 255.0);
        }
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = table[src[i]];
        }
        return FromBytes(dst, source.Width, source.Height, stride);
    }

    private static Bitmap ApplyDenoise(Bitmap source)
    {
        int stride;
        byte[] src = ReadBytes(source, out stride);
        byte[] dst = new byte[src.Length];
        Buffer.BlockCopy(src, 0, dst, 0, src.Length);
        int width = source.Width;
        int height = source.Height;
        int[] kernel = new int[] { 1, 2, 1, 2, 4, 2, 1, 2, 1 };

        for (int y = 1; y < height - 1; y++)
        {
            for (int x = 1; x < width - 1; x++)
            {
                int outOffset = y * stride + x * 3;
                for (int c = 0; c < 3; c++)
                {
                    int sum = 0;
                    int k = 0;
                    for (int yy = -1; yy <= 1; yy++)
                    {
                        int row = (y + yy) * stride;
                        for (int xx = -1; xx <= 1; xx++)
                        {
                            sum += src[row + (x + xx) * 3 + c] * kernel[k++];
                        }
                    }
                    dst[outOffset + c] = (byte)(sum / 16);
                }
            }
        }
        return FromBytes(dst, width, height, stride);
    }

    private static Bitmap ApplySharpen(Bitmap source)
    {
        int stride;
        byte[] src = ReadBytes(source, out stride);
        byte[] blurred;
        using (Bitmap denoised = ApplyDenoise(source))
        {
            int blurredStride;
            blurred = ReadBytes(denoised, out blurredStride);
        }
        byte[] dst = new byte[src.Length];
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = ClipByte(src[i] + 1.35 * (src[i] - blurred[i]));
        }
        return FromBytes(dst, source.Width, source.Height, stride);
    }

    private static Bitmap ApplyClahe(Bitmap source)
    {
        int stride;
        byte[] src = ReadBytes(source, out stride);
        int width = source.Width;
        int height = source.Height;
        byte[] luminance = new byte[width * height];
        for (int y = 0; y < height; y++)
        {
            int row = y * stride;
            for (int x = 0; x < width; x++)
            {
                int offset = row + x * 3;
                int b = src[offset];
                int g = src[offset + 1];
                int r = src[offset + 2];
                luminance[y * width + x] = ClipByte(0.299 * r + 0.587 * g + 0.114 * b);
            }
        }

        int tilesX = 8;
        int tilesY = 8;
        byte[][] maps = new byte[tilesX * tilesY][];
        for (int ty = 0; ty < tilesY; ty++)
        {
            int y0 = ty * height / tilesY;
            int y1 = (ty + 1) * height / tilesY;
            for (int tx = 0; tx < tilesX; tx++)
            {
                int x0 = tx * width / tilesX;
                int x1 = (tx + 1) * width / tilesX;
                maps[ty * tilesX + tx] = BuildContrastLimitedMap(luminance, width, x0, x1, y0, y1, 2.0);
            }
        }

        byte[] dst = new byte[src.Length];
        Buffer.BlockCopy(src, 0, dst, 0, src.Length);
        for (int y = 0; y < height; y++)
        {
            double fy = ((y + 0.5) * tilesY / height) - 0.5;
            int yLow = (int)Math.Floor(fy);
            double wy = fy - yLow;
            if (yLow < 0) { yLow = 0; wy = 0; }
            int yHigh = Math.Min(tilesY - 1, yLow + 1);

            for (int x = 0; x < width; x++)
            {
                double fx = ((x + 0.5) * tilesX / width) - 0.5;
                int xLow = (int)Math.Floor(fx);
                double wx = fx - xLow;
                if (xLow < 0) { xLow = 0; wx = 0; }
                int xHigh = Math.Min(tilesX - 1, xLow + 1);

                int oldLum = luminance[y * width + x];
                double top = maps[yLow * tilesX + xLow][oldLum] * (1.0 - wx) + maps[yLow * tilesX + xHigh][oldLum] * wx;
                double bottom = maps[yHigh * tilesX + xLow][oldLum] * (1.0 - wx) + maps[yHigh * tilesX + xHigh][oldLum] * wx;
                double newLum = top * (1.0 - wy) + bottom * wy;
                double scale = oldLum < 1 ? 0.0 : newLum / oldLum;

                int offset = y * stride + x * 3;
                if (oldLum < 1)
                {
                    byte value = ClipByte(newLum);
                    dst[offset] = value;
                    dst[offset + 1] = value;
                    dst[offset + 2] = value;
                }
                else
                {
                    dst[offset] = ClipByte(src[offset] * scale);
                    dst[offset + 1] = ClipByte(src[offset + 1] * scale);
                    dst[offset + 2] = ClipByte(src[offset + 2] * scale);
                }
            }
        }
        return FromBytes(dst, width, height, stride);
    }

    private static byte[] BuildContrastLimitedMap(byte[] luminance, int width, int x0, int x1, int y0, int y1, double clipLimit)
    {
        int[] hist = new int[256];
        for (int y = y0; y < y1; y++)
        {
            int row = y * width;
            for (int x = x0; x < x1; x++)
            {
                hist[luminance[row + x]]++;
            }
        }
        int pixels = Math.Max(1, (x1 - x0) * (y1 - y0));
        int clip = Math.Max(1, (int)(clipLimit * pixels / 256.0));
        int clipped = 0;
        for (int i = 0; i < 256; i++)
        {
            if (hist[i] > clip)
            {
                clipped += hist[i] - clip;
                hist[i] = clip;
            }
        }
        int redistribute = clipped / 256;
        int remainder = clipped % 256;
        for (int i = 0; i < 256; i++)
        {
            hist[i] += redistribute;
            if (i < remainder) hist[i]++;
        }

        byte[] map = new byte[256];
        int cdf = 0;
        for (int i = 0; i < 256; i++)
        {
            cdf += hist[i];
            map[i] = ClipByte((cdf * 255.0) / pixels);
        }
        return map;
    }

    private static int[] Histogram(Bitmap bitmap)
    {
        int stride;
        byte[] src = ReadBytes(bitmap, out stride);
        int[] hist = new int[256];
        for (int y = 0; y < bitmap.Height; y++)
        {
            int row = y * stride;
            for (int x = 0; x < bitmap.Width; x++)
            {
                int offset = row + x * 3;
                int lum = ClipByte(0.299 * src[offset + 2] + 0.587 * src[offset + 1] + 0.114 * src[offset]);
                hist[lum]++;
            }
        }
        return hist;
    }

    private static void SaveHistogram(int[][] histograms, string[] labels, Color[] colors, string path)
    {
        using (Bitmap canvas = new Bitmap(1200, 760, PixelFormat.Format24bppRgb))
        using (Graphics graphics = Graphics.FromImage(canvas))
        using (Brush white = new SolidBrush(Color.White))
        using (Brush textBrush = new SolidBrush(Color.FromArgb(20, 20, 20)))
        using (Font titleFont = new Font("Arial", 18, FontStyle.Bold))
        using (Font font = new Font("Arial", 10, FontStyle.Regular))
        using (Pen axisPen = new Pen(Color.FromArgb(45, 45, 45), 1.5f))
        using (Pen gridPen = new Pen(Color.FromArgb(225, 225, 225), 1f))
        {
            graphics.SmoothingMode = SmoothingMode.AntiAlias;
            graphics.FillRectangle(white, 0, 0, canvas.Width, canvas.Height);
            graphics.DrawString("Histogram comparison before and after preprocessing (log scale)", titleFont, textBrush, 70, 30);
            int left = 80, top = 95, right = 920, bottom = 620;
            int max = 1;
            foreach (int[] hist in histograms)
            {
                foreach (int count in hist) if (count > max) max = count;
            }
            double maxLog = Math.Log10(max + 1.0);
            for (int step = 0; step <= 5; step++)
            {
                int y = bottom - (bottom - top) * step / 5;
                graphics.DrawLine(gridPen, left, y, right, y);
                graphics.DrawString((maxLog * step / 5.0).ToString("0.0"), font, textBrush, 20, y - 8);
            }
            graphics.DrawLine(axisPen, left, top, left, bottom);
            graphics.DrawLine(axisPen, left, bottom, right, bottom);
            graphics.DrawString("intensity", font, textBrush, 470, bottom + 45);
            graphics.DrawString("log pixel count", font, textBrush, 14, 68);
            graphics.DrawString("0", font, textBrush, left - 5, bottom + 12);
            graphics.DrawString("255", font, textBrush, right - 25, bottom + 12);

            graphics.SetClip(new Rectangle(left, top, right - left, bottom - top));
            for (int h = 0; h < histograms.Length; h++)
            {
                using (Pen pen = new Pen(colors[h], 2.0f))
                {
                    PointF[] points = new PointF[256];
                    for (int i = 0; i < 256; i++)
                    {
                        float x = left + (right - left) * i / 255f;
                        float y = bottom - (float)((bottom - top) * Math.Log10(histograms[h][i] + 1.0) / maxLog);
                        points[i] = new PointF(x, y);
                    }
                    graphics.DrawLines(pen, points);
                }
            }
            graphics.ResetClip();

            for (int h = 0; h < histograms.Length; h++)
            {
                using (Brush brush = new SolidBrush(colors[h]))
                {
                    int legendY = 120 + h * 38;
                    graphics.FillRectangle(brush, 960, legendY, 22, 22);
                    graphics.DrawString(labels[h], font, textBrush, 992, legendY + 2);
                }
            }
            EnsureParent(path);
            SaveBitmap(canvas, path);
        }
    }

    private static void DrawContained(Graphics graphics, Bitmap image, Rectangle area)
    {
        double scale = Math.Min(area.Width / (double)image.Width, area.Height / (double)image.Height);
        int width = Math.Max(1, (int)Math.Round(image.Width * scale));
        int height = Math.Max(1, (int)Math.Round(image.Height * scale));
        int x = area.X + (area.Width - width) / 2;
        int y = area.Y + (area.Height - height) / 2;
        graphics.DrawImage(image, x, y, width, height);
    }

    private static void SaveBitmap(Bitmap bitmap, string path)
    {
        EnsureParent(path);
        if (File.Exists(path)) File.Delete(path);
        string extension = Path.GetExtension(path).ToLowerInvariant();
        if (extension == ".jpg" || extension == ".jpeg")
        {
            ImageCodecInfo codec = GetEncoder(ImageFormat.Jpeg);
            using (EncoderParameters parameters = new EncoderParameters(1))
            {
                parameters.Param[0] = new EncoderParameter(System.Drawing.Imaging.Encoder.Quality, 90L);
                bitmap.Save(path, codec, parameters);
            }
        }
        else
        {
            bitmap.Save(path, ImageFormat.Png);
        }
    }

    private static ImageCodecInfo GetEncoder(ImageFormat format)
    {
        ImageCodecInfo[] codecs = ImageCodecInfo.GetImageDecoders();
        foreach (ImageCodecInfo codec in codecs)
        {
            if (codec.FormatID == format.Guid) return codec;
        }
        return null;
    }

    private static void EnsureParent(string path)
    {
        string parent = Path.GetDirectoryName(path);
        if (!Directory.Exists(parent)) Directory.CreateDirectory(parent);
    }

    private static byte ClipByte(double value)
    {
        if (value <= 0) return 0;
        if (value >= 255) return 255;
        return (byte)Math.Round(value);
    }
}
"@

function Get-AdaptiveBranch {
    param([object]$FeatureRow)

    $brightness = [double]$FeatureRow.brightness_mean
    $contrast = [double]$FeatureRow.contrast_std
    $blur = [double]$FeatureRow.blur_laplacian_var
    $noise = [double]$FeatureRow.noise_estimate

    if ($brightness -lt 80.0) {
        return "gamma"
    }
    if ($contrast -lt 20.0) {
        return "clahe"
    }
    if ($noise -gt 2.85) {
        return "denoise"
    }
    if ($blur -lt 150.0) {
        return "sharpen"
    }
    return "raw"
}

function Get-StableHash {
    param([string]$Value)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Value)
        return [System.BitConverter]::ToString($sha.ComputeHash($bytes)).Replace("-", "")
    }
    finally {
        $sha.Dispose()
    }
}

function Copy-LabelsForBranch {
    param([string]$Branch)

    foreach ($split in @("train", "valid", "test")) {
        $sourceDir = Join-Path $RawRoot (Join-Path $split "labels")
        $targetDir = Join-Path $DataRoot (Join-Path $Branch (Join-Path $split "labels"))
        New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
        foreach ($label in Get-ChildItem -LiteralPath $sourceDir -Filter "*.txt") {
            Copy-Item -LiteralPath $label.FullName -Destination (Join-Path $targetDir $label.Name) -Force
        }
    }
}

function Write-DataYamlForBranch {
    param([string]$Branch)

    $rawYaml = Get-Content -Raw -LiteralPath (Join-Path $RawRoot "data.yaml")
    $targetYaml = Join-Path $DataRoot (Join-Path $Branch "data.yaml")
    Set-Content -LiteralPath $targetYaml -Value $rawYaml -Encoding UTF8
}

function Assert-BranchDataset {
    param([string]$Branch)

    foreach ($split in @("train", "valid", "test")) {
        $rawImages = @(Get-ChildItem -LiteralPath (Join-Path $RawRoot (Join-Path $split "images")) -File)
        $rawLabels = @(Get-ChildItem -LiteralPath (Join-Path $RawRoot (Join-Path $split "labels")) -Filter "*.txt")
        $branchImages = @(Get-ChildItem -LiteralPath (Join-Path $DataRoot (Join-Path $Branch (Join-Path $split "images"))) -File)
        $branchLabels = @(Get-ChildItem -LiteralPath (Join-Path $DataRoot (Join-Path $Branch (Join-Path $split "labels"))) -Filter "*.txt")
        if ($branchImages.Count -ne $rawImages.Count) {
            throw "$Branch/$split image count mismatch: $($branchImages.Count) != $($rawImages.Count)"
        }
        if ($branchLabels.Count -ne $rawLabels.Count) {
            throw "$Branch/$split label count mismatch: $($branchLabels.Count) != $($rawLabels.Count)"
        }
        $rawLabelNames = @($rawLabels | ForEach-Object { $_.Name } | Sort-Object)
        $branchLabelNames = @($branchLabels | ForEach-Object { $_.Name } | Sort-Object)
        if (($rawLabelNames -join "|") -ne ($branchLabelNames -join "|")) {
            throw "$Branch/$split label names do not match raw labels"
        }
    }
    $yamlPath = Join-Path $DataRoot (Join-Path $Branch "data.yaml")
    if (-not (Test-Path -LiteralPath $yamlPath)) {
        throw "Missing data.yaml for $Branch"
    }
}

$manifestRows = @(Import-Csv -LiteralPath $ManifestPath)
$featureRows = @(Import-Csv -LiteralPath $FeaturePath)
$featuresByKey = @{}
foreach ($feature in $featureRows) {
    $featuresByKey["$($feature.split)|$($feature.image)"] = $feature
}

$branches = @("clahe", "denoise", "sharpen", "gamma", "adaptive")
foreach ($branch in $branches) {
    foreach ($split in @("train", "valid", "test")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $DataRoot (Join-Path $branch (Join-Path $split "images"))) | Out-Null
        New-Item -ItemType Directory -Force -Path (Join-Path $DataRoot (Join-Path $branch (Join-Path $split "labels"))) | Out-Null
    }
    Copy-LabelsForBranch -Branch $branch
    Write-DataYamlForBranch -Branch $branch
}

$adaptiveSelections = New-Object System.Collections.Generic.List[object]
$processed = 0
$skipped = 0
foreach ($row in $manifestRows) {
    $key = "$($row.split)|$($row.image)"
    if (-not $featuresByKey.ContainsKey($key)) {
        throw "Missing Stage 4 features for $key"
    }
    $adaptiveBranch = Get-AdaptiveBranch $featuresByKey[$key]
    $adaptiveSelections.Add([pscustomobject]@{
        split = $row.split
        image = $row.image
        selected_branch = $adaptiveBranch
        brightness_mean = $featuresByKey[$key].brightness_mean
        contrast_std = $featuresByKey[$key].contrast_std
        blur_laplacian_var = $featuresByKey[$key].blur_laplacian_var
        noise_estimate = $featuresByKey[$key].noise_estimate
    }) | Out-Null

    $inputPath = Join-Path $RawRoot (Join-Path $row.split (Join-Path "images" $row.image))
    $clahePath = Join-Path $DataRoot (Join-Path "clahe" (Join-Path $row.split (Join-Path "images" $row.image)))
    $denoisePath = Join-Path $DataRoot (Join-Path "denoise" (Join-Path $row.split (Join-Path "images" $row.image)))
    $sharpenPath = Join-Path $DataRoot (Join-Path "sharpen" (Join-Path $row.split (Join-Path "images" $row.image)))
    $gammaPath = Join-Path $DataRoot (Join-Path "gamma" (Join-Path $row.split (Join-Path "images" $row.image)))
    $adaptivePath = Join-Path $DataRoot (Join-Path "adaptive" (Join-Path $row.split (Join-Path "images" $row.image)))
    $outputs = @($clahePath, $denoisePath, $sharpenPath, $gammaPath, $adaptivePath)
    $alreadyDone = $true
    foreach ($outputPath in $outputs) {
        if (-not (Test-Path -LiteralPath $outputPath) -or (Get-Item -LiteralPath $outputPath).Length -eq 0) {
            $alreadyDone = $false
            break
        }
    }
    if ($alreadyDone) {
        $skipped += 1
        if (($skipped % 25) -eq 0) {
            Write-Host "Skipped $skipped already processed source images..."
        }
        continue
    }

    [Stage67Preprocessor]::SaveDatasetsForImage(
        $inputPath,
        $clahePath,
        $denoisePath,
        $sharpenPath,
        $gammaPath,
        $adaptivePath,
        $adaptiveBranch
    )

    $processed += 1
    if ($processed % 25 -eq 0) {
        Write-Host "Processed $processed / $($manifestRows.Count) source images into preprocessing datasets..."
    }
}

$adaptiveSelections | Export-Csv -LiteralPath $AdaptiveSelectionPath -NoTypeInformation -Encoding UTF8

$sampleRow = $manifestRows |
    Where-Object { $_.split -eq "valid" } |
    Sort-Object @{ Expression = { Get-StableHash "$SampleSeed|$($_.split)|$($_.image)" } } |
    Select-Object -First 1
if (-not $sampleRow) {
    $sampleRow = $manifestRows | Select-Object -First 1
}
$sampleKey = "$($sampleRow.split)|$($sampleRow.image)"
$sampleAdaptiveBranch = Get-AdaptiveBranch $featuresByKey[$sampleKey]
$samplePath = Join-Path $RawRoot (Join-Path $sampleRow.split (Join-Path "images" $sampleRow.image))
[Stage67Preprocessor]::SaveVisualization($samplePath, $ComparisonGridPath, $HistogramComparisonPath, $sampleAdaptiveBranch)

$datasetRows = New-Object System.Collections.Generic.List[object]
foreach ($branch in @("raw", "clahe", "denoise", "sharpen", "gamma", "adaptive")) {
    $root = if ($branch -eq "raw") { $RawRoot } else { Join-Path $DataRoot $branch }
    foreach ($split in @("train", "valid", "test")) {
        $imageCount = @(Get-ChildItem -LiteralPath (Join-Path $root (Join-Path $split "images")) -File).Count
        $labelCount = @(Get-ChildItem -LiteralPath (Join-Path $root (Join-Path $split "labels")) -Filter "*.txt").Count
        $datasetRows.Add([pscustomobject]@{
            dataset = $branch
            split = $split
            image_count = $imageCount
            label_count = $labelCount
            data_yaml = Join-Path $root "data.yaml"
        }) | Out-Null
    }
}
$datasetRows | Export-Csv -LiteralPath $DatasetManifestPath -NoTypeInformation -Encoding UTF8

foreach ($branch in $branches) {
    Assert-BranchDataset -Branch $branch
}

if (-not (Test-Path -LiteralPath $ComparisonGridPath) -or (Get-Item -LiteralPath $ComparisonGridPath).Length -eq 0) {
    throw "Missing preprocessing comparison grid"
}
if (-not (Test-Path -LiteralPath $HistogramComparisonPath) -or (Get-Item -LiteralPath $HistogramComparisonPath).Length -eq 0) {
    throw "Missing preprocessing histogram comparison"
}

Write-Host "Stage 6 and Stage 7 completed."
Write-Host "Newly processed source images: $processed"
Write-Host "Skipped existing source images: $skipped"
Write-Host "Preprocessing comparison grid: $ComparisonGridPath"
Write-Host "Histogram comparison: $HistogramComparisonPath"
Write-Host "Preprocessed dataset manifest: $DatasetManifestPath"
Write-Host "Adaptive selection CSV: $AdaptiveSelectionPath"
