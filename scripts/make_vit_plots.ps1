Add-Type -AssemblyName System.Drawing

$outputDir = Join-Path $PSScriptRoot "..\results\runs\vit\scheduler\seed_8\plots"
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

$epochs = 1..25
$trainLoss = @(0.6563,0.2852,0.2080,0.1425,0.1168,0.1181,0.0964,0.0900,0.0985,0.0806,0.0762,0.0726,0.0646,0.0655,0.0597,0.0664,0.0464,0.0385,0.0415,0.0414,0.0413,0.0354,0.0320,0.0264,0.0240)
$valLoss = @(0.2511,0.1266,0.1369,0.1417,0.1016,0.1128,0.1142,0.0793,0.0359,0.0522,0.0327,0.0904,0.0286,0.0617,0.0470,0.0341,0.0191,0.0161,0.0190,0.0230,0.0196,0.0389,0.0217,0.0284,0.0172)
$trainAccuracy = @(0.7358,0.8970,0.9248,0.9491,0.9585,0.9590,0.9674,0.9688,0.9654,0.9702,0.9740,0.9742,0.9764,0.9786,0.9802,0.9769,0.9839,0.9869,0.9864,0.9867,0.9861,0.9885,0.9898,0.9911,0.9919)
$valAccuracy = @(0.9252,0.9581,0.9543,0.9523,0.9701,0.9623,0.9585,0.9734,0.9888,0.9823,0.9901,0.9703,0.9909,0.9808,0.9853,0.9893,0.9934,0.9948,0.9936,0.9928,0.9934,0.9873,0.9930,0.9915,0.9938)

function New-Plot {
    param(
        [string]$Path,
        [string]$Title,
        [string]$YLabel,
        [double[]]$Train,
        [double[]]$Validation,
        [double]$YMin,
        [double]$YMax,
        [string]$TrainLabel,
        [string]$ValidationLabel
    )

    $width = 1000
    $height = 620
    $left = 95
    $right = 35
    $top = 65
    $bottom = 85
    $plotWidth = $width - $left - $right
    $plotHeight = $height - $top - $bottom
    $bitmap = New-Object System.Drawing.Bitmap($width, $height)
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $graphics.Clear([System.Drawing.Color]::White)

    $titleFont = New-Object System.Drawing.Font("Arial", 16, [System.Drawing.FontStyle]::Bold)
    $labelFont = New-Object System.Drawing.Font("Arial", 11)
    $smallFont = New-Object System.Drawing.Font("Arial", 9)
    $black = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(35, 35, 35))
    $gridPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(225, 225, 225), 1)
    $axisPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(70, 70, 70), 1)
    $trainPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(31, 119, 180), 3)
    $valPen = New-Object System.Drawing.Pen([System.Drawing.Color]::FromArgb(214, 39, 40), 3)

    $titleSize = $graphics.MeasureString($Title, $titleFont)
    $graphics.DrawString($Title, $titleFont, $black, ($width - $titleSize.Width) / 2, 18)

    for ($i = 0; $i -le 5; $i++) {
        $fraction = $i / 5.0
        $y = $top + $plotHeight - ($fraction * $plotHeight)
        $graphics.DrawLine($gridPen, $left, $y, $left + $plotWidth, $y)
        $value = $YMin + ($YMax - $YMin) * $fraction
        $text = $value.ToString("0.00")
        $graphics.DrawString($text, $smallFont, $black, 25, $y - 8)
    }
    for ($i = 0; $i -le 5; $i++) {
        $x = $left + ($i / 5.0) * $plotWidth
        $graphics.DrawLine($gridPen, $x, $top, $x, $top + $plotHeight)
        $epoch = [Math]::Round(1 + ($i / 5.0) * 24)
        $graphics.DrawString($epoch.ToString(), $smallFont, $black, $x - 7, $top + $plotHeight + 10)
    }
    $graphics.DrawLine($axisPen, $left, $top, $left, $top + $plotHeight)
    $graphics.DrawLine($axisPen, $left, $top + $plotHeight, $left + $plotWidth, $top + $plotHeight)

    function Get-Point([int]$index, [double]$value) {
        $x = $left + ($index / ($epochs.Count - 1.0)) * $plotWidth
        $y = $top + $plotHeight - (($value - $YMin) / ($YMax - $YMin)) * $plotHeight
        return New-Object System.Drawing.PointF([float]$x, [float]$y)
    }
    $trainPoints = @()
    $valPoints = @()
    for ($i = 0; $i -lt $epochs.Count; $i++) {
        $trainPoints += Get-Point $i $Train[$i]
        $valPoints += Get-Point $i $Validation[$i]
    }
    $graphics.DrawLines($trainPen, $trainPoints)
    $graphics.DrawLines($valPen, $valPoints)

    $graphics.DrawString("Epoch", $labelFont, $black, $left + ($plotWidth / 2) - 25, $height - 42)
    $graphics.DrawString($YLabel, $labelFont, $black, 12, $top + ($plotHeight / 2) - 30)
    $graphics.DrawLine($trainPen, $width - 260, 35, $width - 225, 35)
    $graphics.DrawString($TrainLabel, $smallFont, $black, $width - 215, 28)
    $graphics.DrawLine($valPen, $width - 130, 35, $width - 95, 35)
    $graphics.DrawString($ValidationLabel, $smallFont, $black, $width - 85, 28)

    $bitmap.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png)
    $graphics.Dispose()
    $bitmap.Dispose()
}

New-Plot (Join-Path $outputDir "vit_scheduler_seed8_loss.png") "ViT scheduler: loss" "Loss" $trainLoss $valLoss 0.0 0.70 "Train" "Validation"
New-Plot (Join-Path $outputDir "vit_scheduler_seed8_accuracy.png") "ViT scheduler: accuracy" "Accuracy" $trainAccuracy $valAccuracy 0.70 1.0 "Train" "Validation"
