$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path $root 'results\fasterrcnn_eval'
$dest = Join-Path $root 'docs\reference_results'
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$images = @(Get-ChildItem -LiteralPath $source -Filter 'test_*.jpg' | Sort-Object Name)
if ($images.Count -ne 20) { throw "Expected 20 images, found $($images.Count)" }

Add-Type -AssemblyName System.Drawing
$thumb = 300
$captionHeight = 34
$columns = 4
$rows = [math]::Ceiling($images.Count / $columns)
$canvas = New-Object System.Drawing.Bitmap ($columns * $thumb), ($rows * ($thumb + $captionHeight))
$graphics = [System.Drawing.Graphics]::FromImage($canvas)
$graphics.Clear([System.Drawing.Color]::FromArgb(21, 27, 35))
$font = New-Object System.Drawing.Font('Arial', 12)
$textBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(240, 243, 246))
$captionBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(32, 40, 51))

for ($i = 0; $i -lt $images.Count; $i++) {
    $img = [System.Drawing.Image]::FromFile($images[$i].FullName)
    $col = $i % $columns
    $row = [math]::Floor($i / $columns)
    $left = $col * $thumb
    $top = $row * ($thumb + $captionHeight)
    $scale = [math]::Min($thumb / $img.Width, $thumb / $img.Height)
    $width = [int]($img.Width * $scale)
    $height = [int]($img.Height * $scale)
    $x = $left + [int](($thumb - $width) / 2)
    $y = $top + [int](($thumb - $height) / 2)
    $graphics.DrawImage($img, $x, $y, $width, $height)
    $graphics.FillRectangle($captionBrush, $left, $top + $thumb, $thumb, $captionHeight)
    $graphics.DrawString(('reference {0:d2}' -f ($i + 1)), $font, $textBrush, $left + 10, $top + $thumb + 8)
    $img.Dispose()

    $target = Join-Path $dest ('reference_detection_{0:d2}.jpg' -f ($i + 1))
    Copy-Item -LiteralPath $images[$i].FullName -Destination $target -Force
}

$collagePath = Join-Path $dest 'reference_detection_collage.jpg'
$canvas.Save($collagePath, [System.Drawing.Imaging.ImageFormat]::Jpeg)
$graphics.Dispose()
$canvas.Dispose()
$font.Dispose()
$textBrush.Dispose()
$captionBrush.Dispose()

Copy-Item (Join-Path $source 'metrics.png') (Join-Path $dest 'reference_metrics.png') -Force
Copy-Item (Join-Path $source 'precision_recall_curve.png') (Join-Path $dest 'reference_precision_recall.png') -Force
Write-Output "Created reference images and collage in $dest"
