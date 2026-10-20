param(
    [int]$Epochs = 100,
    [int]$Batch = 16,
    [string]$Device = ""
)
$python = "python"
$deviceArgs = @()
if ($Device -ne "") { $deviceArgs = @("--device", $Device) }
& $python -m src.train_yolo --name yolo11s_noaug --epochs $Epochs --batch $Batch --no-aug @deviceArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -m src.train_yolo --name yolo11s_aug --epochs $Epochs --batch $Batch @deviceArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python -m src.train_fasterrcnn --epochs 30 --batch 2 @deviceArgs
