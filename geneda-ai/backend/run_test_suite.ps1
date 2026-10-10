Write-Host "Killing Python..."
Stop-Process -Name "python" -Force -ErrorAction SilentlyContinue
Start-Sleep 2

Write-Host "Starting Flask..."
Start-Process python app.py -NoNewWindow
Start-Sleep 5

Write-Host "Running Part 1..."
python test_workflow_p1.py

Write-Host "Killing Flask (Restarting)..."
Stop-Process -Name "python" -Force -ErrorAction SilentlyContinue
Start-Sleep 2

Write-Host "Starting Flask Again..."
Start-Process python app.py -NoNewWindow
Start-Sleep 5

Write-Host "Running Part 2..."
python test_workflow_p2.py

Write-Host "Test Suite Finished!"
