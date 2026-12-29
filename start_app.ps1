# One-command launcher for FastAPI Backend + Streamlit Frontend (Windows PowerShell)
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe. Run: python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt"
    exit 1
}

Write-Host "Starting FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $ProjectRoot `
    -PassThru

Start-Sleep -Seconds 3

Write-Host "Starting Streamlit Frontend on http://127.0.0.1:8501 ..." -ForegroundColor Green
try {
    & $PythonExe -m streamlit run (Join-Path $ProjectRoot "frontend\app.py") --server.port 8501 --server.address 127.0.0.1
}
finally {
    Write-Host "Stopping FastAPI Backend..." -ForegroundColor Yellow
    if ($backend -and -not $backend.HasExited) {
        Stop-Process -Id $backend.Id -Force -ErrorAction SilentlyContinue
    }
}
