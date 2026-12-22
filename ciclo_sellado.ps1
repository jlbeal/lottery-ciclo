# LOTTERY 5.0 - ciclo de predicciones selladas (un paso que falle NO detiene a los demas).
# Uso (PowerShell, en la carpeta del proyecto):   .\ciclo_sellado.ps1
# Opciones: -Juegos Chispazo,Tris (subconjunto)
# Orden: actualizar CSV -> pronostico (boletos pendientes) -> ciclo_sellado (evalua sellos vencidos y sella el siguiente concurso) -> informe_sellos
param([string[]]$Juegos)
$ErrorActionPreference = "Continue"
$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'
Set-Location -Path $PSScriptRoot
if (Test-Path ".\.venv\Scripts\Activate.ps1") { . .\.venv\Scripts\Activate.ps1 }
$env:LOTTERY_ORIGEN = "CLI"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:TF_CPP_MIN_LOG_LEVEL = "3"
$env:TF_ENABLE_ONEDNN_OPTS = "0"
$logs = "logs_ciclo\" + (Get-Date -Format "yyyyMMdd-HHmmss")
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$sj = ""; if ($Juegos) { $sj = " --juegos " + ($Juegos -join " ") }
$py = ".\.venv\Scripts\python.exe"; if (-not (Test-Path $py)) { $py = "python" }
$pasos = @(
  @("1_actualizar",      "--actualizar$sj"),
  @("2_pronostico",      "--pronostico$sj"),
  @("3_ciclo_sellado",   "--ciclo_sellado$sj"),
  @("4_informe_sellos",  "--informe_sellos$sj"),
  @("5_reporte_telegram","--reporte_telegram --logs_ciclo `"$logs`"$sj")
)
foreach ($p in $pasos) {
  $t0 = Get-Date
  Write-Host ("=== " + $p[0] + " ===")
  cmd /c "$py lottery_master.py $($p[1]) 2>&1" | Tee-Object -FilePath (Join-Path $logs ($p[0] + ".log"))
  Write-Host ("    codigo=" + $LASTEXITCODE + "  " + [int]((Get-Date) - $t0).TotalSeconds + " s")
}
Write-Host "Logs en $logs ; informe en informe_sellos.md (carpeta de salida del proyecto)"
