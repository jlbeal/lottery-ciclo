# LOTTERY 5.0 - corre TODO para los 7 juegos, en orden. Un paso que falle NO detiene a los demas.
# Uso (PowerShell, en la carpeta del proyecto):   .\correr_todo.ps1
# Opciones: -Rapido (prueba corta)   -Juegos Chispazo,Tris (subconjunto)   -SaltarLab (omite el laboratorio de falsos positivos)   -Nucleos 5 (procesos de CPU en pasos 5, 7, 8, 9 y 19; Ryzen 5 7600X: 5)
param([switch]$Rapido, [string[]]$Juegos, [switch]$SaltarLab, [int]$Nucleos = 1)
$ErrorActionPreference = "Continue"
$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'
if (Test-Path ".\.venv\Scripts\Activate.ps1") { . .\.venv\Scripts\Activate.ps1 }
$env:LOTTERY_ORIGEN = "CLI"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"            # sin esto Python guarda la salida en bloques al usar tuberias y parece congelado
$env:TF_CPP_MIN_LOG_LEVEL = "3"          # silencia avisos de TensorFlow/absl (no son errores)
$env:TF_ENABLE_ONEDNN_OPTS = "0"
$logs = "logs_todo\" + (Get-Date -Format "yyyyMMdd-HHmmss")
New-Item -ItemType Directory -Force -Path $logs | Out-Null

$sj = ""; if ($Juegos) { $sj = " --juegos " + ($Juegos -join " ") }
$sr = ""; if ($Rapido) { $sr = " --rapido" }
$sn = ""; if ($Nucleos -gt 1) { $sn = " --nucleos $Nucleos" }

# (nombre, argumentos como UNA cadena). Se ejecutan via cmd para que los avisos de stderr no se vean como errores de PowerShell.
$pasos = New-Object System.Collections.ArrayList
function Add-Paso([string]$nombre, [string]$argumentos) { [void]$pasos.Add(@($nombre, $argumentos)) }

Add-Paso "01_gpu"                 "--info_gpu"
Add-Paso "02_actualizar_csvs"     ("--actualizar" + $sj)
Add-Paso "03_pipeline_datos"      ("--pipeline_datos" + $sj)
Add-Paso "04_reentrenar_todo"     ("--reentrenar --profundo --features_avanzadas" + $sj + $sr)
Add-Paso "05_forense_tesis"       ("--forense_tesis" + $sj + $sn)
Add-Paso "06_capa4"               ("--capa4" + $sj)
Add-Paso "07_signal_discovery"    ("--signal_discovery --modo_tesis" + $sj + $sn)
Add-Paso "08_forense_4_0"         ("--forense_4_0 --perfil_forense DEEP_RESEARCH --hipotesis_lab 5" + $sj + $sn)
Add-Paso "09_deteccion_temporal"  ("--deteccion_temporal --B_temporal 499" + $sj + $sn)
Add-Paso "10_forense_operativo"   ("--forense_operativo" + $sj)
Add-Paso "11_validacion_negativa" "--validacion_negativa"
Add-Paso "12_curvas_potencia"     "--curvas_potencia"
Add-Paso "13_escenarios_4_0"      "--escenarios_4_0 --reps_escenarios 20"
Add-Paso "14_economia"            ("--economia" + $sj)
Add-Paso "15_ganadores"           "--ganadores --aplicar_pesos"
Add-Paso "16_pronostico"          ("--pronostico" + $sj)
Add-Paso "17_evaluar"             ("--evaluar" + $sj)
Add-Paso "18_latex_tesis"         "--latex_2_0"
if (-not $SaltarLab) { Add-Paso "19_false_positive_lab" ("--false_positive_lab --reps_lab 200 --B_lab 199" + $sj + $sn) }

$resumen = @()
foreach ($p in $pasos) {
  $nombre = $p[0]; $argumentos = $p[1]
  Write-Host ""
  Write-Host "=== $nombre :: python lottery_master.py $argumentos ===" -ForegroundColor Cyan
  $t0 = Get-Date
  $logfile = "$logs\$nombre.log"
  cmd /c "python lottery_master.py $argumentos 2>&1" | Tee-Object -FilePath $logfile
  $codigo = $LASTEXITCODE
  $dur = [int]((Get-Date) - $t0).TotalSeconds
  if ($codigo -eq 0) { $est = "OK" } else { $est = "FALLO (codigo $codigo)" }
  $resumen += [pscustomobject]@{ paso = $nombre; estado = $est; segundos = $dur }
}
Write-Host ""
Write-Host "=== RESUMEN ===" -ForegroundColor Green
$resumen | Format-Table -AutoSize
$resumen | Export-Csv "$logs\resumen.csv" -NoTypeInformation -Encoding UTF8
Write-Host "Logs en $logs ; resultados en resultados\ ; abre la interfaz para ver el Tablero Maestro."
