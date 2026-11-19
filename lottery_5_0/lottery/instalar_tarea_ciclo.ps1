# Registra una tarea diaria de Windows que corre el ciclo sellado. Uso:  .\instalar_tarea_ciclo.ps1 [-Hora 07:30]
# - Despierta la PC si esta SUSPENDIDA/hibernada (no si esta apagada) y, si se perdio la hora, corre al volver (StartWhenAvailable).
# - La hora debe ser DESPUES de que se publiquen los sorteos del dia anterior y ANTES del primer sorteo del dia
#   (si corre tarde, el sorteo ya habria ocurrido y el sistema se niega a sellarlo: es la proteccion ex-ante).
# Quitar la tarea:  Unregister-ScheduledTask -TaskName LotteryCicloSellado -Confirm:$false
param([string]$Hora = "07:30")
$dir = $PSScriptRoot
$accion = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$dir\ciclo_sellado.ps1`"" -WorkingDirectory $dir
$disp = New-ScheduledTaskTrigger -Daily -At $Hora
$conf = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 2)
Register-ScheduledTask -TaskName "LotteryCicloSellado" -Action $accion -Trigger $disp -Settings $conf -Force | Out-Null
Get-ScheduledTask -TaskName "LotteryCicloSellado" | Format-List TaskName, State
