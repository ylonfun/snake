param(
    [string]$Opp = "scripted",
    [string]$Genome = "",
    [int]$Games = 300,
    [int]$Workers = 12,
    [int]$Seed = 2000
)
# 跑一个对手的全部计划方案（纯计划 / 混合 / 交替 / 分块 / 随机深度），结果追加到 _scratch\plan_mix_<opp>.json
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = $root
$env:SDL_VIDEODRIVER = 'dummy'
$py = Join-Path $root '.venv\Scripts\python.exe'
$out = Join-Path $root "_scratch\plan_mix_$Opp.json"

$center = 'spin 6.283; steer auto'
$block = 'spin 6.283; navif 0 -7; spin 6.283; steer auto'

$configs = @(
    @{ name = 'pure-center'; plans = @($center); weights = @(); extra = @() },
    @{ name = 'pure-block'; plans = @($block); weights = @(); extra = @() },
    @{ name = 'mix5050'; plans = @($center, $block); weights = @('0.5', '0.5'); extra = @('--scheme', 'iid') },
    @{ name = 'mix3070'; plans = @($center, $block); weights = @('0.3', '0.7'); extra = @('--scheme', 'iid') },
    @{ name = 'mix7030'; plans = @($center, $block); weights = @('0.7', '0.3'); extra = @('--scheme', 'iid') },
    @{ name = 'alternate'; plans = @($center, $block); weights = @('0.5', '0.5'); extra = @('--scheme', 'alternate') },
    @{ name = 'chunked'; plans = @($center, $block); weights = @('0.5', '0.5'); extra = @('--scheme', 'block') },
    @{ name = 'randY'; plans = @($block); weights = @(); extra = @('--random-y', '-8', '-2') }
)

foreach ($cfg in $configs) {
    $argv = @('_scratch\plan_mix_eval.py', '--games', "$Games", '--workers', "$Workers",
              '--seed', "$Seed", '--names', $cfg.name, '--out', $out)
    foreach ($plan in $cfg.plans) { $argv += '--plan'; $argv += $plan }
    foreach ($w in $cfg.weights) { $argv += '--weights'; $argv += $w }
    $argv += $cfg.extra
    if ($Genome -ne "") { $argv += '--mouse-genome'; $argv += $Genome }
    $t0 = Get-Date
    & $py @argv 2>&1 | Select-Object -Last 8
    Write-Output ("[{0}] {1} 用时 {2:N1}s" -f $Opp, $cfg.name, ((Get-Date) - $t0).TotalSeconds)
}
