﻿# 一键验证脚本：把"起服务 + 跑接口测试 + 跑效果冒烟"固化成一条命令
#
# 用法：
#   .\run_all_tests.ps1                  # 全跑（含效果冒烟，约 1.5 分钟，会产生几次 AI 调用）
#   .\run_all_tests.ps1 -SkipSmoke       # 只跑接口测试（0.5 秒，零成本）
#   .\run_all_tests.ps1 -KeepServer      # 跑完不关闭被测服务
#
# 为什么要有这个脚本：手动跑的时候有四个环节容易出错
#   1. 忘了杀掉旧进程  -> 改完代码测的还是旧服务
#   2. 忘了注入环境变量 -> 服务起不来或读不到 key
#   3. 忘了设 RAG_API_URL / EVAL_API_TOKEN -> 评测打错地址或被 401 拒绝
#   4. 服务没起完就跑测试 -> 全部连接失败，看着像系统崩了
# 脚本把这些步骤固定下来，让"验证"变成不会出错的单一动作。

param(
    [switch]$SkipSmoke,
    [switch]$KeepServer
)

$ErrorActionPreference = "Stop"

$PortDir  = $PSScriptRoot
$EvalDir  = Join-Path (Split-Path $PortDir -Parent) "RAG_LLM_Evaluation"
$TestsDir = Join-Path $PortDir "tests"
$Python   = Join-Path $EvalDir ".venv\Scripts\python.exe"
$EnvFile  = Join-Path $EvalDir ".env"
$BaseUrl  = "http://127.0.0.1:5000"
$ServerLog = Join-Path $PortDir "server_run.log"

function Write-Stage($text) {
    Write-Host ""
    Write-Host ("=" * 60) -ForegroundColor DarkGray
    Write-Host $text -ForegroundColor Cyan
    Write-Host ("=" * 60) -ForegroundColor DarkGray
}

function Stop-PortServer {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*app.py*" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

# ---------- 阶段 1：环境准备 ----------
Write-Stage "阶段 1/3  环境准备"

if (-not (Test-Path $Python)) { Write-Host "找不到虚拟环境：$Python" -ForegroundColor Red; exit 2 }
if (-not (Test-Path $EnvFile)) { Write-Host "找不到配置文件：$EnvFile" -ForegroundColor Red; exit 2 }

Write-Host "清理可能残留的服务进程 ..."
Stop-PortServer
Start-Sleep -Seconds 2

# 服务配置由 app.py 自己从 port_rag\.env 加载，脚本不再向子进程注入环境变量。
# 踩过的坑：Start-Process 未能稳定继承父进程注入的 EVAL_API_TOKEN，
# 导致评测接口 401，所有指标计算失败（表现为 KeyError: 'retrieved_docs'）。
# 这里只读取令牌，供 pytest 进程里的 utils.py 放请求头。
$PortEnv = Join-Path $PortDir ".env"
$EvalToken = ""
if (Test-Path $PortEnv) {
    Get-Content $PortEnv | ForEach-Object {
        if ($_ -match '^\s*EVAL_API_TOKEN\s*=\s*(.+?)\s*$') { $EvalToken = $matches[1] }
    }
}
$env:EVAL_API_TOKEN = $EvalToken
$env:PORT_RAG_URL = $BaseUrl

if (-not $EvalToken) {
    Write-Host "警告：port_rag\.env 里没有 EVAL_API_TOKEN，评测接口会拒绝一切调用" -ForegroundColor Yellow
}

Write-Host "启动被测服务 ..."
$proc = Start-Process -FilePath $Python `
    -ArgumentList "app.py" `
    -WorkingDirectory $PortDir `
    -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $ServerLog `
    -RedirectStandardError ($ServerLog + ".err")

# 轮询健康检查：不要用固定 sleep，服务启动时间不稳定
$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    try {
        $resp = Invoke-WebRequest -Uri "$BaseUrl/login" -TimeoutSec 2 -UseBasicParsing
        if ($resp.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 1
}
if (-not $ready) {
    Write-Host "服务启动失败，日志尾部：" -ForegroundColor Red
    if (Test-Path $ServerLog) { Get-Content $ServerLog -Tail 15 }
    Stop-PortServer
    exit 2
}
Write-Host "服务已就绪：$BaseUrl（pid=$($proc.Id)）" -ForegroundColor Green

# 鉴权自检：用空问题探一下评测接口。
# 空问题会在参数校验阶段返回 400（不触发 AI 调用，零成本）；
# 如果返回 401，说明两侧 token 不一致，直接停下比跑到一半失败更好查。
if ($EvalToken) {
    try {
        Invoke-WebRequest -Uri "$BaseUrl/api/eval/ask" -Method POST `
            -ContentType "application/json" `
            -Headers @{ "X-Eval-Token" = $EvalToken } `
            -Body '{"question":""}' -UseBasicParsing -TimeoutSec 10 | Out-Null
        Write-Host "警告：评测接口对空问题未返回 400，参数校验可能失效" -ForegroundColor Yellow
    } catch {
        $code = $_.Exception.Response.StatusCode.value__
        if ($code -eq 400) {
            Write-Host "评测接口鉴权自检通过（空问题返回 400）" -ForegroundColor Green
        } elseif ($code -eq 401) {
            Write-Host "评测接口鉴权失败（401）：port_rag\.env 与 RAG_LLM_Evaluation\.env 的 EVAL_API_TOKEN 不一致" -ForegroundColor Red
            Stop-PortServer
            exit 2
        } else {
            Write-Host "评测接口返回 $code，请人工确认" -ForegroundColor Yellow
        }
    }
}

# ---------- 阶段 2：接口测试 ----------
Write-Stage "阶段 2/3  接口测试（零 AI 调用）"
Push-Location $TestsDir
& $Python -m pytest . -q --tb=short
$apiExit = $LASTEXITCODE
Pop-Location

# ---------- 阶段 3：效果冒烟 ----------
$smokeExit = 0
if ($SkipSmoke) {
    Write-Stage "阶段 3/3  效果冒烟（已跳过）"
    Write-Host "使用 -SkipSmoke 跳过了效果门禁冒烟" -ForegroundColor Yellow
} else {
    Write-Stage "阶段 3/3  效果门禁冒烟（4 条数据，会产生 AI 调用）"
    Push-Location $EvalDir
    $env:EVAL_SCOPE = "smoke"
    $env:RAG_API_URL = "$BaseUrl/api/eval/ask"
    & $Python -m pytest test_port_quality_gate.py -q --tb=short
    $smokeExit = $LASTEXITCODE
    Remove-Item Env:\EVAL_SCOPE -ErrorAction SilentlyContinue
    Pop-Location
}

# ---------- 汇总 ----------
Write-Stage "结果汇总"
function Show-Result($name, $code, $skipped) {
    if ($skipped) { Write-Host ("  {0,-16} 跳过" -f $name) -ForegroundColor Yellow; return }
    if ($code -eq 0) { Write-Host ("  {0,-16} 通过" -f $name) -ForegroundColor Green }
    else { Write-Host ("  {0,-16} 失败（exit={1}）" -f $name, $code) -ForegroundColor Red }
}
Show-Result "接口测试" $apiExit $false
Show-Result "效果冒烟" $smokeExit $SkipSmoke

if (-not $KeepServer) {
    Write-Host ""
    Write-Host "关闭被测服务 ..."
    Stop-PortServer
} else {
    Write-Host ""
    Write-Host "已保留被测服务（pid=$($proc.Id)），需要时手动关闭" -ForegroundColor Yellow
}

$failed = ($apiExit -ne 0) -or ($smokeExit -ne 0)
if ($failed) { Write-Host "`n验证失败" -ForegroundColor Red; exit 1 }
Write-Host "`n验证全部通过" -ForegroundColor Green
exit 0
