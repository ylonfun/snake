param([string]$SectionFile, [string]$Target = "history\CHANGES.md")
# 把一节追加到 CHANGES.md：统一成 LF、UTF-8 无 BOM，只在文件不存在时才建。
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$text = [System.IO.File]::ReadAllText((Join-Path $root $SectionFile), [System.Text.Encoding]::UTF8)
$text = $text -replace "`r`n", "`n"
$path = Join-Path $root $Target
$existing = if ([System.IO.File]::Exists($path)) { [System.IO.File]::ReadAllText($path, [System.Text.Encoding]::UTF8) } else { "" }
$existing = $existing -replace "`r`n", "`n"
if (-not $existing.EndsWith("`n")) { $existing += "`n" }
$utf8 = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($path, $existing + $text, $utf8)
$bytes = [System.IO.File]::ReadAllBytes($path)
"appended $($text.Length) chars; file now $($bytes.Length) bytes; BOM=$($bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB)"
