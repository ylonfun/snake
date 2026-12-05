# 把一节 Markdown 追加到目标文件末尾：UTF-8 无 BOM，行尾按目标文件（CRLF 或 LF）。
# 用法：.\_scratch\append_md.ps1 -SectionFile _scratch\pursuit_section17.md -Target SNAKE3D_PURSUIT.md
param(
    [Parameter(Mandatory = $true)][string]$SectionFile,
    [Parameter(Mandatory = $true)][string]$Target
)
$utf8 = New-Object System.Text.UTF8Encoding($false)
$targetBytes = [System.IO.File]::ReadAllBytes($Target)
$crlf = 0
for ($i = 1; $i -lt $targetBytes.Length; $i++) { if ($targetBytes[$i] -eq 10 -and $targetBytes[$i - 1] -eq 13) { $crlf++ } }
$lfTotal = ($targetBytes | Where-Object { $_ -eq 10 }).Count
$newline = if ($lfTotal -gt 0 -and $crlf -eq $lfTotal) { "`r`n" } else { "`n" }
$text = [System.IO.File]::ReadAllText($SectionFile, $utf8)
$text = $text -replace "`r`n", "`n"
if ($newline -eq "`r`n") { $text = $text -replace "`n", "`r`n" }
$tail = if ($targetBytes.Length -gt 0 -and $targetBytes[$targetBytes.Length - 1] -ne 10) { $newline } else { "" }
$stream = [System.IO.File]::Open($Target, [System.IO.FileMode]::Append)
try {
    $chunk = $utf8.GetBytes($tail + $text)
    $stream.Write($chunk, 0, $chunk.Length)
} finally {
    $stream.Close()
}
$after = [System.IO.File]::ReadAllBytes($Target)
"appended $($text.Length) chars to $Target (newline=$(if ($newline -eq "`r`n") {'CRLF'} else {'LF'})); file now $($after.Length) bytes; BOM=$(($after[0] -eq 0xEF) -and ($after[1] -eq 0xBB))"
