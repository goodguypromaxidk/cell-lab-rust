$currentFile = $null
$buffer = [System.Collections.Generic.List[string]]::new()
Get-Content "123.txt" -Encoding UTF8 | Where-Object { $_ -notmatch '^```' } | ForEach-Object {
    if (\(_ -match '^=== FILE: (.+?) ===\)') {
        if (\$currentFile) {
            dir = Split-Path currentFile
            if (dir) New-Item -ItemType Directory -Force -Path dir | Out-Null }
            [System.IO.File]::WriteAllLines((Resolve-Path ".").Path + "\" + \$currentFile, \(buffer, [System.Text.UTF8Encoding]::new(\)false))
        }
        \$currentFile = \(matches[1].Trim()\)buffer.Clear()
    } elseif (\$currentFile) {
        buffer.Add(_)
    }
}
if (\$currentFile) {
    dir = Split-Path currentFile
    if (dir) New-Item -ItemType Directory -Force -Path dir | Out-Null }
    [System.IO.File]::WriteAllLines((Resolve-Path ".").Path + "\" + \$currentFile, \(buffer, [System.Text.UTF8Encoding]::new(\)false))
}
