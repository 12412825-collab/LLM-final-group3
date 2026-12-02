# Isolated Windows smoke test. Uses real OpenSSH and never contacts a server.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$setupScript = Join-Path $repo 'scripts\Setup-STA324-SSH.ps1'
$keygen = Join-Path $env:SystemRoot 'System32\OpenSSH\ssh-keygen.exe'
$ssh = Join-Path $env:SystemRoot 'System32\OpenSSH\ssh.exe'
$sandbox = Join-Path ([IO.Path]::GetTempPath()) ('sta324-ssh-test-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $sandbox | Out-Null
$sshDir = Join-Path $sandbox 'test ssh'
$config = Join-Path $sshDir 'config'
$key = Join-Path $sshDir 'id_ed25519_sta324_group3'
$publicKey = "$key.pub"
$initialConfig = "# keep this file verbatim`r`nHost another`r`n    HostName other.invalid"
$setup = @{
    SshDirectory = $sshDir
    ServerHost = 'campus.invalid'
    RemoteUser = 'course-fixture'
    Port = 2222
    SkipAgent = $true
    SkipExtensions = $true
}

try {
    $absent = & $setupScript -CheckOnly -SshDirectory $sshDir
    if ($absent.AliasConfigured -or (Test-Path -LiteralPath $sshDir)) {
        throw 'CheckOnly must report an absent alias without creating the directory.'
    }
    New-Item -ItemType Directory -Path $sshDir | Out-Null
    [IO.File]::WriteAllText($config, $initialConfig, [Text.UTF8Encoding]::new($false))
    & $keygen -q -t ed25519 -N 'disposable-test-key' -f $key
    if ($LASTEXITCODE -ne 0) { throw 'Unable to create the disposable OpenSSH test identity.' }
    $keyHash = (Get-FileHash -LiteralPath $key -Algorithm SHA256).Hash
    $publicHash = (Get-FileHash -LiteralPath $publicKey -Algorithm SHA256).Hash

    & $setupScript @setup
    $updated = [IO.File]::ReadAllText($config)
    if (-not $updated.StartsWith($initialConfig, [StringComparison]::Ordinal)) {
        throw 'Existing config content was changed.'
    }
    $effective = @(& $ssh -G -F $config sta324-group3 2>$null)
    foreach ($line in @('hostname campus.invalid', 'user course-fixture', 'port 2222', 'identitiesonly yes')) {
        if ($effective -notcontains $line) { throw "OpenSSH did not resolve the expected setting $line" }
    }
    $oldAlias = @(& $ssh -G -F $config another 2>$null)
    if ($oldAlias -notcontains 'hostname other.invalid') { throw 'The pre-existing alias stopped resolving.' }

    $configHash = (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash
    & $setupScript @setup
    $status = & $setupScript -CheckOnly -SshDirectory $sshDir
    if (-not ($status.AliasConfigured -and $status.PrivateKeyExists -and $status.PublicKeyExists -and $status.IdentitySelected)) {
        throw 'CheckOnly did not detect the new alias and existing identity.'
    }
    if ((Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash -ne $configHash -or
        (Get-FileHash -LiteralPath $key -Algorithm SHA256).Hash -ne $keyHash -or
        (Get-FileHash -LiteralPath $publicKey -Algorithm SHA256).Hash -ne $publicHash) {
        throw 'A repeat setup wrote the config or key.'
    }

    $overrides = $setup.Clone()
    $overrides.ServerHost = 'different.invalid'
    $rejected = $false
    try { & $setupScript @overrides } catch { $rejected = $_.Exception.Message -like '*different connection settings*' }
    if (-not $rejected -or (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash -ne $configHash) {
        throw 'A conflicting existing alias must be preserved and reported.'
    }

    $wildcard = "Host *`n    User preset-user`n"
    [IO.File]::WriteAllText($config, $wildcard, [Text.UTF8Encoding]::new($false))
    $rejected = $false
    try { & $setupScript @setup } catch { $rejected = $_.Exception.Message -like '*override the proposed alias*' }
    if (-not $rejected -or [IO.File]::ReadAllText($config) -cne $wildcard) {
        throw 'Setup must preserve a config whose wildcard would override the alias.'
    }

    Remove-Item -LiteralPath $publicKey
    $rejected = $false
    try { & $setupScript -KeyOnly -SshDirectory $sshDir } catch { $rejected = $_.Exception.Message -like '*complete file pair*' }
    if (-not $rejected -or (Get-FileHash -LiteralPath $key -Algorithm SHA256).Hash -ne $keyHash) {
        throw 'Setup must preserve an incomplete existing key pair.'
    }
    Write-Output 'STA324 Windows SSH setup isolation smoke passed.'
} finally {
    $resolved = (Resolve-Path -LiteralPath $sandbox).Path
    $testRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\') + '\'
    if ($resolved -ne $sandbox -or -not $resolved.StartsWith($testRoot, [StringComparison]::OrdinalIgnoreCase) -or
        ((Get-Item -LiteralPath $resolved).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'Unexpected sandbox path. Refusing recursive cleanup.'
    }
    Remove-Item -LiteralPath $resolved -Recurse -Force
}
