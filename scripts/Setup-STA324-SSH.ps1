[CmdletBinding(DefaultParameterSetName = 'Setup')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Check')]
    [switch]$CheckOnly,

    [Parameter(Mandatory, ParameterSetName = 'Key')]
    [switch]$KeyOnly,

    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$')]
    [string]$Alias = 'sta324-group3',

    [Parameter(ParameterSetName = 'Setup')]
    [ValidatePattern('^[A-Za-z0-9:][A-Za-z0-9.:-]*$')]
    [string]$ServerHost,

    [Parameter(ParameterSetName = 'Setup')]
    [ValidatePattern('^[A-Za-z0-9_][A-Za-z0-9_.@-]*$')]
    [string]$RemoteUser,

    [Parameter(ParameterSetName = 'Setup')]
    [ValidateRange(1, 65535)]
    [int]$Port = 22,

    [string]$IdentityFile,
    [string]$SshDirectory = (Join-Path $env:USERPROFILE '.ssh'),

    [Parameter(ParameterSetName = 'Setup')]
    [switch]$SkipAgent,

    [Parameter(ParameterSetName = 'Setup')]
    [switch]$SkipExtensions
)

$ErrorActionPreference = 'Stop'
if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw 'This script is for Windows OpenSSH. See QUICKSTART.md for Linux and macOS.'
}
$sshBin = Join-Path $env:SystemRoot 'System32\OpenSSH'
$ssh = Join-Path $sshBin 'ssh.exe'
$keygen = Join-Path $sshBin 'ssh-keygen.exe'
$sshAdd = Join-Path $sshBin 'ssh-add.exe'
foreach ($binary in @($ssh, $keygen, $sshAdd)) {
    if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) {
        throw 'Windows OpenSSH Client is missing. Enable the OpenSSH Client Windows optional feature and retry.'
    }
}

$sshRoot = [IO.Path]::GetFullPath($SshDirectory)
$configPath = Join-Path $sshRoot 'config'
$localKey = if ($IdentityFile) { [IO.Path]::GetFullPath($IdentityFile) } else {
    Join-Path $sshRoot ('id_ed25519_' + $Alias.Replace('-', '_'))
}
if ($localKey -match '["\r\n%$]') {
    throw 'Use an identity path without quotes, newlines, or OpenSSH interpolation characters.'
}
$publicKey = "$localKey.pub"

function Read-SshConfig([string]$Path) {
    $effective = @(& $ssh -G -F $Path $Alias 2>$null)
    if ($LASTEXITCODE -ne 0) { throw 'OpenSSH could not parse the SSH config. Check the existing config and includes.' }
    return $effective
}

function Get-ConfigValue($Lines, [string]$Key) {
    foreach ($line in $Lines) {
        if ($line -match ('^' + [regex]::Escape($Key) + ' (.+)$')) { return $Matches[1] }
    }
    return $null
}

function Test-ExplicitAlias([string]$Text) {
    foreach ($line in ($Text -split '\r?\n')) {
        if ($line -match '^\s*Host(?:\s*=\s*|\s+)([^#]+)') {
            if (($Matches[1] -split '\s+') -contains $Alias) { return $true }
        }
    }
    return $false
}

function Test-KeyInConfig($Lines) {
    foreach ($line in $Lines) {
        if ($line -match '^identityfile (.+)$') {
            $path = $Matches[1].Trim('"').Replace('/', '\')
            if ($path.StartsWith('~\')) { $path = Join-Path $env:USERPROFILE $path.Substring(2) }
            if ([IO.Path]::IsPathRooted($path) -and [IO.Path]::GetFullPath($path) -ieq $localKey) { return $true }
        }
    }
    return $false
}

if ((Test-Path -LiteralPath $configPath) -and -not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
    throw 'SSH config path is not a regular file. Preserve it and inspect the path before setup.'
}
$configExists = Test-Path -LiteralPath $configPath -PathType Leaf
$originalConfig = [byte[]]::new(0)
if ($configExists) { $originalConfig = [IO.File]::ReadAllBytes($configPath) }
$configText = [Text.Encoding]::UTF8.GetString($originalConfig)
$effectiveConfig = if ($configExists -and -not $KeyOnly) { Read-SshConfig $configPath } else { @() }
$configuredHost = Get-ConfigValue $effectiveConfig 'hostname'
$aliasExists = ($configuredHost -and $configuredHost -ine $Alias) -or (Test-ExplicitAlias $configText)

$privateExists = Test-Path -LiteralPath $localKey -PathType Leaf
$publicExists = Test-Path -LiteralPath $publicKey -PathType Leaf
if ($CheckOnly) {
    $agent = Get-Service -Name 'ssh-agent' -ErrorAction SilentlyContinue
    [pscustomobject]@{
        Alias = $Alias
        AliasConfigured = [bool]$aliasExists
        PrivateKeyExists = $privateExists
        PublicKeyExists = $publicExists
        IdentitySelected = Test-KeyInConfig $effectiveConfig
        PublicKeyPath = $publicKey
        AgentStatus = if ($agent) { $agent.Status } else { 'Missing' }
    }
    return
}

if (($privateExists -ne $publicExists) -or
    ((Test-Path -LiteralPath $localKey) -and -not $privateExists) -or
    ((Test-Path -LiteralPath $publicKey) -and -not $publicExists)) {
    throw 'The identity path is not a complete file pair. Preserve the existing paths and recover the matching file.'
}
if (-not $KeyOnly -and -not $aliasExists -and (-not $ServerHost -or -not $RemoteUser)) {
    throw 'For a new alias, supply -ServerHost and -RemoteUser from the private course record. Use -Port if provided.'
}
if (-not $KeyOnly -and $aliasExists) {
    if (($ServerHost -and $configuredHost -ine $ServerHost) -or
        ($RemoteUser -and (Get-ConfigValue $effectiveConfig 'user') -cne $RemoteUser) -or
        ($PSBoundParameters.ContainsKey('Port') -and (Get-ConfigValue $effectiveConfig 'port') -ne "$Port")) {
        throw 'This alias already has different connection settings. Keep the existing config and use another alias.'
    }
    if (-not (Test-KeyInConfig $effectiveConfig)) {
        throw 'The existing alias selects another identity. Rerun with -IdentityFile for its existing dedicated key.'
    }
}

if (-not (Test-Path -LiteralPath $sshRoot -PathType Container)) {
    New-Item -ItemType Directory -Path $sshRoot | Out-Null
}
$addition = $null
if (-not $KeyOnly -and -not $aliasExists) {
    $configIdentity = $localKey.Replace('\', '/')
    $addition = [Text.Encoding]::UTF8.GetBytes(@"

Host $Alias
    HostName $ServerHost
    User $RemoteUser
    Port $Port
    IdentityFile "$configIdentity"
    IdentitiesOnly yes

"@)
    $trial = Join-Path $sshRoot ('.sta324-config-check-' + [guid]::NewGuid().ToString('N'))
    try {
        [IO.File]::WriteAllBytes($trial, [byte[]]($originalConfig + $addition))
        $trialConfig = Read-SshConfig $trial
        if ((Get-ConfigValue $trialConfig 'hostname') -ine $ServerHost -or
            (Get-ConfigValue $trialConfig 'user') -cne $RemoteUser -or
            (Get-ConfigValue $trialConfig 'port') -ne "$Port" -or
            (Get-ConfigValue $trialConfig 'identitiesonly') -ne 'yes' -or
            -not (Test-KeyInConfig $trialConfig)) {
            throw 'Earlier SSH settings override the proposed alias. Add the team template manually before the overriding block.'
        }
    } finally {
        if (Test-Path -LiteralPath $trial) { Remove-Item -LiteralPath $trial }
    }
}

if (-not $privateExists) {
    if (-not (Test-Path -LiteralPath ([IO.Path]::GetDirectoryName($localKey)) -PathType Container)) {
        throw 'Create the parent folder for the selected identity path, then rerun the setup.'
    }
    Write-Host 'Enter a new, non-empty passphrase at the OpenSSH prompt.'
    & $keygen -t ed25519 -a 64 -f $localKey -C $Alias
    if ($LASTEXITCODE -ne 0) { throw 'OpenSSH key generation was interrupted or failed.' }
}
$keyInfo = & $keygen -lf $publicKey
$fingerprintMatch = [regex]::Match(($keyInfo -join "`n"), 'SHA256:[A-Za-z0-9+/]+')
if ($LASTEXITCODE -ne 0 -or -not $fingerprintMatch.Success) {
    throw 'The public key is missing or invalid. Preserve the private key and recover its matching public key.'
}
$fingerprint = $fingerprintMatch.Value
Write-Host "Public key for course-authorized enrollment: $publicKey"
Write-Host "Fingerprint: $fingerprint"
if ($KeyOnly) { return }

if ($addition) {
    $fileMode = if ($configExists) { [IO.FileMode]::Open } else { [IO.FileMode]::CreateNew }
    $file = [IO.File]::Open($configPath, $fileMode, [IO.FileAccess]::ReadWrite, [IO.FileShare]::Read)
    try {
        if ($configExists) {
            $present = [byte[]]::new($originalConfig.Count)
            if ($file.Length -ne $present.Length -or $file.Read($present, 0, $present.Length) -ne $present.Length -or
                [Convert]::ToBase64String($present) -cne [Convert]::ToBase64String([byte[]]$originalConfig)) {
                throw 'SSH config changed during setup. Rerun so its new content can be preserved.'
            }
        }
        $file.Write($addition, 0, $addition.Length)
    } finally {
        $file.Dispose()
    }
    Write-Host "Added SSH alias $Alias to $configPath"
} else {
    Write-Host "Kept existing SSH alias $Alias."
}

if (-not $SkipExtensions) {
    $code = Get-Command code.cmd -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $code) {
        Write-Warning 'VS Code CLI is unavailable. Install VS Code and enable its code command, then rerun.'
    } else {
        $installed = @(& $code.Source --list-extensions)
        if ($LASTEXITCODE -ne 0) { throw 'VS Code could not list extensions. Verify its CLI and rerun.' }
        foreach ($extension in @('ms-vscode-remote.remote-ssh', 'ms-python.python')) {
            if ($installed -notcontains $extension) {
                & $code.Source --install-extension $extension
                if ($LASTEXITCODE -ne 0) { throw "VS Code could not install $extension. Retry after checking extension access." }
            }
        }
    }
}

if (-not $SkipAgent) {
    $agent = Get-Service -Name 'ssh-agent' -ErrorAction SilentlyContinue
    if (-not $agent -or $agent.Status -ne 'Running') {
        Write-Warning 'Windows ssh-agent is unavailable or stopped. See QUICKSTART.md for the administrator activation command, then rerun.'
    } else {
        $loaded = @(& $sshAdd -l 2>$null)
        if ($LASTEXITCODE -gt 1) { throw 'OpenSSH cannot read the running agent. Check the Windows OpenSSH client and service.' }
        if (-not ($loaded | Select-String -SimpleMatch $fingerprint -Quiet)) {
            Write-Host 'Unlock the project key at the OpenSSH prompt.'
            & $sshAdd $localKey
            if ($LASTEXITCODE -ne 0) { throw 'The project key was not added to the Windows agent.' }
            $loaded = @(& $sshAdd -l 2>$null)
            if ($LASTEXITCODE -ne 0 -or -not ($loaded | Select-String -SimpleMatch $fingerprint -Quiet)) {
                throw 'The loaded key does not match the public key fingerprint. Recheck the selected identity pair.'
            }
        } else {
            Write-Host 'The project key is already loaded in the Windows agent.'
        }
    }
}
Write-Host "Complete course-authorized public-key enrollment and verify with ssh -o BatchMode=yes -o ConnectTimeout=10 $Alias hostname."
