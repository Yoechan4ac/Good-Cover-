param(
    [string]$Python = 'python',
    [string]$Destination = 'dist',
    [string]$BuildDir = 'build/windows'
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Push-Location $Root
try {
    if (Test-Path -LiteralPath (Join-Path $Destination 'GoodCover')) {
        throw 'Choose a fresh destination to keep any earlier application and user files.'
    }
    $Work = New-Item -ItemType Directory -Path $BuildDir -Force
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $Work.FullName 'cache'
    $env:OPENBLAS_NUM_THREADS = '1'
    $Icon = Join-Path $Work.FullName 'GoodCover.ico'
    & $Python -m tools.windows_icon $Icon
    if ($LASTEXITCODE -ne 0) { throw 'Icon generation failed' }
    $Options = @(
        '--onedir', '--windowed', '--name', 'GoodCover', '--noupx', '--icon', $Icon,
        '--paths', $Root, '--workpath', $BuildDir, '--specpath', $BuildDir, '--distpath', $Destination,
        '--exclude-module', 'matplotlib', '--exclude-module', 'IPython', '--exclude-module', 'pytest',
        '--exclude-module', 'pandas', '--exclude-module', 'notebook', '--exclude-module', 'tensorboard',
        '--exclude-module', 'torchvision', '--exclude-module', 'torchaudio', '--exclude-module', 'scipy.datasets',
        (Join-Path $PSScriptRoot 'windows_entry.py')
    )
    & $Python -m PyInstaller @Options
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }
    & $Python -m tools.windows_data (Join-Path $Destination 'GoodCover')
    if ($LASTEXITCODE -ne 0) { throw 'Sample generation failed' }
}
finally {
    Pop-Location
}
