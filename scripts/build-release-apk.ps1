param(
  [string]$AndroidSdk = $(if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "D:\Android\Sdk" }),
  [string]$JavaHome = $(if ($env:JAVA_HOME) { $env:JAVA_HOME } elseif (Test-Path "D:\Android\jdk17") { (Get-ChildItem "D:\Android\jdk17" -Directory | Select-Object -First 1 -ExpandProperty FullName) } else { "" }),
  [string]$KeystorePath = $env:PENPULSE_KEYSTORE_PATH,
  [string]$KeyAlias = $(if ($env:PENPULSE_KEY_ALIAS) { $env:PENPULSE_KEY_ALIAS } else { "penpulse" }),
  [string]$StorePassword = $env:PENPULSE_STORE_PASSWORD,
  [string]$KeyPassword = $env:PENPULSE_KEY_PASSWORD,
  [switch]$SkipPrebuild
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if ($JavaHome -and (Test-Path (Join-Path $JavaHome "bin\java.exe"))) {
  $env:JAVA_HOME = $JavaHome
  $env:PATH = "$(Join-Path $JavaHome 'bin');$env:PATH"
  Write-Host "[INFO] Using JAVA_HOME: $JavaHome"
}

Write-Host "[1/4] Checking TypeScript..."
npm run typecheck
if ($LASTEXITCODE -ne 0) { throw "TypeScript check failed." }

$env:ANDROID_HOME = $AndroidSdk
$env:ANDROID_SDK_ROOT = $AndroidSdk
# Ensure personal local .env / .env.local secrets are NOT baked into the distributable APK
$env:EXPO_NO_DOTENV = "1"
$env:NODE_ENV = "production"

if ($KeystorePath -and (Test-Path $KeystorePath) -and $StorePassword -and $KeyPassword) {
  $env:PENPULSE_KEYSTORE_PATH = $KeystorePath
  $env:PENPULSE_KEY_ALIAS = $KeyAlias
  $env:PENPULSE_STORE_PASSWORD = $StorePassword
  $env:PENPULSE_KEY_PASSWORD = $KeyPassword
  Write-Host "[INFO] Using release keystore: $KeystorePath"
} else {
  Write-Host "[WARN] Release keystore env vars not fully set; falling back to debug signing."
}

if (-not $SkipPrebuild) {
  Write-Host "[2/4] Running expo prebuild --platform android --clean --no-install..."
  npx expo prebuild --platform android --clean --no-install
  if ($LASTEXITCODE -ne 0) { throw "expo prebuild failed." }
}

$localProps = Join-Path $RepoRoot "android\local.properties"
$escapedSdk = $AndroidSdk.Replace("\", "\\")
Set-Content -Path $localProps -Value "sdk.dir=$escapedSdk" -Encoding ASCII

Write-Host "[3/4] Building Android Release APK via Gradle..."
Push-Location (Join-Path $RepoRoot "android")
try {
  .\gradlew.bat assembleRelease --no-daemon
  if ($LASTEXITCODE -ne 0) { throw "Gradle assembleRelease failed." }
} finally {
  Pop-Location
}

$apkSrc = Join-Path $RepoRoot "android\app\build\outputs\apk\release\app-release.apk"
if (-not (Test-Path $apkSrc)) {
  throw "APK output not found at $apkSrc"
}

$appJson = Get-Content -Raw -Encoding UTF8 (Join-Path $RepoRoot "app.json") | ConvertFrom-Json
$appVer = if ($appJson.expo.version) { $appJson.expo.version } else { "1.3.1" }
$outDir = Split-Path -Parent $RepoRoot
$apkDest = Join-Path $outDir "笔迹脉搏_PenPulse_v${appVer}_release.apk"
Copy-Item -Path $apkSrc -Destination $apkDest -Force
$sizeMb = [math]::Round((Get-Item $apkDest).Length / 1MB, 2)
Write-Host "[4/4] SUCCESS! APK copied to: $apkDest ($sizeMb MB)"
