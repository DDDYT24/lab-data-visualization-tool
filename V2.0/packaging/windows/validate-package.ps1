[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$PackageRoot,
    [switch]$RequireBundledRuntimes
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$resolvedRoot = (Resolve-Path -LiteralPath $PackageRoot).Path
$manifestPath = Join-Path $resolvedRoot "package-manifest.json"
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
    throw "package-manifest.json is missing from the candidate package."
}

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($manifest.contractVersion -ne "v1") {
    throw "Unsupported package contract version: $($manifest.contractVersion)"
}
if ($manifest.localFirst -ne $true) {
    throw "The Windows package must remain local-first."
}

$requiredFiles = @(
    "package-manifest.json",
    "THIRD_PARTY_NOTICES.md",
    "licenses\NODE-LICENSE.txt",
    "licenses\WEB-THIRD-PARTY-LICENSES.txt",
    "candidate-build.json",
    "V2.0\web\.next\BUILD_ID",
    "V2.0\web\public\about\about.en.md",
    "V2.0\web\public\about\about.zh.md",
    "V2.0\web\public\about\response-2d.svg",
    "V2.0\web\public\about\surface-3d.svg",
    "V2.0\assets\fonts\NotoSansSC-Regular.ttf",
    "V2.0\assets\fonts\OFL.txt",
    "bin\start-labviz-portable.cmd",
    "bin\start-labviz-portable.ps1",
    "bin\process-job.ps1",
    "bin\local-data.py",
    "bin\maintain-labviz.ps1",
    "V2.0\web\server.js",
    "V2.0\assets\labviz-logo.ico",
    "V2.0\assets\labviz-logo.svg"
)
$missing = @(
    $requiredFiles | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $resolvedRoot $_) -PathType Leaf)
    }
)
if ($missing.Count -gt 0) {
    throw "Candidate package is missing: $($missing -join ', ')"
}
$buildMetadata = Get-Content -LiteralPath (Join-Path $resolvedRoot "candidate-build.json") -Raw | ConvertFrom-Json
$packagedWebBuildId = (Get-Content -LiteralPath (Join-Path $resolvedRoot "V2.0\web\.next\BUILD_ID") -Raw).Trim()
if (-not $buildMetadata.nextStandalone -or $buildMetadata.webBuildId -ne $packagedWebBuildId) {
    throw "Candidate build metadata does not match the packaged standalone Web build."
}
$requiredDirectories = @("V2.0\web\.next\static", "V2.0\web\node_modules")
$missingDirectories = @(
    $requiredDirectories | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $resolvedRoot $_) -PathType Container)
    }
)
if ($missingDirectories.Count -gt 0) {
    throw "Candidate package is missing required production directories: $($missingDirectories -join ', ')"
}

$forbiddenPatterns = @(
    "(^|[\\/])\.env(?:\.|$)",
    "(^|[\\/])\.labviz(?:[\\/]|$)",
    "(^|[\\/])\.venv(?:[\\/]|$)",
    "(^|[\\/])\.next[\\/]cache(?:[\\/]|$)",
    "(^|[\\/])outputs(?:[\\/]|$)",
    "(^|[\\/])playwright-report(?:[\\/]|$)",
    "(^|[\\/])test-results(?:[\\/]|$)",
    "^runtime[\\/]python[\\/]Doc[\\/]",
    "^runtime[\\/]python[\\/]include[\\/]",
    "^runtime[\\/]python[\\/]Lib[\\/]test[\\/]"
)
$violations = @(
    Get-ChildItem -LiteralPath $resolvedRoot -Recurse -Force -File |
        ForEach-Object {
            $relative = $_.FullName.Substring($resolvedRoot.Length).TrimStart('\', '/')
            $isAllowedProductionNodeModules =
                $relative.Equals("V2.0\web\node_modules", [StringComparison]::OrdinalIgnoreCase) -or
                $relative.StartsWith("V2.0\web\node_modules\", [StringComparison]::OrdinalIgnoreCase)
            if ($relative -match "(^|[\\/])node_modules(?:[\\/]|$)" -and
                -not $isAllowedProductionNodeModules) {
                [pscustomobject]@{ Path = $relative; Rule = "node_modules outside traced production web runtime" }
                return
            }
            foreach ($pattern in $forbiddenPatterns) {
                if ($relative -match $pattern) {
                    [pscustomobject]@{ Path = $relative; Rule = $pattern }
                    break
                }
            }
        }
)
if ($violations.Count -gt 0) {
    $paths = $violations | ForEach-Object { $_.Path }
    throw "Candidate package contains prohibited runtime or user-data paths: $($paths -join ', ')"
}

if ($RequireBundledRuntimes) {
    $runtimeFiles = @(
        "runtime\python\python.exe",
        "runtime\node\node.exe",
        "V2.0\web\server.js"
    )
    $runtimeMissing = @(
        $runtimeFiles | Where-Object {
            -not (Test-Path -LiteralPath (Join-Path $resolvedRoot $_) -PathType Leaf)
        }
    )
    if ($runtimeMissing.Count -gt 0) {
        throw "Bundled runtime verification requested, but these files are missing: $($runtimeMissing -join ', ')"
    }
}

Write-Host "LabViz Windows package contract passed: $resolvedRoot" -ForegroundColor Green
if (-not $RequireBundledRuntimes) {
    Write-Host "Runtime bundle check was not requested; this validates metadata and data boundaries only." -ForegroundColor Yellow
}
