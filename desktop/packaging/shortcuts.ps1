# The shortcuts of setup. One that does not start this very program is never touched: LabViz 2.2
# is a program of its own and also calls its shortcuts "LabViz".
[CmdletBinding()]
param([Parameter(Mandatory=$true)][ValidateSet('Taken','Retire')][string]$Action,
 [Parameter(Mandatory=$true)][string]$Target,
 [Parameter(Mandatory=$true)][string]$Menu,
 [Parameter(Mandatory=$true)][string]$Desktop)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$shell=New-Object -ComObject Shell.Application
function Test-Own([string]$Path) {
    if(-not(Test-Path -LiteralPath $Path -PathType Leaf)){return $false}
    # A shortcut that cannot be read is not known to be ours.
    try {
        $item=$shell.NameSpace([IO.Path]::GetDirectoryName($Path)).ParseName([IO.Path]::GetFileName($Path))
        return $item.IsLink -and $item.GetLink.Path -ieq $Target
    } catch {return $false}
}
if($Action -eq 'Taken') {
    $taken=0
    foreach($place in @(@{bit=1;folder=$Menu},@{bit=2;folder=$Desktop})) {
        $path=Join-Path $place.folder 'LabViz.lnk'
        if((Test-Path -LiteralPath $path) -and -not(Test-Own $path)){$taken+=$place.bit}
    }
    exit $taken
}
# The names up to V2.6, and the second name where "LabViz" has become free since.
$group=Join-Path $Menu 'LabViz Desktop Preview'
$retired=@((Join-Path $group 'LabViz Desktop Preview.lnk'),(Join-Path $Desktop 'LabViz Desktop Preview.lnk'))
foreach($folder in @($Menu,$Desktop)) {
    if(Test-Own (Join-Path $folder 'LabViz.lnk')){$retired+=Join-Path $folder 'LabViz Desktop.lnk'}
}
foreach($path in $retired){if(Test-Own $path){Remove-Item -LiteralPath $path -Force}}
if((Test-Path -LiteralPath $group) -and -not(Get-ChildItem -LiteralPath $group -Force)){Remove-Item -LiteralPath $group -Force}
exit 0
