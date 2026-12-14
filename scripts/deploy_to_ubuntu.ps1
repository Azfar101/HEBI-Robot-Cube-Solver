param(
    [string]$RemoteHost = "kbyslab@192.168.50.127",
    [string]$RemoteDir = "~/HEBI-Robot-Cube-Solver"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

Write-Host "[Deploy] Syncing lightweight robot agent files to ${RemoteHost}:${RemoteDir}..."
ssh -o BatchMode=yes $RemoteHost "mkdir -p ${RemoteDir}/config/hrdf ${RemoteDir}/config/gains ${RemoteDir}/src/hebi_isaac ${RemoteDir}/scripts ${RemoteDir}/deploy/ubuntu"

scp -o BatchMode=yes `
    "$RepoRoot\config\solver_sim2real.yaml" `
    "$RepoRoot\config\A-2085-05G.cfg.yaml" `
    "${RemoteHost}:${RemoteDir}/config/"

scp -o BatchMode=yes "$RepoRoot\config\hrdf\A-2085-05G.hrdf" "${RemoteHost}:${RemoteDir}/config/hrdf/"
scp -o BatchMode=yes "$RepoRoot\config\gains\A-2085-05.xml" "$RepoRoot\config\gains\A-2080-01.xml" "${RemoteHost}:${RemoteDir}/config/gains/"

scp -o BatchMode=yes `
    "$RepoRoot\src\hebi_isaac\kinematics.py" `
    "$RepoRoot\src\hebi_isaac\real_hardware.py" `
    "$RepoRoot\src\hebi_isaac\realsense_camera.py" `
    "$RepoRoot\src\hebi_isaac\remote_protocol.py" `
    "${RemoteHost}:${RemoteDir}/src/hebi_isaac/"

scp -o BatchMode=yes `
    "$RepoRoot\scripts\robot_agent.py" `
    "$RepoRoot\scripts\test_real_connection.py" `
    "$RepoRoot\scripts\live_camera_web_viewer.py" `
    "${RemoteHost}:${RemoteDir}/scripts/"

scp -o BatchMode=yes `
    "$RepoRoot\deploy\ubuntu\Dockerfile" `
    "$RepoRoot\deploy\ubuntu\requirements-agent.txt" `
    "$RepoRoot\deploy\ubuntu\run_agent_docker.sh" `
    "$RepoRoot\deploy\ubuntu\README_UBUNTU.md" `
    "${RemoteHost}:${RemoteDir}/deploy/ubuntu/"

ssh -o BatchMode=yes $RemoteHost "chmod +x ${RemoteDir}/deploy/ubuntu/run_agent_docker.sh && find ${RemoteDir} -maxdepth 3 -type f | sort"
Write-Host "[Deploy] Sync complete!"
