---
name: windows-ssh-remote-setup
description: Use when setting up two Windows PCs for SSH-based remote computation over direct Ethernet cable — covers OpenSSH installation, static IP, key auth, Wake-on-LAN, auto-login, CPU stress testing, and building an offline EXE installer with PyInstaller
---

# Windows PC-to-PC SSH Remote Setup

## Overview

Connect two Windows PCs directly via Ethernet cable for headless SSH-based remote computation. PC1 = client, PC2 = headless server (auto-login, WoL, static IP).

## Quick Reference

| Step       | PC2 (Server)                                        | PC1 (Client)                           |
| ---------- | --------------------------------------------------- | -------------------------------------- |
| IP         | `<YOUR_SERVER_IP> / 24`                             | `<YOUR_CLIENT_IP> / 24`                |
| SSH        | Install + run sshd                                  | `ssh <YOUR_USERNAME>@<YOUR_SERVER_IP>` |
| Keys       | `C:\ProgramData\ssh\administrators_authorized_keys` | `~/.ssh/id_rsa.pub`                    |
| Auto-login | Registry `Winlogon` keys                            | -                                      |
| WoL        | Magic Packet on Ethernet                            | -                                      |

## Hardware

- Direct Ethernet cable (patch cable — modern NICs auto-crossover)
- Both PCs powered on, cable plugged in

## Setup Steps

### 1. Install OpenSSH Server on PC2

Two options:

**Option A: Built-in (needs Windows Update)**

```powershell
# Admin PowerShell
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Start-Service sshd
Set-Service -Name sshd -StartupType 'Automatic'
New-NetFirewallRule -Name "SSH" -DisplayName "SSH" -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22
```

**Option B: Offline EXE (recommended when no internet)**
Build a self-contained EXE with embedded MSI via PyInstaller:

```bash
# In ssh-setup/ directory
python build.py  # Downloads MSI, runs PyInstaller --onefile --add-binary
# Output: dist/ssh-setup-pc2.exe (~13 MB, fully offline)
```

EXE steps: MSI install -> sshd start -> firewall -> static IP -> auto-detect Ethernet adapter -> auto-login prompt -> WoL.

### 2. Static IP Configuration

```powershell
# PC1
New-NetIPAddress -InterfaceAlias "Ethernet" -IPAddress <YOUR_CLIENT_IP> -PrefixLength 24

# PC2
New-NetIPAddress -InterfaceAlias "Ethernet" -IPAddress <YOUR_SERVER_IP> -PrefixLength 24
```

No gateway needed for direct link. Remove stale APIPA (169.254.x.x) addresses after setting static IP.

### 3. SSH Key Auth (Critical: Windows-Specific)

**Administrator accounts use `administrators_authorized_keys`, NOT `~/.ssh/authorized_keys`:**

```powershell
# On PC1: generate key
ssh-keygen -t rsa -b 4096 -f ~/.ssh/id_rsa -N ""

# Copy to PC2 (one-time with password):
scp ~/.ssh/id_rsa.pub <YOUR_USERNAME>@<YOUR_SERVER_IP>:id_rsa.pub

# On PC2: install key correctly
mkdir C:\ProgramData\ssh 2>$null
type id_rsa.pub >> C:\ProgramData\ssh\administrators_authorized_keys
icacls C:\ProgramData\ssh\administrators_authorized_keys /inheritance:r /grant SYSTEM:F Administrators:F
Restart-Service sshd
```

### 4. Auto-Login (PC boots directly to desktop)

```powershell
$r = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon"
Set-ItemProperty -Path $r -Name AutoAdminLogon -Value "1"
Set-ItemProperty -Path $r -Name DefaultUserName -Value "YourUsername"
Set-ItemProperty -Path $r -Name DefaultPassword -Value "YourPassword"
Set-ItemProperty -Path $r -Name DefaultDomainName -Value "."
```

### 5. Wake-on-LAN

```powershell
$a = Get-NetAdapter -Physical | Where-Object { $_.Status -eq "Up" -and ($_.Name -like "*Ethernet*") } | Select -First 1
Set-NetAdapterAdvancedProperty -Name $a.Name -DisplayName "Wake on Magic Packet" -DisplayValue "Enabled"
Set-NetAdapterPowerManagement -Name $a.Name -WakeOnMagicPacket Enabled
```

Also needs BIOS: "Wake on LAN" or "Power On by PCI-E" enabled.

### 6. CPU Stress Test (verify server is usable)

```powershell
# On PC1: deploy and run 3-minute burn test
scp cpu_burn.ps1 <YOUR_USERNAME>@<YOUR_SERVER_IP>:C:/Users/<YOUR_USERNAME>/Desktop/
ssh <YOUR_USERNAME>@<YOUR_SERVER_IP> "powershell -ExecutionPolicy Bypass -File C:/Users/<YOUR_USERNAME>/Desktop/cpu_burn.ps1 -Seconds 180"
```

Script spawns one process per logical core with tight math loop, monitors CPU% every 5s with a bar chart.

## Common Mistakes

| Problem                       | Cause                                                              | Fix                                                                        |
| ----------------------------- | ------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| SSH key auth fails            | Admin uses `authorized_keys`, not `administrators_authorized_keys` | Use `C:\ProgramData\ssh\administrators_authorized_keys`                    |
| Ping fails but SSH works      | Windows Firewall blocks ICMP on Public networks                    | Normal. Use `Test-NetConnection -Port 22`                                  |
| EXE fails on PC2              | Adapter hardcoded as "Ethernet"                                    | Auto-detect: `Get-NetAdapter -Physical \| Where MediaType -like "*802.3*"` |
| Route missing after IP set    | Old APIPA 169.254.x.x remains                                      | `Remove-NetIPAddress` for 169.254.x.x                                      |
| CMD vs PowerShell confusion   | User runs PS cmdlets in CMD                                        | Check terminal: `C:\>` = CMD, `PS>` = PowerShell                           |
| `$_` mangled in bash-PS calls | Bash interprets `$_` before PowerShell                             | Write .ps1 file, scp it, execute remotely                                  |
| DISM needs internet           | `Add-WindowsCapability` hits Windows Update                        | Embed MSI via PyInstaller `--add-binary`                                   |
| Paramiko escaping hell        | Triple-escaping (Python-cmd-PS)                                    | Use script files: write locally, scp, execute via ssh                      |

## Verification Commands

```powershell
# From PC1
Test-NetConnection -ComputerName <YOUR_SERVER_IP> -Port 22   # Check SSH
ssh <YOUR_USERNAME>@<YOUR_SERVER_IP> "hostname && whoami"    # Test login

# On PC2 (via SSH)
Get-Service sshd | Format-List Name, Status, StartType    # Service status
Get-NetIPAddress -InterfaceAlias "Ethernet" -AddressFamily IPv4  # IP check
```

## Project Files Reference

- `ssh-setup/setup.py` — installer (MSI + IP + firewall + WoL + auto-login)
- `ssh-setup/build.py` — PyInstaller builder, downloads MSI, bundles into EXE
- `ssh-setup/dist/ssh-setup-pc2.exe` — single-file offline EXE (~13 MB)
- `cpu_burn.ps1` — all-core stress test (PowerShell multi-process burner)
- `cpu_stress.ps1` — lighter stress test (PowerShell Jobs-based)
