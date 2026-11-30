# Lanceur VIctory : choisit la console, le ray tracing et la génération d'images,
# puis démarre Play-VIctory.cmd avec ces réglages (variables d'environnement).
# Démarré par VIctory.cmd (double-clic) ; se souvient des derniers choix dans
# %LOCALAPPDATA%\VIctory\launcher.json.
#
# Réglages passés à Play-VIctory.cmd :
#   Console           VICTORY_CONSOLE = series-s | series-x
#   Ray tracing       VICTORY_BVH_BUILDER = 1 (le constructeur des structures de
#                     rayons ; sans lui les passes de rayons sont omises et le
#                     substitut d'éclairage VICTORY_AMBIENT les remplace, qui se
#                     coupe de lui-même quand le constructeur tourne)
#   Génération        VICTORY_FSR_FRAMEGEN = 1 et VICTORY_FIDELITYFX_DIR =
#   d'images          <dépôt>\fidelityfx (DLL AMD signées, hors du dépôt)
#   Dossier du jeu    VICTORY_GAME_DIR, s'il a été choisi ici
# Aucun téléchargement, aucune DLL chargée par ce script.

Set-StrictMode -Version 2
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$play = Join-Path $repo 'Play-VIctory.cmd'
$ffxDir = Join-Path $repo 'fidelityfx'
$ffxDll = Join-Path $ffxDir 'amd_fidelityfx_framegeneration_dx12.dll'
$stateDir = Join-Path $env:LOCALAPPDATA 'VIctory'
$statePath = Join-Path $stateDir 'launcher.json'

# --- Derniers choix --------------------------------------------------------
$state = [ordered]@{ console = 'series-s'; rayTracing = $false; frameGen = $false; gameDir = '' }
try {
    if (Test-Path -LiteralPath $statePath) {
        $saved = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        foreach ($k in @($state.Keys)) {
            if ($saved.PSObject.Properties.Name -contains $k -and $null -ne $saved.$k) { $state[$k] = $saved.$k }
        }
    }
} catch { }
if ($state.console -ne 'series-x') { $state.console = 'series-s' }
$state.rayTracing = [bool]$state.rayTracing
$state.frameGen = [bool]$state.frameGen
$state.gameDir = [string]$state.gameDir

function Save-State {
    try {
        if (-not (Test-Path -LiteralPath $stateDir)) { New-Item -ItemType Directory -Path $stateDir -Force | Out-Null }
        $state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
    } catch { }
}

# Le dossier du jeu tel que Play-VIctory.cmd le cherchera.
function Get-GameDir {
    if ($state.gameDir) { return $state.gameDir }
    if ($env:VICTORY_GAME_DIR) { return $env:VICTORY_GAME_DIR }
    return (Join-Path $repo '..\game')
}
function Test-GameDir { Test-Path -LiteralPath (Join-Path (Get-GameDir) 'game_scarlett_master.exe') }

# --- Thème -----------------------------------------------------------------
$bg = [System.Drawing.Color]::FromArgb(24, 25, 28)
$panel = [System.Drawing.Color]::FromArgb(38, 40, 45)
$border = [System.Drawing.Color]::FromArgb(62, 65, 72)
$fg = [System.Drawing.Color]::FromArgb(232, 233, 236)
$dim = [System.Drawing.Color]::FromArgb(150, 154, 162)
$accent = [System.Drawing.Color]::FromArgb(0, 122, 204)
$accentHover = [System.Drawing.Color]::FromArgb(28, 142, 222)
$warn = [System.Drawing.Color]::FromArgb(240, 170, 70)
$bad = [System.Drawing.Color]::FromArgb(240, 100, 95)
$font = New-Object System.Drawing.Font('Segoe UI', 9.5)
$fontBold = New-Object System.Drawing.Font('Segoe UI Semibold', 9.5)
$fontSmall = New-Object System.Drawing.Font('Segoe UI', 8.25)

$form = New-Object System.Windows.Forms.Form
$form.Text = 'VIctory'
$form.AutoScaleMode = [System.Windows.Forms.AutoScaleMode]::Dpi
$form.AutoScaleDimensions = New-Object System.Drawing.SizeF(96, 96)
$form.ClientSize = New-Object System.Drawing.Size(420, 318)
$form.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::FixedSingle
$form.MaximizeBox = $false
$form.StartPosition = [System.Windows.Forms.FormStartPosition]::CenterScreen
$form.BackColor = $bg
$form.ForeColor = $fg
$form.Font = $font
$form.KeyPreview = $true
try { $form.Icon = [System.Drawing.Icon]::ExtractAssociatedIcon((Get-Process -Id $PID).Path) } catch { }

$title = New-Object System.Windows.Forms.Label
$title.Text = 'VIctory'
$title.Font = New-Object System.Drawing.Font('Segoe UI Light', 20)
$title.AutoSize = $true
$title.Location = New-Object System.Drawing.Point(18, 10)
$form.Controls.Add($title)

$subtitle = New-Object System.Windows.Forms.Label
$subtitle.Text = 'Réglages de lancement'
$subtitle.ForeColor = $dim
$subtitle.AutoSize = $true
$subtitle.Location = New-Object System.Drawing.Point(22, 50)
$form.Controls.Add($subtitle)

$tips = New-Object System.Windows.Forms.ToolTip

# Une ligne de choix : libellé à gauche, deux boutons segmentés à droite.
# Les flèches passent d'un bouton à l'autre, Tab d'une ligne à la suivante.
function New-Segmented([string]$label, [int]$y, [string[]]$texts) {
    $l = New-Object System.Windows.Forms.Label
    $l.Text = $label
    $l.Font = $fontBold
    $l.AutoSize = $true
    $l.Location = New-Object System.Drawing.Point(22, ($y + 6))
    $form.Controls.Add($l)

    $box = New-Object System.Windows.Forms.Panel
    $box.Location = New-Object System.Drawing.Point(196, $y)
    $box.Size = New-Object System.Drawing.Size(204, 30)
    $box.BackColor = $border
    $box.Padding = New-Object System.Windows.Forms.Padding(1)
    $form.Controls.Add($box)

    $buttons = @()
    for ($i = 0; $i -lt $texts.Count; $i++) {
        $b = New-Object System.Windows.Forms.RadioButton
        $b.Appearance = [System.Windows.Forms.Appearance]::Button
        $b.FlatStyle = [System.Windows.Forms.FlatStyle]::Flat
        $b.FlatAppearance.BorderSize = 0
        $b.FlatAppearance.CheckedBackColor = $accent
        $b.FlatAppearance.MouseOverBackColor = $border
        $b.BackColor = $panel
        $b.ForeColor = $fg
        $b.TextAlign = [System.Drawing.ContentAlignment]::MiddleCenter
        $b.Text = $texts[$i]
        $b.Size = New-Object System.Drawing.Size(101, 28)
        $b.Location = New-Object System.Drawing.Point((1 + $i * 101), 1)
        $b.Cursor = [System.Windows.Forms.Cursors]::Hand
        $box.Controls.Add($b)
        $buttons += $b
    }
    return , $buttons
}

$consoleBtns = New-Segmented 'Console' 80 @('Series S', 'Series X')
$rtBtns = New-Segmented 'Ray tracing' 132 @('Désactivé', 'Activé')
$fgBtns = New-Segmented "Génération d'images" 184 @('Désactivée', 'Activée')

$rtNote = New-Object System.Windows.Forms.Label
$rtNote.Text = 'Expérimental / très lent'
$rtNote.Font = $fontSmall
$rtNote.ForeColor = $warn
$rtNote.AutoSize = $true
$rtNote.Location = New-Object System.Drawing.Point(197, 163)
$form.Controls.Add($rtNote)

$fgNote = New-Object System.Windows.Forms.Label
$fgNote.Font = $fontSmall
$fgNote.AutoSize = $true
$fgNote.Location = New-Object System.Drawing.Point(197, 215)
$form.Controls.Add($fgNote)

$tips.SetToolTip($consoleBtns[1], "Profil Series X (4K de la console, plus lourd). Series S est le profil réglé pour ce fork.")
$tips.SetToolTip($rtBtns[1], "Éclairage indirect par rayons du jeu (VICTORY_BVH_BUILDER=1) : intérieurs éclairés, nettement plus lent, encore expérimental.`nDésactivé : les passes de rayons sont omises et un éclairage de substitution les remplace.")
$tips.SetToolTip($fgBtns[1], "AMD FSR 3 : une image générée entre deux (VICTORY_FSR_FRAMEGEN=1). Avec Series S, traînées possibles sur la pluie et les contours.")

$fgAvailable = Test-Path -LiteralPath $ffxDll
if ($fgAvailable) {
    $fgNote.Text = 'DLL FidelityFX trouvées'
    $fgNote.ForeColor = $dim
} else {
    $fgNote.Text = 'DLL FidelityFX manquantes (survol : détails)'
    $fgNote.ForeColor = $warn
    $fgBtns[1].Enabled = $false
    $fgBtns[1].ForeColor = $dim
    $tips.SetToolTip($fgNote, "Placez amd_fidelityfx_framegeneration_dx12.dll (et amd_fidelityfx_loader_dx12.dll), copies signées AMD du FidelityFX SDK, dans :`n$ffxDir")
}

# Dossier du jeu
$gameLabel = New-Object System.Windows.Forms.LinkLabel
$gameLabel.Font = $fontSmall
$gameLabel.AutoSize = $false
$gameLabel.Size = New-Object System.Drawing.Size(380, 18)
$gameLabel.Location = New-Object System.Drawing.Point(22, 238)
$gameLabel.LinkColor = $accentHover
$gameLabel.ActiveLinkColor = $fg
$gameLabel.TabStop = $true
$form.Controls.Add($gameLabel)

function Update-GameLabel {
    if (Test-GameDir) {
        $gameLabel.Text = "Jeu : $(Get-GameDir)   (changer)"
        $gameLabel.ForeColor = $dim
    } else {
        $gameLabel.Text = 'Dossier du jeu introuvable : cliquez pour le choisir'
        $gameLabel.ForeColor = $bad
    }
    $gameLabel.LinkArea = New-Object System.Windows.Forms.LinkArea(0, $gameLabel.Text.Length)
    $tips.SetToolTip($gameLabel, "Le dossier de votre propre copie, qui contient game_scarlett_master.exe.`nActuel : $(Get-GameDir)")
}

function Select-GameDir {
    $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
    $dlg.Description = 'Choisissez le dossier de votre copie du jeu (celui qui contient game_scarlett_master.exe).'
    $dlg.ShowNewFolderButton = $false
    $current = Get-GameDir
    if (Test-Path -LiteralPath $current) { $dlg.SelectedPath = (Resolve-Path -LiteralPath $current).Path }
    if ($dlg.ShowDialog($form) -ne [System.Windows.Forms.DialogResult]::OK) { return $false }
    if (-not (Test-Path -LiteralPath (Join-Path $dlg.SelectedPath 'game_scarlett_master.exe'))) {
        [void][System.Windows.Forms.MessageBox]::Show($form,
            "Ce dossier ne contient pas game_scarlett_master.exe :`n$($dlg.SelectedPath)",
            'VIctory', 'OK', 'Warning')
        return $false
    }
    $state.gameDir = $dlg.SelectedPath
    Save-State
    Update-GameLabel
    return $true
}
$gameLabel.add_LinkClicked({ [void](Select-GameDir) })
Update-GameLabel

# Jouer
$playBtn = New-Object System.Windows.Forms.Button
$playBtn.Text = 'Jouer'
$playBtn.Font = New-Object System.Drawing.Font('Segoe UI Semibold', 12)
$playBtn.FlatStyle = [System.Windows.Forms.FlatStyle]::Flat
$playBtn.FlatAppearance.BorderSize = 0
$playBtn.FlatAppearance.MouseOverBackColor = $accentHover
$playBtn.BackColor = $accent
$playBtn.ForeColor = [System.Drawing.Color]::White
$playBtn.Size = New-Object System.Drawing.Size(378, 42)
$playBtn.Location = New-Object System.Drawing.Point(22, 264)
$playBtn.Cursor = [System.Windows.Forms.Cursors]::Hand
$form.Controls.Add($playBtn)
$form.AcceptButton = $playBtn

# État initial
$consoleBtns[[int]($state.console -eq 'series-x')].Checked = $true
$rtBtns[[int]$state.rayTracing].Checked = $true
$fgBtns[[int]($state.frameGen -and $fgAvailable)].Checked = $true

$playBtn.add_Click({
    if (-not (Test-Path -LiteralPath $play)) {
        [void][System.Windows.Forms.MessageBox]::Show($form, "Play-VIctory.cmd introuvable :`n$play", 'VIctory', 'OK', 'Error')
        return
    }
    if (-not (Test-GameDir)) {
        $answer = [System.Windows.Forms.MessageBox]::Show($form,
            "Le dossier du jeu est introuvable :`n$(Get-GameDir)`n`nIl doit contenir game_scarlett_master.exe (votre propre copie). Le choisir maintenant ?",
            'VIctory', 'YesNo', 'Warning')
        if ($answer -ne [System.Windows.Forms.DialogResult]::Yes -or -not (Select-GameDir)) { return }
    }

    $state.console = if ($consoleBtns[1].Checked) { 'series-x' } else { 'series-s' }
    $state.rayTracing = $rtBtns[1].Checked
    $state.frameGen = $fgBtns[1].Checked -and $fgAvailable
    Save-State

    $env:VICTORY_CONSOLE = $state.console
    if ($state.gameDir) { $env:VICTORY_GAME_DIR = $state.gameDir }
    # Le constructeur des structures de rayons ; sans lui, les passes de rayons
    # sont omises et VICTORY_AMBIENT (Play-VIctory.cmd) les remplace.
    $env:VICTORY_BVH_BUILDER = if ($state.rayTracing) { '1' } else { '0' }
    if ($state.frameGen) {
        $env:VICTORY_FSR_FRAMEGEN = '1'
        $env:VICTORY_FIDELITYFX_DIR = $ffxDir
    } else {
        Remove-Item Env:VICTORY_FSR_FRAMEGEN -ErrorAction SilentlyContinue
    }

    try {
        # La console reste ouverte (pause) si Play-VIctory.cmd sort en erreur.
        Start-Process -FilePath $env:ComSpec -WorkingDirectory $repo `
            -ArgumentList "/s /c `"`"$play`" || pause`""
    } catch {
        [void][System.Windows.Forms.MessageBox]::Show($form, "Lancement impossible :`n$($_.Exception.Message)", 'VIctory', 'OK', 'Error')
        return
    }
    $form.Close()
})

$form.add_KeyDown({
    param($s, $e)
    if ($e.KeyCode -eq [System.Windows.Forms.Keys]::Escape) { $form.Close() }
})
$form.add_Shown({ $playBtn.Focus() | Out-Null; $form.Activate() })

[void]$form.ShowDialog()
