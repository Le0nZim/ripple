; RIPPLE installer for Windows (Inno Setup 6).
;
; packaging/build_installer.py makes RIPPLE's program folder with jpackage (--type app-image)
; and then runs:  ISCC /DAppVersion=1.2.0 /DAppImage=<that folder> /DOutputDir=<folder> ripple.iss
;
; Installs for the current user only (no administrator rights) into
; %LOCALAPPDATA%\Programs\RIPPLE. RIPPLE's own data (settings, activity logs) lives apart, in
; %LOCALAPPDATA%\RIPPLE; uninstalling offers to delete it too.

#ifndef AppVersion
  #error Pass /DAppVersion=X.Y.Z
#endif
#ifndef AppImage
  #error Pass /DAppImage=<the folder jpackage --type app-image made>
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

[Setup]
; Never change AppId: it lets each new installer replace the previous version.
AppId={{8CC10C10-FB90-4818-A06C-E4C0DF91F924}
AppName=RIPPLE
AppVersion={#AppVersion}
AppVerName=RIPPLE {#AppVersion}
AppPublisher=RIPPLE
AppPublisherURL=https://le0nzim.github.io/ripple/
AppSupportURL=https://github.com/Le0nZim/ripple/issues
AppUpdatesURL=https://le0nzim.github.io/ripple/
AppCopyright=MIT License
VersionInfoVersion={#AppVersion}
VersionInfoProductName=RIPPLE
VersionInfoDescription=RIPPLE installer
PrivilegesRequired=lowest
DefaultDirName={autopf}\RIPPLE
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
UsePreviousAppDir=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=RIPPLE-Windows-x64
SetupIconFile=..\..\icons\ripple.ico
UninstallDisplayIcon={app}\RIPPLE.exe
UninstallDisplayName=RIPPLE
WizardStyle=modern
WizardImageFile=wizard-large-100.bmp,wizard-large-125.bmp,wizard-large-150.bmp,wizard-large-175.bmp,wizard-large-200.bmp,wizard-large-225.bmp,wizard-large-250.bmp
WizardSmallImageFile=wizard-small-100.bmp,wizard-small-125.bmp,wizard-small-150.bmp,wizard-small-175.bmp,wizard-small-200.bmp,wizard-small-225.bmp,wizard-small-250.bmp
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
CloseApplications=yes
RestartApplications=no
ShowLanguageDialog=no
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; Files of the previous version that this one no longer has.
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\runtime"

[Files]
Source: "{#AppImage}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\RIPPLE"; Filename: "{app}\RIPPLE.exe"; Comment: "Point tracking for microscopy videos"
Name: "{autodesktop}\RIPPLE"; Filename: "{app}\RIPPLE.exe"; Comment: "Point tracking for microscopy videos"; Tasks: desktopicon

[Run]
Filename: "{app}\RIPPLE.exe"; Description: "{cm:LaunchProgram,RIPPLE}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Everything in RIPPLE's program folder, including files made after installation.
Type: filesandordirs; Name: "{app}"
; The tracking engine's log and process files.
Type: files; Name: "{%TEMP}\ripple-env.log*"
Type: files; Name: "{%TEMP}\ripple-env.pid"

[Code]
const
  { RIPPLE 1.1.0 was installed with an MSI package (jpackage); this was its upgrade code. }
  OldMsiUpgradeCode = '{A5087D72-AD77-473E-94E3-433B85C9463C}';
  ErrorNoMoreItems = 259;

function MsiEnumRelatedProducts(UpgradeCode: string; Reserved: DWORD; Index: DWORD; ProductCode: string): UINT;
  external 'MsiEnumRelatedProductsW@msi.dll stdcall';

{ Stops RIPPLE and its tracking engine if they run from Folder, so their files can be replaced. }
procedure StopRunningRipple(Folder: string);
var
  Quoted: string;
  ResultCode: Integer;
begin
  Quoted := Folder;
  StringChangeEx(Quoted, '''', '''''', True);
  Exec('powershell.exe', '-NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process | ' +
    'Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith(''' + Quoted + '\'', ' +
    '[System.StringComparison]::OrdinalIgnoreCase) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force ' +
    '-ErrorAction SilentlyContinue }"', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
end;

{ True when RIPPLE or its tracking engine runs from Folder. }
function RunsFrom(Folder: string): Boolean;
var
  Quoted: string;
  ResultCode: Integer;
begin
  Quoted := Folder;
  StringChangeEx(Quoted, '''', '''''', True);
  Result := Exec('powershell.exe', '-NoProfile -ExecutionPolicy Bypass -Command "exit @(Get-CimInstance Win32_Process | ' +
    'Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith(''' + Quoted + '\'', ' +
    '[System.StringComparison]::OrdinalIgnoreCase) }).Count"', '', SW_HIDE, ewWaitUntilTerminated, ResultCode)
    and (ResultCode > 0);
end;

{ Uninstalls RIPPLE 1.1.0 (MSI) if present, so the two versions do not sit side by side. }
procedure RemoveOldMsiVersion();
var
  Index: Integer;
  Status: Integer;
  Product: string;
  ResultCode: Integer;
begin
  Index := 0;
  while Index < 10 do
  begin
    Product := StringOfChar(' ', 39);
    Status := MsiEnumRelatedProducts(OldMsiUpgradeCode, 0, Index, Product);
    if Status <> 0 then
    begin
      if Status <> ErrorNoMoreItems then
        Log('Could not look for the earlier RIPPLE installation: error ' + IntToStr(Status));
      Exit;
    end;
    Product := Copy(Product, 1, 38);
    Log('Removing the earlier RIPPLE installation ' + Product);
    Exec(ExpandConstant('{sys}\msiexec.exe'), '/x ' + Product + ' /qn /norestart', '', SW_HIDE,
      ewWaitUntilTerminated, ResultCode);
    Log('msiexec finished with code ' + IntToStr(ResultCode));
    if ResultCode <> 0 then
      Index := Index + 1;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  { Unsaved annotations would be lost: ask before closing a RIPPLE that is open.
    A silent install takes the default answer, OK. }
  if RunsFrom(ExpandConstant('{app}')) then
  begin
    if SuppressibleMsgBox('RIPPLE is open.' + #13#10 + #13#10 +
        'Save your annotations in RIPPLE, then choose OK: Setup closes RIPPLE and goes on.' + #13#10 +
        'Choose Cancel to stop Setup.', mbConfirmation, MB_OKCANCEL, IDOK) = IDCANCEL then
    begin
      Result := 'Setup stopped so that you can save your work. Run it again when RIPPLE is closed.';
      Exit;
    end;
  end;
  StopRunningRipple(ExpandConstant('{app}'));
  StopRunningRipple(ExpandConstant('{localappdata}\RIPPLE'));
  RemoveOldMsiVersion();
  Result := '';
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: string;
begin
  if CurUninstallStep = usUninstall then
    StopRunningRipple(ExpandConstant('{app}'));
  if CurUninstallStep = usPostUninstall then
  begin
    Data := ExpandConstant('{localappdata}\RIPPLE');
    if DirExists(Data) and not UninstallSilent() then
      if MsgBox('Also delete your RIPPLE settings and annotation activity logs?' + #13#10#13#10 +
                'They are in ' + Data + '. Your videos and saved tracks are not affected.' + #13#10 +
                'Choose No to keep them for a later installation.',
                mbConfirmation, MB_YESNO) = IDYES then
        DelTree(Data, True, True, True);
  end;
end;
