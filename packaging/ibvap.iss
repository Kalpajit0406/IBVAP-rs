; Inno Setup 6 installer script for IBVAP-rs Windows x64
#define MyAppName "IBVAP"
#define MyAppVersion "2.0.0"
#define MyAppPublisher "IBVAP Security"
#define MyAppExeName "ibvap-client.exe"

[Setup]
AppId={{7A1B3C4D-902F-4E2B-B11D-4C8B1E2A7F01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=ibvap-setup-win64
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "service"; Description: "Register IBVAP Server as a Windows Service (auto-start)"; GroupDescription: "System"; Flags: unchecked
Name: "firewall"; Description: "Allow TCP ports 8090 & 8443 through Windows Firewall"; GroupDescription: "Network"

[Files]
Source: "..\dist\ibvap-win64\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\IBVAP Command Client"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\IBVAP Headless Server"; Filename: "{app}\ibvap-server.exe"
Name: "{autodesktop}\IBVAP"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "netsh.exe"; Parameters: "advfirewall firewall add rule name=""IBVAP HTTP 8090"" dir=in action=allow protocol=TCP localport=8090"; Flags: runhidden; Tasks: firewall
Filename: "netsh.exe"; Parameters: "advfirewall firewall add rule name=""IBVAP HTTPS 8443"" dir=in action=allow protocol=TCP localport=8443"; Flags: runhidden; Tasks: firewall
Filename: "sc.exe"; Parameters: "create IBVAPServer binPath= ""\""{app}\ibvap-server.exe\"" --service"" start= auto"; Flags: runhidden; Tasks: service
Filename: "sc.exe"; Parameters: "start IBVAPServer"; Flags: runhidden; Tasks: service
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "sc.exe"; Parameters: "stop IBVAPServer"; Flags: runhidden
Filename: "sc.exe"; Parameters: "delete IBVAPServer"; Flags: runhidden
