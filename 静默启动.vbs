Set fso = CreateObject("Scripting.FileSystemObject")
Set ws = CreateObject("WScript.Shell")
strDir = fso.GetParentFolderName(WScript.ScriptFullName)
ws.CurrentDirectory = strDir
strPython = fso.BuildPath(strDir, ".venv\Scripts\pythonw.exe")
If Not fso.FileExists(strPython) Then strPython = "pythonw"
ws.Run """" & strPython & """ """ & fso.BuildPath(strDir, "launcher.py") & """", 0, False
