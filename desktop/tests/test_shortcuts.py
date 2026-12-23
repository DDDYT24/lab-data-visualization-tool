"""The shortcuts of setup, with real .lnk files in folders of the test. No installer runs here."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

PACKAGING = Path(__file__).resolve().parents[1] / "packaging"
POWERSHELL = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
OLD = "LabViz Desktop Preview"
OLD_MENU = f"{OLD}/{OLD}.lnk"


def powershell(*arguments):
    return subprocess.run([str(POWERSHELL), "-NoProfile", "-ExecutionPolicy", "Bypass", *map(str, arguments)],
                          capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=120)


class ShortcutTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # The user name is part of every one of these paths and may be Chinese on any Windows.
        self.root = Path(folder.name).resolve() / "实验 ç"
        self.menu, self.desktop = self.root / "menu", self.root / "desktop"
        self.own = self.program("LabVizDesktopPreview/LabViz.exe")
        self.other = self.program("LabViz/start-labviz-installed.cmd")
        self.menu.mkdir()
        self.desktop.mkdir()

    def program(self, name):
        path = self.root / "programs" / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        return path

    def link(self, path, target):
        """As Inno Setup writes it, through IShellLinkW, which takes any path."""
        path.parent.mkdir(exist_ok=True)
        script = self.root / "link.ps1"
        script.write_text(LINK, encoding="utf-8-sig")
        made = powershell("-File", script, "-Path", path, "-Target", target)
        self.assertEqual(made.returncode, 0, made.stderr)

    def run_script(self, action):
        return powershell("-File", PACKAGING / "shortcuts.ps1", "-Action", action, "-Target", self.own,
                          "-Menu", self.menu, "-Desktop", self.desktop)

    def left(self):
        return sorted(p.relative_to(self.root).as_posix() for folder in (self.menu, self.desktop)
                      for p in folder.rglob("*"))

    def test_an_upgrade_takes_the_old_names_away(self):
        for path in (self.menu / OLD_MENU, self.menu / "LabViz.lnk",
                     self.desktop / f"{OLD}.lnk", self.desktop / "LabViz.lnk"):
            self.link(path, self.own)
        self.assertEqual(self.run_script("Taken").returncode, 0)
        self.assertEqual(self.run_script("Retire").returncode, 0)
        self.assertEqual(self.left(), ["desktop/LabViz.lnk", "menu/LabViz.lnk"])

    def test_shortcuts_of_others_stay_under_any_name(self):
        self.link(self.menu / OLD_MENU, self.other)
        self.link(self.desktop / f"{OLD}.lnk", self.other)
        self.link(self.desktop / "LabViz Desktop.lnk", self.other)
        self.link(self.desktop / "LabViz.lnk", self.own)
        (self.menu / "LabViz.lnk").write_bytes(b"not a shortcut")
        before = self.left()
        self.assertEqual(self.run_script("Retire").returncode, 0)
        self.assertEqual(self.left(), before)

    def test_the_name_labviz_is_left_to_the_program_that_has_it(self):
        self.link(self.desktop / "LabViz.lnk", self.other)
        self.assertEqual(self.run_script("Taken").returncode, 2)
        (self.menu / "LabViz.lnk").write_bytes(b"not a shortcut")
        self.assertEqual(self.run_script("Taken").returncode, 3)
        # Installed beside it under the second name, which stays while the first is taken.
        self.link(self.desktop / "LabViz Desktop.lnk", self.own)
        self.run_script("Retire")
        self.assertIn("desktop/LabViz Desktop.lnk", self.left())
        # The other program is gone and the next setup has used the first name.
        self.link(self.desktop / "LabViz.lnk", self.own)
        self.run_script("Retire")
        self.assertEqual(self.left(), ["desktop/LabViz.lnk", "menu/LabViz.lnk"])

    def test_the_old_folder_stays_while_something_else_is_in_it(self):
        self.link(self.menu / OLD_MENU, self.own)
        (self.menu / OLD / "notes.txt").write_text("mine", encoding="utf-8")
        self.run_script("Retire")
        self.assertEqual(self.left(), [f"menu/{OLD}", f"menu/{OLD}/notes.txt"])

    def test_a_first_installation_has_nothing_to_do(self):
        self.assertEqual(self.run_script("Taken").returncode, 0)
        self.assertEqual(self.run_script("Retire").returncode, 0)
        self.assertEqual(self.left(), [])


class SetupScriptTests(unittest.TestCase):
    """What setup is told, read from the script: the installer itself is run on a real package only."""

    def setUp(self):
        self.script = (PACKAGING / "LabVizDesktop.iss").read_text(encoding="utf-8")
        self.setup = dict(line.split("=", 1) for line in
                          self.script.split("[Setup]")[1].split("[Languages]")[0].splitlines()
                          if "=" in line and not line.startswith(";"))

    def test_people_meet_the_name_labviz(self):
        version = self.setup["AppVersion"]
        self.assertEqual(self.setup["AppName"], "LabViz")
        self.assertEqual(self.setup["UninstallDisplayName"], "LabViz")
        self.assertEqual(self.setup["AppVerName"], f"LabViz {version}")
        self.assertEqual(self.setup["OutputBaseFilename"], f"LabViz-{version}-Setup")
        host = (PACKAGING.parent / "host/src/main.rs").read_text(encoding="utf-8")
        product = (PACKAGING.parent / "host/tauri.conf.json").read_text(encoding="utf-8")
        for text in (host, product, self.script.replace("DefaultGroupName=LabViz Desktop Preview", "")):
            self.assertNotIn("LabViz Desktop Preview", text)
            self.assertNotIn("桌面预览", text)

    def test_the_identity_v250_was_installed_with_stays(self):
        self.assertEqual(self.setup["AppId"], "{{CA2B3AF4-BFB0-4541-8EA5-2E978F105D63}")
        self.assertEqual(self.setup["DefaultDirName"], r"{localappdata}\Programs\LabVizDesktopPreview")
        # The V2.5.0 setup, run again to go back, puts its shortcut into the group found here.
        self.assertEqual(self.setup["DefaultGroupName"], "LabViz Desktop Preview")
        self.assertIn(r"ExpandConstant('{localappdata}\LabVizDesktopPreview')", self.script)

    def test_shortcuts_are_made_and_retired_outside_acceptance_runs_only(self):
        icons = self.script.split("[Icons]")[1].split("[Tasks]")[0].strip().splitlines()
        self.assertEqual(len(icons), 2)
        for line, place in zip(icons, (r"{userprograms}\{code:MenuName}", r"{userdesktop}\{code:DesktopName}")):
            self.assertIn(f'Name: "{place}"; Filename: "{{app}}\\LabViz.exe"', line)
            self.assertIn("Check: CreateUserShortcuts", line)
            # Without the flag the uninstaller of any later or earlier version takes them away.
            self.assertNotIn("uninsneveruninstall", line)
        self.assertIn("if Prepared and CreateUserShortcuts() then TakenNames := Shortcuts('Taken');", self.script)
        self.assertIn("if CreateUserShortcuts() then Shortcuts('Retire');", self.script)
        self.assertEqual(self.script.count("Shortcuts('"), 2)


LINK = r"""
param([string]$Path,[string]$Target)
$ErrorActionPreference='Stop'
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices; using System.Runtime.InteropServices.ComTypes; using System.Text;
[ComImport, Guid("00021401-0000-0000-C000-000000000046")] class ShellLink {}
[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
interface IShellLinkW {
  void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder f, int c, IntPtr d, uint g);
  void GetIDList(out IntPtr p); void SetIDList(IntPtr p);
  void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder n, int c); void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string n);
  void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder n, int c); void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string n);
  void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder n, int c); void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string n);
  void GetHotkey(out short k); void SetHotkey(short k); void GetShowCmd(out int s); void SetShowCmd(int s);
  void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder n, int c, out int i); void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string n, int i);
  void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string n, uint r); void Resolve(IntPtr w, uint f);
  void SetPath([MarshalAs(UnmanagedType.LPWStr)] string f);
}
public static class Link { public static void Make(string path, string target) {
  var link = (IShellLinkW)new ShellLink(); link.SetPath(target); ((IPersistFile)link).Save(path, true); } }
'@
[Link]::Make($Path,$Target)
"""


if __name__ == "__main__":
    unittest.main()
