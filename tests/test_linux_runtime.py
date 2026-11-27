"""Running natively on a Linux desktop (e.g. Pop!_OS), not only under WSL."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from neon_photometry import server, wcs_solver
from neon_photometry import watermark as wm


class LinuxPlateSolverTest(unittest.TestCase):
    def test_astap_deb_install_is_found_on_native_linux(self):
        with tempfile.TemporaryDirectory() as directory:
            astap = Path(directory) / "astap_cli"
            astap.write_text("")
            with mock.patch.object(wcs_solver.platform, "system", return_value="Linux"), \
                 mock.patch.object(wcs_solver, "running_under_wsl", return_value=False), \
                 mock.patch.object(wcs_solver.shutil, "which", return_value=None), \
                 mock.patch.object(wcs_solver, "LINUX_ASTAP_LOCATIONS", [astap]):
                self.assertEqual(wcs_solver.find_plate_solver("auto"), ("astap", str(astap)))
                # Windows install paths are never searched on native Linux.
                self.assertEqual(wcs_solver._astap_locations(), [astap])

    def test_star_database_is_found_in_opt_astap_behind_a_usr_bin_link(self):
        with tempfile.TemporaryDirectory() as directory:
            home, bin_dir = Path(directory) / "opt-astap", Path(directory) / "bin"
            home.mkdir()
            bin_dir.mkdir()
            (home / "d50_0101.1476").write_bytes(b"")
            with mock.patch.object(server.platform, "system", return_value="Linux"), \
                 mock.patch.object(server, "LINUX_ASTAP_HOME", home):
                database = server._astap_database(str(bin_dir / "astap"))
            self.assertTrue(database["found"])
            self.assertEqual((database["folder"], database["families"]), (str(home), ["d50"]))

    def test_astap_cli_on_path_is_recognised_as_astap(self):
        found = {"astap_cli": "/usr/bin/astap_cli"}
        with mock.patch.object(wcs_solver.shutil, "which", side_effect=found.get):
            self.assertEqual(wcs_solver.find_plate_solver("auto"), ("astap", "/usr/bin/astap_cli"))
            self.assertEqual(wcs_solver.find_plate_solver("astap_cli"), ("astap", "/usr/bin/astap_cli"))


class LinuxBrowserTest(unittest.TestCase):
    address = "http://127.0.0.1:8765"

    def linux_desktop(self, **environ):
        return [
            mock.patch.object(server.platform, "system", return_value="Linux"),
            mock.patch.object(server, "running_under_wsl", return_value=False),
            mock.patch.object(server.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"),
            mock.patch.dict(server.os.environ, environ, clear=True),
        ]

    def enter(self, patches):
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_desktop_default_browser_is_opened_quietly_through_gio(self):
        self.enter(self.linux_desktop(WAYLAND_DISPLAY="wayland-1"))
        with mock.patch.object(server.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run, \
             mock.patch.object(server.subprocess, "Popen") as popen, \
             mock.patch.object(server.webbrowser, "open") as fallback:
            self.assertTrue(server._open_browser(self.address))
        command, options = run.call_args.args[0], run.call_args.kwargs
        self.assertEqual(command, ["gio", "open", self.address])
        # GPU-driver and xdg-open chatter must not reach the server's terminal.
        self.assertEqual((options["stdout"], options["stderr"]), (subprocess.DEVNULL, subprocess.DEVNULL))
        popen.assert_not_called()
        fallback.assert_not_called()

    def test_xdg_open_is_the_fallback(self):
        self.enter(self.linux_desktop(DISPLAY=":0"))
        with mock.patch.object(server.subprocess, "run", return_value=subprocess.CompletedProcess([], 4)), \
             mock.patch.object(server.subprocess, "Popen") as popen:
            self.assertTrue(server._open_browser(self.address))
        self.assertEqual(popen.call_args.args[0], ["xdg-open", self.address])
        self.assertEqual(popen.call_args.kwargs["stderr"], subprocess.DEVNULL)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_headless_session_only_prints_the_address(self):
        self.enter(self.linux_desktop())
        with mock.patch.object(server.subprocess, "run") as run, mock.patch.object(server.subprocess, "Popen") as popen, \
             mock.patch("builtins.print") as printed:
            server._open_browser_or_hint(self.address)
        run.assert_not_called()
        popen.assert_not_called()
        printed.assert_called_once_with(f"Open {self.address} in your browser")


class LinuxFontTest(unittest.TestCase):
    def test_fonts_in_nested_linux_folders_are_found_regardless_of_case(self):
        with tempfile.TemporaryDirectory() as directory:
            nested = Path(directory) / "truetype" / "office"
            nested.mkdir(parents=True)
            (nested / "pertili.ttf").write_bytes(b"")
            wm._font_index.cache_clear()
            try:
                with mock.patch.object(wm, "_font_dirs", return_value=[Path(directory) / "missing", Path(directory)]):
                    self.assertEqual(wm._find_font("PERTILI.TTF"), nested / "pertili.ttf")
                    self.assertIsNone(wm._find_font("CASTELAR.TTF"))
            finally:
                wm._font_index.cache_clear()


if __name__ == "__main__":
    unittest.main()
