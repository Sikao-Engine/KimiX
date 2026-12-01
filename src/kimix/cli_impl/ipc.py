from __future__ import annotations

import os
import queue
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import orjson

_MAX_MESSAGE_BYTES = 16 * 1024 * 1024


def _set_stdin_echo(enabled: bool) -> None:
    """Best-effort terminal echo control; no-op when stdin is not a tty.

    While the CLI window is busy, echo is disabled so keystrokes do not
    print into the streaming output. Idle behavior must match a regular
    ``input()`` prompt, so echo is restored as soon as the window is idle.
    """
    try:
        if not sys.stdin.isatty():
            return
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            enable_echo_input = 0x0004
            std_input_handle = wintypes.DWORD(-10)
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(std_input_handle)
            if not handle:
                return
            mode = wintypes.DWORD()
            if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                return
            new_mode = (
                mode.value | enable_echo_input
                if enabled
                else mode.value & ~enable_echo_input
            )
            kernel32.SetConsoleMode(handle, wintypes.DWORD(new_mode))
        else:
            import termios

            file_descriptor = sys.stdin.fileno()
            attributes = termios.tcgetattr(file_descriptor)
            if enabled:
                attributes[3] |= termios.ECHO
            else:
                attributes[3] &= ~termios.ECHO
            termios.tcsetattr(file_descriptor, termios.TCSADRAIN, attributes)
    except Exception:
        # Echo control is a convenience, never a reason to break the CLI.
        pass


def _flush_stdin() -> None:
    """Best-effort discard of keystrokes typed while the window was busy.

    Dropping only whole lines is not enough: text typed without pressing
    Enter stays buffered in the terminal and would reappear at the next
    prompt once the window goes idle. Flushing on every busy transition
    guarantees busy-window keystrokes are truly ignored, never cached.
    No-op when stdin is not a tty.
    """
    try:
        if not sys.stdin.isatty():
            return
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            std_input_handle = wintypes.DWORD(-10)
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(std_input_handle)
            if handle:
                kernel32.FlushConsoleInputBuffer(handle)
        else:
            import termios

            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    except Exception:
        # Flushing is a convenience, never a reason to break the CLI.
        pass


@dataclass(frozen=True)
class ServerEndpoint:
    pid: int
    port: int
    token: str
    path: Path


def _windows_pid_alive(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    process_query_limited_information = 0x1000
    still_active = 259
    error_access_denied = 5
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    handle = open_process(process_query_limited_information, False, pid)
    if not handle:
        # An existing process may deny inspection; do not classify it as dead.
        return ctypes.get_last_error() == error_access_denied
    try:
        get_exit_code = kernel32.GetExitCodeProcess
        get_exit_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        get_exit_code.restype = wintypes.BOOL
        exit_code = wintypes.DWORD()
        if not get_exit_code(handle, ctypes.byref(exit_code)):
            # The handle proves the process exists even if its state is unavailable.
            return True
        return exit_code.value == still_active
    finally:
        close_handle(handle)


def _posix_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    return _windows_pid_alive(pid) if sys.platform == "win32" else _posix_pid_alive(pid)


def _windows_process_details_native(pid: int) -> tuple[str, str, Path | None] | None:
    """Read Windows executable path and command line directly via Win32 APIs."""
    import ctypes
    from ctypes import wintypes

    process_query_information = 0x0400
    process_vm_read = 0x0010
    process_basic_information_class = 0
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    if ptr_size not in (4, 8):
        return None

    class _UnicodeString(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.USHORT),
            ("MaximumLength", wintypes.USHORT),
            ("Buffer", ctypes.c_uint64 if ptr_size == 8 else ctypes.c_uint32),
        ]

    class _ProcessBasicInformation(ctypes.Structure):
        _fields_ = [
            ("Reserved1", ctypes.c_void_p),
            ("PebBaseAddress", ctypes.c_void_p),
            ("Reserved2", ctypes.c_void_p * 2),
            ("UniqueProcessId", ctypes.c_void_p),
            ("Reserved3", ctypes.c_void_p),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")

    open_process = kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE

    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL

    handle = open_process(process_query_information | process_vm_read, False, pid)
    if not handle:
        return None

    try:
        # PEB offsets differ under WoW64; fall back to CIM on bitness mismatch.
        is_wow64 = getattr(kernel32, "IsWow64Process", None)
        if is_wow64 is not None:
            is_wow64.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
            is_wow64.restype = wintypes.BOOL
            self_wow64 = wintypes.BOOL()
            target_wow64 = wintypes.BOOL()
            if (
                not is_wow64(kernel32.GetCurrentProcess(), ctypes.byref(self_wow64))
                or not is_wow64(handle, ctypes.byref(target_wow64))
                or bool(self_wow64.value) != bool(target_wow64.value)
            ):
                return None

        query_image = kernel32.QueryFullProcessImageNameW
        query_image.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.LPWSTR,
            ctypes.POINTER(wintypes.DWORD),
        ]
        query_image.restype = wintypes.BOOL

        image_buf = ctypes.create_unicode_buffer(32768)
        image_size = wintypes.DWORD(len(image_buf))
        if not query_image(handle, 0, image_buf, ctypes.byref(image_size)):
            return None
        executable = image_buf.value

        nt_query = ntdll.NtQueryInformationProcess
        nt_query.argtypes = [
            wintypes.HANDLE,
            wintypes.ULONG,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
        ]
        nt_query.restype = ctypes.c_long

        read_memory = kernel32.ReadProcessMemory
        read_memory.argtypes = [
            wintypes.HANDLE,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        read_memory.restype = wintypes.BOOL

        pbi = _ProcessBasicInformation()
        return_length = wintypes.ULONG()
        status = nt_query(
            handle,
            process_basic_information_class,
            ctypes.byref(pbi),
            ctypes.sizeof(pbi),
            ctypes.byref(return_length),
        )
        peb_base = pbi.PebBaseAddress
        if status != 0 or not peb_base:
            return None

        proc_params_offset = 0x20 if ptr_size == 8 else 0x10
        cmdline_offset = 0x70 if ptr_size == 8 else 0x40
        proc_params_addr = ctypes.c_void_p()
        bytes_read = ctypes.c_size_t()
        if not read_memory(
            handle,
            ctypes.c_void_p(peb_base + proc_params_offset),
            ctypes.byref(proc_params_addr),
            ptr_size,
            ctypes.byref(bytes_read),
        ):
            return None
        params_base = proc_params_addr.value
        if not params_base:
            return None

        ustr = _UnicodeString()
        if not read_memory(
            handle,
            ctypes.c_void_p(params_base + cmdline_offset),
            ctypes.byref(ustr),
            ctypes.sizeof(ustr),
            ctypes.byref(bytes_read),
        ):
            return None

        if ustr.Length == 0:
            return executable, "", None
        if ustr.Length > 65534 or ustr.Length % 2 != 0 or not ustr.Buffer:
            return None

        raw = (ctypes.c_wchar * (ustr.Length // 2))()
        if (
            not read_memory(
                handle,
                ctypes.c_void_p(ustr.Buffer),
                raw,
                ustr.Length,
                ctypes.byref(bytes_read),
            )
            or bytes_read.value != ustr.Length
        ):
            return None

        return executable, "".join(raw), None
    except Exception:
        return None
    finally:
        close_handle(handle)


def _windows_process_details_powershell(pid: int) -> tuple[str, str, Path | None] | None:
    """Fallback Windows process inspection via PowerShell CIM with explicit UTF-8."""
    script = (
        f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}'; "
        "if ($null -eq $p) { exit 1 }; "
        "$v = @{ ExecutablePath = $p.ExecutablePath; CommandLine = $p.CommandLine }; "
        "$bytes = [System.Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -Compress -InputObject $v)); "
        "$s = [Console]::OpenStandardOutput(); $s.Write($bytes, 0, $bytes.Length); $s.Flush()"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            timeout=5,
            check=False,
            creationflags=creationflags,
        )
        if result.returncode != 0:
            return None
        details = orjson.loads(result.stdout)
        executable = str(details.get("ExecutablePath") or "")
        command = str(details.get("CommandLine") or "")
        return executable, command, None
    except (OSError, subprocess.SubprocessError, orjson.JSONDecodeError):
        return None


def _windows_process_details(pid: int) -> tuple[str, str, Path | None] | None:
    details = _windows_process_details_native(pid)
    if details is not None:
        return details
    return _windows_process_details_powershell(pid)


def _posix_process_details(pid: int) -> tuple[str, str, Path | None] | None:
    proc_dir = Path(f"/proc/{pid}")
    try:
        if proc_dir.is_dir():
            command = (proc_dir / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
            try:
                executable = os.readlink(proc_dir / "exe")
            except OSError:
                executable = command.split(maxsplit=1)[0] if command else ""
            try:
                cwd = Path(os.readlink(proc_dir / "cwd"))
            except OSError:
                cwd = None
            return executable, command, cwd

        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "comm=,args="],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode != 0:
            return None
        command = result.stdout.strip()
        executable = command.split(maxsplit=1)[0] if command else ""
        return executable, command, None
    except (OSError, subprocess.SubprocessError):
        return None


def _process_details(pid: int) -> tuple[str, str, Path | None] | None:
    """Return executable, command line, and working directory for *pid*."""
    return (
        _windows_process_details(pid)
        if sys.platform == "win32"
        else _posix_process_details(pid)
    )


def _is_project_python_process(pid: int, project_dir: Path) -> bool:
    if not _pid_alive(pid):
        return False
    details = _process_details(pid)
    if details is None:
        return False
    executable, command, process_cwd = details
    executable_name = Path(executable).name.casefold()
    if not (executable_name == "python" or executable_name.startswith("python")):
        return False
    if "kimix" not in command.casefold():
        return False
    if process_cwd is not None:
        try:
            if process_cwd.resolve() != project_dir.resolve():
                return False
        except OSError:
            return False
    return True


def _read_endpoint(path: Path, project_dir: Path) -> ServerEndpoint | None:
    try:
        if not path.name.startswith("pid_"):
            return None
        pid = int(path.name[4:])
        data = orjson.loads(path.read_bytes())
        if data.get("pid") != pid:
            return None
        if Path(str(data["cwd"])).resolve() != project_dir.resolve():
            return None
        if not _is_project_python_process(pid, project_dir):
            return None
        port = int(data["port"])
        token = str(data["token"])
        if not 1 <= port <= 65535 or not token:
            return None
        return ServerEndpoint(pid=pid, port=port, token=token, path=path)
    except (KeyError, TypeError, ValueError, OSError, orjson.JSONDecodeError):
        return None


def discover_servers(
    cache_dir: Path,
    project_dir: Path,
    *,
    requested_pid: int | None = None,
    exclude_pid: int | None = None,
) -> list[ServerEndpoint]:
    """Find valid project servers and remove stale registration files."""
    if requested_pid is not None:
        paths = [cache_dir / f"pid_{requested_pid}"]
    else:
        try:
            paths = sorted(cache_dir.glob("pid_*"), key=lambda path: path.name)
        except OSError:
            return []

    endpoints: list[ServerEndpoint] = []
    for path in paths:
        try:
            pid = int(path.name[4:])
        except ValueError:
            continue
        if pid == exclude_pid:
            continue
        endpoint = _read_endpoint(path, project_dir)
        if endpoint is not None:
            endpoints.append(endpoint)
            continue
        # Validation can fail because process inspection is unavailable. Only
        # remove a registration when its PID is confirmed dead; never let a new
        # client delete a live CLI's file merely because validation rejected it.
        if _pid_alive(pid):
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    return endpoints


def send_messages(endpoint: ServerEndpoint, messages: Iterable[str]) -> None:
    """Send one authenticated list of input strings to a CLI server."""
    payload = orjson.dumps(
        {"token": endpoint.token, "messages": list(messages)},
    )
    if len(payload) > _MAX_MESSAGE_BYTES:
        raise ValueError("IPC input exceeds the 16 MiB message limit")
    with socket.create_connection(("127.0.0.1", endpoint.port), timeout=3) as connection:
        connection.settimeout(3)
        connection.sendall(payload)
        connection.shutdown(socket.SHUT_WR)
        if connection.recv(16) != b"ok\n":
            raise ConnectionError(f"CLI server {endpoint.pid} did not accept the input")


class CLIIPCServer:
    """Loopback IPC listener which multiplexes remote and terminal input."""

    def __init__(self, cache_dir: Path, project_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.project_dir = project_dir
        self.pid = os.getpid()
        self.path = cache_dir / f"pid_{self.pid}"
        self.port = 0
        self._token = ""
        self._listener: socket.socket | None = None
        self._inputs: queue.Queue[str | BaseException] = queue.Queue()
        self._closed = threading.Event()
        self._busy = threading.Event()
        self._busy_lock = threading.Lock()
        self._busy_depth = 0
        self._local_input_started = False
        self._local_input_lock = threading.Lock()

    def start(self) -> None:
        import secrets

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(0.2)
        self._listener = listener
        self.port = int(listener.getsockname()[1])
        self._token = secrets.token_urlsafe(32)
        registration = {
            "pid": self.pid,
            "port": self.port,
            "token": self._token,
            "cwd": str(self.project_dir.resolve()),
        }
        temporary_path = self.cache_dir / f"pid_{self.pid}.tmp"
        temporary_path.write_bytes(orjson.dumps(registration))
        temporary_path.replace(self.path)
        threading.Thread(target=self._accept_loop, name="kimix-ipc", daemon=True).start()

    def close(self) -> None:
        # Never leave the user's terminal with echo disabled (termios
        # settings survive process exit on POSIX).
        _flush_stdin()
        _set_stdin_echo(True)
        self._closed.set()
        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass

    def __enter__(self) -> CLIIPCServer:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _accept_loop(self) -> None:
        while not self._closed.is_set():
            listener = self._listener
            if listener is None:
                return
            try:
                connection, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(
                target=self._receive,
                args=(connection,),
                name="kimix-ipc-client",
                daemon=True,
            ).start()

    def _receive(self, connection: socket.socket) -> None:
        with connection:
            connection.settimeout(5)
            chunks: list[bytes] = []
            size = 0
            try:
                while True:
                    chunk = connection.recv(65536)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > _MAX_MESSAGE_BYTES:
                        raise ValueError("IPC input exceeds the 16 MiB message limit")
                    chunks.append(chunk)
                request = orjson.loads(b"".join(chunks))
                if request.get("token") != self._token:
                    raise ValueError("Invalid IPC token")
                messages = request.get("messages")
                if not isinstance(messages, list) or not all(
                    isinstance(message, str) for message in messages
                ):
                    raise ValueError("IPC messages must be a list of strings")
                for message in messages:
                    for sentence in message.splitlines():
                        self._inputs.put(sentence)
                connection.sendall(b"ok\n")
            except (OSError, ValueError, TypeError, orjson.JSONDecodeError):
                # Malformed or disconnected clients must not stop the CLI server.
                return

    def set_busy(self, busy: bool) -> None:
        """Mark the CLI window busy (agent streaming/processing).

        While busy, the local input thread stops accepting keyboard input so
        keystrokes typed into a busy window are not captured for the next
        prompt. Additionally the terminal echo is disabled and pending input
        is flushed, so busy-window keystrokes neither print in the window
        nor resurface at the next prompt. IPC messages from ``kimix connect``
        are still accepted and queued the whole time.
        """
        with self._busy_lock:
            if busy:
                self._busy_depth += 1
                if self._busy_depth == 1:
                    self._busy.set()
                    _set_stdin_echo(False)
                    _flush_stdin()
            else:
                if self._busy_depth > 0:
                    self._busy_depth -= 1
                if self._busy_depth == 0:
                    self._busy.clear()
                    _flush_stdin()
                    _set_stdin_echo(True)

    @property
    def busy(self) -> bool:
        """Whether the CLI window is currently marked busy.

        In-band confirmation prompts (``prompt_plan_async``'s review loop) ask
        the user a question while the window is otherwise processing; they use
        this to know whether the reader thread has to be un-paused first.
        """
        return self._busy.is_set()

    def _read_local_input(self) -> None:
        """The process's only terminal reader, feeding ``utils._input``.

        Every CLI prompt reads through ``utils._input``: the first caller
        starts this thread, which owns stdin for the rest of the session and
        queues each line. Nothing else may call ``input()`` — a second reader
        would lose the typed line (and leave its prompt unanswered).
        """
        while not self._closed.is_set():
            if self._busy.is_set():
                # The CLI window is busy: do not accept keyboard input.
                time.sleep(0.05)
                continue
            try:
                line = input()
            except BaseException as error:
                # The reader is the CLI's only stdin consumer, so a dead reader
                # (EOF, Ctrl+C at a confirmation prompt, a failed read) must not
                # leave the CLI permanently unreadable. Free the reader slot
                # *before* handing the error over: the waiter that receives it
                # may immediately ask for another line and has to be able to
                # start a fresh reader. The old one never reads stdin again.
                self._local_input_started = False
                self._inputs.put(error)
                return
            if self._busy.is_set():
                # Enter was pressed while the window was busy; drop the line
                # instead of feeding it to whatever prompt comes next.
                continue
            self._inputs.put(line)

    def _start_local_input(self) -> None:
        with self._local_input_lock:
            if self._local_input_started:
                return
            self._local_input_started = True
            threading.Thread(
                target=self._read_local_input,
                name="kimix-local-input",
                daemon=True,
            ).start()

    def read_input(self) -> str:
        self._start_local_input()
        value = self._inputs.get()
        if isinstance(value, BaseException):
            raise value
        return value
